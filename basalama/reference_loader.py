"""Anonymous RAM mapping + temporary .basalt manifest reference loader.

Reuses Basalt's `tools/convert` and `tools/model_file.py` to serve original GGUF
weights and external engram (PLE) tables read-only without copying or modifying
any source weight files.

On-the-fly RAM bridges (zero modification to source GGUFs):
- qwen4exp: when GDN/QSA/shared-expert projections or output.weight are BF16
  instead of Q6_K/Q8_0, synthesizes Basalt's native `dense_i8` / `head_i8`
  (W8A8 int8 rows + FP32 row scales) in anonymous `basalt-ram:` mappings.
- gemma4: normalizes KV metadata, aliases `layer_scalar`, synthesizes tied
  `output.weight`/`output.scale` (F8_E4M3), adapts `attn_*` (F8_E4M3_RAW or
  BF16 -> per-tensor F8_E4M3), adapts non-256-aligned shared MLP (NVFP4 ->
  128-padded F8_E4M3), folds MoE router scales, and packs MoE NVFP4 experts
  into `basalt-ram:` + `experts.layout`.

Lifetime contract:
- The process holding this context manager MUST stay alive while `basalt.exe`
  uses the `basalt-ram:` mappings.
- On normal exit, error, or interruption, ONLY the temporary manifest and RAM
  mappings created by this instance are cleaned up.
"""

from __future__ import annotations

import gc
import json
import math
import mmap
from concurrent.futures import ThreadPoolExecutor
import sys
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from .config import REPO_ROOT
from .stage_trace import phase

I8_ALIGN = 256
SYNTH_ALIGN = 256

_QWEN4EXP_PROJ_SUFFIXES = (
    ".attn_qkv.weight",
    ".attn_gate.weight",
    ".ssm_out.weight",
    ".attn_q.weight",
    ".attn_k.weight",
    ".attn_v.weight",
    ".attn_output.weight",
    ".ffn_gate_shexp.weight",
    ".ffn_up_shexp.weight",
    ".ffn_down_shexp.weight",
    ".ffn_gate.weight",
    ".ffn_up.weight",
    ".ffn_down.weight",
)

_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _ensure_basalt_tools_on_path() -> None:
    tools_dir = REPO_ROOT / "tools"
    convert_dir = tools_dir / "convert"
    for p in (str(convert_dir), str(tools_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _align_up(n: int, align: int = 256) -> int:
    return (n + align - 1) // align * align


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _build_e4m3_lut() -> np.ndarray:
    """Standard FP8 E4M3FN lookup table (256 entries, float32)."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        man = b & 0x07
        if exp == 15 and man == 7:
            lut[b] = 0.0
        elif exp == 0:
            lut[b] = sign * (man / 8.0) * (2.0 ** -6)
        else:
            lut[b] = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return lut


_E4M3_LUT = _build_e4m3_lut()
_UE4M3_LUT = np.abs(_E4M3_LUT)


def _e4m3_chunk(x: np.ndarray, out: np.ndarray) -> None:
    # Round the magnitude at bit 20. Subnormals use a fixed grid with step 2^-9.
    x = np.clip(x, -448.0, 448.0)
    u = x.view(np.uint32)
    mag = u & np.uint32(0x7FFFFFFF)
    sub = mag < np.uint32(0x3C800000)
    rounded = mag + np.uint32(0x7FFFF) + ((mag >> 20) & 1)
    out[:] = (rounded >> 20) - np.uint32(120 << 3)
    if np.any(sub):
        out[sub] = np.rint(np.abs(x[sub]) * np.float32(512.0)).astype(np.uint8)
    np.minimum(out, np.uint8(0x7E), out=out)
    out |= np.where(out != 0, (u >> 24).astype(np.uint8) & np.uint8(0x80), np.uint8(0))


def _f32_to_e4m3fn(x: np.ndarray, pool=None) -> np.ndarray:
    """Keep conversion temporaries bounded even for wide attention matrices."""
    values = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    result = np.empty(values.size, dtype=np.uint8)

    def convert(start: int) -> None:
        end = min(start + 131072, values.size)
        _e4m3_chunk(values[start:end], result[start:end])

    chunks = range(0, values.size, 131072)
    if pool is None or values.size < 524288:
        for start in chunks:
            convert(start)
    else:
        for _ in pool.map(convert, chunks):
            pass
    return result.reshape(x.shape)


def _dequant_nvfp4_blocks(raw_u8: np.ndarray, rows: int, cols: int, tensor_scale: float) -> np.ndarray:
    """Dequantize GGML NVFP4 (type 40) blocks [rows, cols] -> float32."""
    nb = cols // 64
    blk = raw_u8.reshape(rows, nb, 36)
    sc = _UE4M3_LUT[blk[..., :4] & np.uint8(0x7F)]  # [rows, nb, 4]
    q = blk[..., 4:].reshape(rows, nb, 4, 8)
    lo = _E2M1_LUT[q & np.uint8(0x0F)]
    hi = _E2M1_LUT[(q >> np.uint8(4)) & np.uint8(0x0F)]
    vals = np.concatenate([lo, hi], axis=-1)  # [rows, nb, 4, 16]
    out = vals * (sc[..., None] * np.float32(tensor_scale))
    return out.reshape(rows, cols)


def _quantize_bf16_to_i8_into(
    path: Path,
    file_offset: int,
    k: int,
    n: int,
    dst_map: mmap.mmap,
    dst_offset: int,
    scales_offset: int,
    chunk_rows: int = 1024,
) -> None:
    """Stream BF16 [n, k] from disk -> int8 [n, k] + fp32 scales [n] into dst_map."""
    scales = np.empty(n, dtype=np.float32)
    out_pos = dst_offset
    for r0 in range(0, n, chunk_rows):
        rows = min(chunk_rows, n - r0)
        mm = np.memmap(path, dtype="<u2", mode="r", offset=file_offset + r0 * k * 2, shape=(rows, k))
        x = _bf16_to_f32(np.ascontiguousarray(mm))
        del mm
        amax = np.max(np.abs(x), axis=1)
        sc = (amax / np.float32(127.0)).astype(np.float32)
        scales[r0 : r0 + rows] = sc
        inv = np.where(sc > 0.0, np.float32(1.0) / sc, np.float32(0.0))
        q = np.clip(np.rint(x * inv[:, None]), -127.0, 127.0).astype(np.int8)
        b = q.tobytes()
        dst_map[out_pos : out_pos + len(b)] = b
        out_pos += len(b)
        del x, amax, sc, inv, q, b
    sb = scales.astype("<f4").tobytes()
    dst_map[scales_offset : scales_offset + len(sb)] = sb
    del scales, sb


@dataclass
class ReferenceSession:
    manifest_path: Path
    model_path: Path
    engram_path: Path | None
    dense_bytes: int
    hc8_bytes: int
    manifest_bytes: int
    tag: str
    _release_cb: Optional[Any] = None
    dflash2_mounted: bool = False
    mtp_mounted: bool = False
    dspark_mounted: bool = False

    def release_ram_mappings(self) -> None:
        if callable(self._release_cb):
            cb = self._release_cb
            self._release_cb = None
            cb()


def _qwen4_engram_reference(
    engram_path: str | Path | None, rear_stage_cut: int | None, n_layers: int,
) -> tuple[Path | None, dict[str, str | int]]:
    if rear_stage_cut is not None:
        if type(rear_stage_cut) is not int or not 2 <= rear_stage_cut < n_layers:
            raise ValueError("Qwen4Exp rear-stage cut must exclude layer 1 and leave at least one layer.")
        if engram_path:
            raise ValueError("Qwen4Exp rear-stage omission cannot also specify an Engram module.")
        return None, {"ple_omitted_rear_cut": rear_stage_cut}
    if not engram_path:
        raise ValueError("qwen4exp 모델은 호환되는 Engram 모듈이 필요합니다.")
    from model_sections import GGUFFile

    engram = Path(engram_path).resolve(strict=True)
    table = GGUFFile(engram)
    if len(table.tensors) != 1 or table.tensors[0].name != "per_layer_token_embd.weight":
        raise ValueError(f"engram GGUF must contain single per_layer_token_embd.weight tensor: {engram}")
    return engram, {"engram": str(engram)}


@contextmanager
def open_qwen4exp_reference(
    model_path: str | Path,
    engram_path: str | Path | None,
    cache_dir: str | Path,
    *,
    draft_path: str | Path | None = None,
    draft_kind: str = "dflash",
    rear_stage_cut: int | None = None,
    stage_segments: list[tuple[int, int]] | None = None,
) -> Iterator[ReferenceSession]:
    """Create anonymous RAM mappings + temporary .basalt manifest for a qwen4exp NVFP4 GGUF + Q8_0 engram."""
    _ensure_basalt_tools_on_path()
    import convert  # type: ignore
    import hc8  # type: ignore
    import model_sections as sections  # type: ignore
    from model_file import ModelFile, ModelWriter  # type: ignore

    base = Path(model_path).resolve(strict=True)
    if draft_kind not in ("dflash", "mtp"):
        raise ValueError(f"Unsupported Qwen4Exp draft kind: {draft_kind}")
    if rear_stage_cut is not None and draft_path and draft_kind != "mtp":
        raise ValueError("Qwen4Exp split rear-stage references do not support DFlash2.")
    work_dir = Path(cache_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    with phase("gguf_header"):
        source_model = sections.SourceModel([base])
    arch = sections.QWEN
    kv = {k: v for k, v in source_model.files[0].metadata.items() if not k.startswith("illama.")}
    mtp_plan, mtp_dense = None, None
    if draft_path and draft_kind == "mtp":
        from .draft_reference import pack_qfn_mtp_dense, plan_qfn_mtp

        mtp_plan = plan_qfn_mtp(Path(draft_path), kv)
        mtp_dense = pack_qfn_mtp_dense(mtp_plan)
    n_layers = int(kv.get("qwen4exp.block_count") or 0) - int(kv.get("qwen4exp.nextn_predict_layers") or 0)
    with phase("ple_header" if rear_stage_cut is None else "ple_omitted"):
        engram, ple_ref = _qwen4_engram_reference(engram_path, rear_stage_cut, n_layers)
    with phase("reference_plan"):
        arch.split_source(source_model, kv)
        dense = sections.Dense(source_model, True, arch)
        expert = sections.Experts(source_model)
        if not dense.todo:
            raise ValueError("no dense tensors found in source GGUF")
        all_nvfp4_experts = all(record[1] == record[2] == record[6] == 40 for record in expert.layout)

        # Detect BF16 projections / output.weight that need on-the-fly dense_i8 / head_i8 synthesis.
        bf16_projs: list[tuple[str, int, int, int]] = []  # (name, k, n, file_off)
        has_native_proj = False
        for name, (g, t, _) in source_model.where.items():
            if name.startswith("blk.") and name.endswith(_QWEN4EXP_PROJ_SUFFIXES):
                if t.type_id in (8, 13, 14):  # Q8_0 / Q5_K / Q6_K
                    has_native_proj = True
                elif t.type_id == 30 and len(t.shape) == 2 and t.shape[0] % 128 == 0 and t.shape[1] % 128 == 0:
                    bf16_projs.append((name, int(t.shape[0]), int(t.shape[1]), g.data_start + t.offset))
        need_dense_i8 = (not has_native_proj) and bool(bf16_projs)
        if need_dense_i8:
            # Also include QSA indexer projections if present in BF16 (128-aligned)
            for name, (g, t, _) in source_model.where.items():
                if name.startswith("blk.") and name.endswith(("indexer.q_proj.weight", "indexer.k_proj.weight")):
                    if t.type_id == 30 and len(t.shape) == 2 and t.shape[0] % 128 == 0 and t.shape[1] % 128 == 0:
                        bf16_projs.append((name, int(t.shape[0]), int(t.shape[1]), g.data_start + t.offset))
            bf16_projs.sort(key=lambda x: x[0])

        head_info: Optional[tuple[int, int, int]] = None  # (k, n, file_off)
        if "output.weight" in source_model.where:
            g_h, t_h, _ = source_model.where["output.weight"]
            if t_h.type_id == 30 and len(t_h.shape) == 2 and t_h.shape[0] % 128 == 0 and t_h.shape[1] % 128 == 0:
                head_info = (int(t_h.shape[0]), int(t_h.shape[1]), g_h.data_start + t_h.offset)

        # Mark BF16 projections/head served via dense_i8/head_i8 as native placeholders in dense.todo
        # so dense_map skips copying ~9.5 GB of unused BF16 weights into host RAM.
        if need_dense_i8 or head_info is not None:
            served_i8 = (
                {name for name, _, _, _ in bf16_projs if name.endswith(_QWEN4EXP_PROJ_SUFFIXES)}
                if need_dense_i8
                else set()
            )
            if head_info is not None:
                served_i8.add("output.weight")
            dense.todo = [
                (name, t, p, True if name in served_i8 else native)
                for name, t, p, native in dense.todo
            ]

    uid = uuid.uuid4().hex
    tag = f"Local\\BasaltIllama-{uid}"
    manifest = work_dir / f"reference-{uid}.basalt"
    dense_map: Optional[mmap.mmap] = None
    hc_map: Optional[mmap.mmap] = None
    di8_map: Optional[mmap.mmap] = None
    hi8_map: Optional[mmap.mmap] = None

    wr = None
    try:
        with phase("dense_chunks"):
            dense_chunks = list(dense.chunks())
        with phase("dense_map"):
            dense_len = sum(len(c) for c in dense_chunks)
            dense_map = mmap.mmap(-1, max(dense_len, 1), tagname=tag + "-dense", access=mmap.ACCESS_WRITE)
            for chunk in dense_chunks:
                dense_map.write(chunk)
            chunk = None  # Release the last buffer before allocating HC8.
            del dense_chunks
            dense_index = dense.index_text()

        with phase("hc8_map"):
            hc_bytes = hc8.section(
                lambda name, offset, size: (dense_map if name == "dense" else mtp_dense)[offset : offset + size],
                dense_index,
                mtp_plan.dense_index if mtp_plan is not None else None,
            )
            hc_len = len(hc_bytes)
            hc_map = mmap.mmap(-1, hc_len, tagname=tag + "-hc", access=mmap.ACCESS_WRITE)
            hc_map.write(hc_bytes)
            del hc_bytes

        illama_ref: dict[str, str | int] = {
            "model": str(base),
            **ple_ref,
            "dense": f"basalt-ram:{dense_len}:{tag}-dense",
            "hc8": f"basalt-ram:{hc_len}:{tag}-hc",
        }
        extra_meta: dict[str, dict] = {}

        def _owns_stage_layer(name: str) -> bool:
            if not stage_segments:
                return True
            if not name.startswith("blk."):
                return True
            try:
                layer_idx = int(name.split(".", 2)[1])
            except (IndexError, ValueError):
                return True
            return any(int(lo) <= layer_idx < int(hi) for lo, hi in stage_segments)

        owns_last_stage = (
            True
            if not stage_segments
            else any(int(lo) <= (n_layers - 1) < int(hi) for lo, hi in stage_segments)
        )

        if need_dense_i8:
            di8_projs = [p for p in bf16_projs if _owns_stage_layer(p[0])]
            di8_tensors: dict[str, dict] = {}
            at = 0
            for name, k, n, _ in di8_projs:
                scales_off = _align_up(at + k * n, I8_ALIGN)
                di8_tensors[name] = {"offset": at, "in": k, "out": n, "scales_offset": scales_off}
                at = _align_up(scales_off + 4 * n, I8_ALIGN)
            di8_len = at
            with phase("projection_map"):
                di8_map = mmap.mmap(-1, max(di8_len, 1), tagname=tag + "-di8", access=mmap.ACCESS_WRITE)
            with phase("projection_convert"):
                def _convert_one(item: tuple[str, int, int, int]) -> None:
                    name, k, n, file_off = item
                    rec = di8_tensors[name]
                    _quantize_bf16_to_i8_into(base, file_off, k, n, di8_map, rec["offset"], rec["scales_offset"])

                with ThreadPoolExecutor(max_workers=6) as pool:
                    list(pool.map(_convert_one, di8_projs))
            illama_ref["dense_i8"] = f"basalt-ram:{di8_len}:{tag}-di8"
            extra_meta["dense_i8"] = {
                "section": "dense_i8",
                "bytes": di8_len,
                "block": "row",
                "scale": "fp32",
                "align": I8_ALIGN,
                "only_copy": False,
                "tensors": di8_tensors,
            }

        if head_info is not None and owns_last_stage:
            hk, hn, h_off = head_info
            h_scales_off = _align_up(hk * hn, I8_ALIGN)
            hi8_len = _align_up(h_scales_off + 4 * hn, I8_ALIGN)
            with phase("head_map"):
                hi8_map = mmap.mmap(-1, max(hi8_len, 1), tagname=tag + "-hi8", access=mmap.ACCESS_WRITE)
            with phase("head_convert"):
                _quantize_bf16_to_i8_into(base, h_off, hk, hn, hi8_map, 0, h_scales_off)
            illama_ref["head_i8"] = f"basalt-ram:{hi8_len}:{tag}-hi8"
            extra_meta["head_i8"] = {
                "section": "head_i8",
                "bytes": hi8_len,
                "in": hk,
                "out": hn,
                "align": I8_ALIGN,
                "scales_offset": h_scales_off,
                "scale": "fp32",
            }

        with phase("manifest_write"):
            tensor_refs: dict[str, dict] = {}
            served = {name for name, _, _, _, _ in convert.source_tensors(source_model, arch.own_sections)[1]}
            expert_names = {name for row in expert.layout for name in row[5]}
            scale_names = {name[:-6] + "scale" for name in expert_names if (name[:-6] + "scale") in source_model.where}
            for name in sorted(served | expert_names | scale_names):
                g, t, _ = source_model.where[name]
                tensor_refs[name] = {
                    "type_id": t.type_id,
                    "shape": list(t.shape),
                    "offset": g.data_start + t.offset,
                    "bytes": t.expected_bytes(),
                }

            meta = {
                "format": "basalt",
                "version": 2,
                "name": f"{kv.get('general.name', base.stem)} basalama reference",
                "gguf_kv": kv,
                "tensors": tensor_refs,
                "illama_reference": illama_ref,
            }
            meta.update(extra_meta)

            wr = ModelWriter(str(manifest), exclusive=True)
            with tempfile.TemporaryDirectory(dir=work_dir) as temp:
                for item in convert.export_tokenizer(base, Path(temp)):
                    wr.add_bytes("tokenizer/" + item.name, item.read_bytes())
            wr.add_bytes("dense.index", dense_index)
            if all_nvfp4_experts:
                layout_rows = []
                expert_offset = 0
                for layer, gt, dt, _, blob, _, _ in expert.layout:
                    layout_rows.append((layer, gt, dt, expert_offset, blob + sections.NVFP4_TAIL))
                    expert_offset += (blob + sections.NVFP4_TAIL) * expert.n_expert
                wr.add_bytes("experts.layout", sections.nvfp4_layout_text(expert.n_expert, expert_offset, layout_rows))
            else:
                wr.add_bytes("experts.layout", expert.layout_text())
            if draft_path:
                try:
                    if mtp_plan is not None:
                        from .draft_reference import add_qfn_mtp

                        add_qfn_mtp(wr, mtp_plan, mtp_dense)
                        mtp_dense = None
                    else:
                        from .draft_reference import add_qwen4_dflash2

                        meta["dflash2"] = add_qwen4_dflash2(wr, Path(draft_path).resolve(strict=True), kv)
                except BaseException:
                    wr.f.close()
                    raise
            wr.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
            wr.close()

        with phase("manifest_verify"):
            check = ModelFile(str(manifest))
            if not all(check.verify(section) for section in check.names()):
                raise RuntimeError("reference manifest verification failed")

            manifest_size = manifest.stat().st_size
        del check, meta, extra_meta, tensor_refs, served, expert_names, scale_names, kv
        del dense_index, dense, expert, source_model, bf16_projs
        gc.collect()

        def _release_maps() -> None:
            nonlocal hi8_map, di8_map, hc_map, dense_map
            for m in (hi8_map, di8_map, hc_map, dense_map):
                if m is not None:
                    try:
                        m.close()
                    except OSError:
                        pass
            hi8_map = di8_map = hc_map = dense_map = None
            gc.collect()

        yield ReferenceSession(
            manifest_path=manifest,
            model_path=base,
            engram_path=engram,
            dense_bytes=dense_len,
            hc8_bytes=hc_len,
            manifest_bytes=manifest_size,
            tag=tag,
            _release_cb=_release_maps,
            dflash2_mounted=bool(draft_path and draft_kind == "dflash"),
            mtp_mounted=mtp_plan is not None,
        )
    finally:
        try:
            if wr is not None:
                wr.f.close()
                manifest.unlink(missing_ok=True)
        except OSError:
            pass
        for m in (hi8_map, di8_map, hc_map, dense_map):
            if m is not None:
                try:
                    m.close()
                except OSError:
                    pass


def _normalize_gemma4_kv(kv: dict, tensor_names: set[str]) -> None:
    swa = kv.get("gemma4.attention.sliding_window_pattern") or []
    kv_heads = kv.get("gemma4.attention.head_count_kv")
    if isinstance(kv_heads, list) and swa and len(kv_heads) == len(swa):
        swa_h = next((int(h) for h, is_swa in zip(kv_heads, swa) if is_swa), int(kv_heads[0]))
        full_h = next((int(h) for h, is_swa in zip(kv_heads, swa) if not is_swa), int(kv_heads[-1]))
        kv["gemma4.attention.head_count_kv"] = swa_h
        kv.setdefault("gemma4.attention.head_count_kv_full", full_h)
    elif isinstance(kv_heads, int):
        kv.setdefault("gemma4.attention.head_count_kv_full", kv_heads)

    if "gemma4.attention.key_length_swa" in kv and "gemma4.attention.key_length_full" not in kv:
        kv["gemma4.attention.key_length_full"] = int(kv["gemma4.attention.key_length"])
        kv["gemma4.attention.key_length"] = int(kv["gemma4.attention.key_length_swa"])

    full_layer = next((i for i, is_swa in enumerate(swa) if not is_swa), 5)
    has_full_v = f"blk.{full_layer}.attn_v.weight" in tensor_names
    kv.setdefault("gemma4.attention.k_eq_v", not has_full_v)
    kv.setdefault("gemma4.rope.partial_rotary_factor", 0.25)
    embd = int(kv.get("gemma4.embedding_length") or 0)
    if embd > 0:
        kv.setdefault("gemma4.embedding_scale", math.sqrt(float(embd)))
    kv.setdefault("gemma4.image_token_id", 258880)


@contextmanager
def open_gemma4_reference(
    model_path: str | Path,
    cache_dir: str | Path,
) -> Iterator[ReferenceSession]:
    """On-the-fly RAM bridge for Gemma 4 NVFP4 GGUFs (12B dense & 26B MoE) without modifying source weights."""
    _ensure_basalt_tools_on_path()
    import checkpoint_qwen35 as Q  # type: ignore
    import convert  # type: ignore
    import model_sections as sections  # type: ignore
    from model_file import ModelFile, ModelWriter  # type: ignore

    base = Path(model_path).resolve(strict=True)
    work_dir = Path(cache_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    g = sections.GGUFFile(base)
    kv = {k: v for k, v in g.metadata.items() if not k.startswith("illama.")}
    tmap = {t.name: t for t in g.tensors}
    _normalize_gemma4_kv(kv, set(tmap))

    n_layers = int(kv.get("gemma4.block_count") or 0)
    E = int(kv.get("gemma4.embedding_length") or 0)
    n_ff = int(kv.get("gemma4.feed_forward_length") or 0)
    n_expert = int(kv.get("gemma4.expert_count") or 0)
    n_ff_exp = int(kv.get("gemma4.expert_feed_forward_length") or 0)
    n_vocab = len(kv.get("tokenizer.ggml.tokens") or [])

    tensor_refs: dict[str, dict] = {
        t.name: {
            "type_id": t.type_id,
            "shape": list(t.shape),
            "offset": g.data_start + t.offset,
            "bytes": t.expected_bytes(),
        }
        for t in g.tensors
    }

    # Alias blk.L.layer_scalar -> blk.L.layer_output_scale.weight (zero copy)
    for l in range(n_layers):
        ls = f"blk.{l}.layer_scalar"
        src = f"blk.{l}.layer_output_scale.weight"
        if ls not in tensor_refs and src in tensor_refs:
            tensor_refs[ls] = dict(tensor_refs[src])

    # Plan synthesized tensors in `basalt-ram:...:synth`
    # Each job: (kind, name, args, shape, type_id, byte_len)
    synth_jobs: list[tuple] = []
    synth_pos = 0

    def add_synth(name: str, type_id: int, shape: list[int], nbytes: int, job: tuple) -> int:
        nonlocal synth_pos
        off = _align_up(synth_pos, SYNTH_ALIGN)
        synth_pos = off + nbytes
        tensor_refs[name] = {
            "type_id": type_id,
            "shape": shape,
            "offset": off,
            "bytes": nbytes,
            "section": "synth",
        }
        synth_jobs.append((off, nbytes, job))
        return off

    # 1. Tied output.weight (BF16 token_embd.weight -> F8_E4M3 per-row + F32 output.scale)
    if "output.weight" not in tmap and "token_embd.weight" in tmap and tmap["token_embd.weight"].type_id == 30:
        te = tmap["token_embd.weight"]
        out_off = _align_up(synth_pos, SYNTH_ALIGN)
        out_bytes = E * n_vocab
        synth_pos = out_off + out_bytes
        sc_off = _align_up(synth_pos, SYNTH_ALIGN)
        sc_bytes = n_vocab * 4
        synth_pos = sc_off + sc_bytes
        tensor_refs["output.weight"] = {
            "type_id": 44,
            "shape": [E, n_vocab],
            "offset": out_off,
            "bytes": out_bytes,
            "section": "synth",
        }
        tensor_refs["output.scale"] = {
            "type_id": 0,
            "shape": [n_vocab],
            "offset": sc_off,
            "bytes": sc_bytes,
            "section": "synth",
        }
        synth_jobs.append((out_off, out_bytes, ("tied_head", g.data_start + te.offset, E, n_vocab, sc_off)))

    # 2. Per-layer attention, non-256-aligned MLP, and MoE router folding
    mlp_needs_f8_pad = False
    if n_layers > 0 and "blk.0.ffn_down.weight" in tmap:
        d0 = tmap["blk.0.ffn_down.weight"]
        if d0.type_id == 40 and (n_ff % 256 != 0 or E % 256 != 0):
            mlp_needs_f8_pad = True
    n_ff_pad = _align_up(n_ff, 128) if n_ff > 0 else 0

    for l in range(n_layers):
        b = f"blk.{l}."
        # Attention projections: F8_E4M3_RAW (43, per-row scale) or BF16 (30) -> per-tensor F8_E4M3 (44)
        for p in ("attn_q", "attn_k", "attn_v", "attn_output"):
            wname = b + p + ".weight"
            sname = b + p + ".scale"
            t = tmap.get(wname)
            if t is None:
                continue
            if t.type_id in (43, 30):
                K, rows = int(t.shape[0]), int(t.shape[1])
                w_off = _align_up(synth_pos, SYNTH_ALIGN)
                w_bytes = K * rows
                synth_pos = w_off + w_bytes
                s_off = _align_up(synth_pos, SYNTH_ALIGN)
                s_bytes = 4
                synth_pos = s_off + s_bytes
                tensor_refs[wname] = {
                    "type_id": 44,
                    "shape": [K, rows],
                    "offset": w_off,
                    "bytes": w_bytes,
                    "section": "synth",
                }
                tensor_refs[sname] = {
                    "type_id": 0,
                    "shape": [1],
                    "offset": s_off,
                    "bytes": s_bytes,
                    "section": "synth",
                }
                src_scale_off = (g.data_start + tmap[sname].offset) if (t.type_id == 43 and sname in tmap) else -1
                synth_jobs.append(
                    (w_off, w_bytes, ("attn_f8", t.type_id, g.data_start + t.offset, src_scale_off, K, rows, s_off))
                )

        # Shared dense MLP: if NVFP4 with non-256-aligned n_ff (e.g. Gemma 4 26B n_ff=2112), convert to 128-padded F8_E4M3
        if mlp_needs_f8_pad:
            for p, pad_mode in (("ffn_gate", "rows"), ("ffn_up", "rows"), ("ffn_down", "cols")):
                wname = b + p + ".weight"
                sname = b + p + ".scale"
                t = tmap.get(wname)
                ts = tmap.get(sname)
                if t is None or ts is None or t.type_id != 40:
                    continue
                src_K, src_rows = int(t.shape[0]), int(t.shape[1])
                dst_K = n_ff_pad if pad_mode == "cols" else src_K
                dst_rows = n_ff_pad if pad_mode == "rows" else src_rows
                w_off = _align_up(synth_pos, SYNTH_ALIGN)
                w_bytes = dst_K * dst_rows
                synth_pos = w_off + w_bytes
                s_off = _align_up(synth_pos, SYNTH_ALIGN)
                s_bytes = 4
                synth_pos = s_off + s_bytes
                tensor_refs[wname] = {
                    "type_id": 44,
                    "shape": [dst_K, dst_rows],
                    "offset": w_off,
                    "bytes": w_bytes,
                    "section": "synth",
                }
                tensor_refs[sname] = {
                    "type_id": 0,
                    "shape": [1],
                    "offset": s_off,
                    "bytes": s_bytes,
                    "section": "synth",
                }
                synth_jobs.append(
                    (
                        w_off,
                        w_bytes,
                        ("nvfp4_to_f8_pad", g.data_start + t.offset, g.data_start + ts.offset, src_K, src_rows, dst_K, dst_rows, s_off),
                    )
                )

        # MoE router: fold ffn_gate_inp.scale and 1/sqrt(E) into ffn_gate_inp.weight
        rname = b + "ffn_gate_inp.weight"
        rsname = b + "ffn_gate_inp.scale"
        if rname in tmap and rsname in tmap:
            rt = tmap[rname]
            rst = tmap[rsname]
            add_synth(
                rname,
                0,
                list(rt.shape),
                rt.expected_bytes(),
                ("router_fold", g.data_start + rt.offset, g.data_start + rst.offset, E, n_expert),
            )

    # 3. MoE NVFP4 experts packing -> `basalt-ram:...:experts` + `experts.layout`
    has_moe_experts = n_expert > 0 and "blk.0.ffn_gate_exps.weight" in tmap
    exp_blob_bytes = 0
    exp_total_bytes = 0
    exp_layout_bytes = b""
    if has_moe_experts:
        gate_e_bytes = n_ff_exp * sections.nvfp4_row_bytes(E)
        up_e_bytes = n_ff_exp * sections.nvfp4_row_bytes(E)
        down_e_bytes = E * sections.nvfp4_row_bytes(n_ff_exp)
        exp_blob_bytes = gate_e_bytes + up_e_bytes + down_e_bytes + sections.NVFP4_TAIL
        exp_total_bytes = n_layers * n_expert * exp_blob_bytes
        lines = [
            f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, total {exp_total_bytes}); "
            "an NVFP4 blob ends in FP32 {s_gate, s_up, s_down, 0}\n"
        ]
        for l in range(n_layers):
            lines.append(f"{l} 40 40 {l * n_expert * exp_blob_bytes} {exp_blob_bytes}\n")
        exp_layout_bytes = "".join(lines).encode("utf-8")

    uid = uuid.uuid4().hex
    tag = f"Local\\BasaltGemma4-{uid}"
    manifest = work_dir / f"reference-gemma4-{uid}.basalt"
    synth_map: Optional[mmap.mmap] = None
    exp_map: Optional[mmap.mmap] = None

    try:
        synth_len = _align_up(synth_pos, SYNTH_ALIGN) if synth_pos > 0 else 0
        if synth_len > 0:
            synth_map = mmap.mmap(-1, synth_len, tagname=tag + "-synth", access=mmap.ACCESS_WRITE)
            with ThreadPoolExecutor(max_workers=6) as pool:
                for off, nbytes, job in synth_jobs:
                    kind = job[0]
                    if kind == "tied_head":
                        _, src_off, k, n, sc_off = job
                        scales = np.empty(n, dtype=np.float32)
                        pos = off
                        chunk = 4096
                        for r0 in range(0, n, chunk):
                            rows = min(chunk, n - r0)
                            mm = np.memmap(base, dtype="<u2", mode="r", offset=src_off + r0 * k * 2, shape=(rows, k))
                            x = _bf16_to_f32(np.ascontiguousarray(mm))
                            del mm
                            amax = np.max(np.abs(x), axis=1)
                            sc = np.where(amax > 0.0, amax / np.float32(448.0), np.float32(1.0)).astype(np.float32)
                            scales[r0 : r0 + rows] = sc
                            q = _f32_to_e4m3fn(x / sc[:, None], pool).tobytes()
                            synth_map[pos : pos + len(q)] = q
                            pos += len(q)
                        sb = scales.astype("<f4").tobytes()
                        synth_map[sc_off : sc_off + len(sb)] = sb
                    elif kind == "attn_f8":
                        _, src_tid, src_off, src_sc_off, k, rows, sc_off = job
                        if src_tid == 43:
                            raw = np.memmap(base, dtype=np.uint8, mode="r", offset=src_off, shape=(rows, k))
                            rsc = np.memmap(base, dtype="<f4", mode="r", offset=src_sc_off, shape=(rows,))
                            x = _E4M3_LUT[np.ascontiguousarray(raw)] * np.ascontiguousarray(rsc)[:, None]
                            del raw, rsc
                        else:  # BF16 (30)
                            mm = np.memmap(base, dtype="<u2", mode="r", offset=src_off, shape=(rows, k))
                            x = _bf16_to_f32(np.ascontiguousarray(mm))
                            del mm
                        amax = float(np.max(np.abs(x)))
                        sc = float(np.float32(amax) / np.float32(448.0)) if amax > 0.0 else 1.0
                        q = _f32_to_e4m3fn(x / np.float32(sc), pool).tobytes()
                        synth_map[off : off + len(q)] = q
                        synth_map[sc_off : sc_off + 4] = np.array([sc], dtype="<f4").tobytes()
                    elif kind == "nvfp4_to_f8_pad":
                        _, src_off, src_sc_off, src_k, src_rows, dst_k, dst_rows, sc_off = job
                        t_sc = float(np.memmap(base, dtype="<f4", mode="r", offset=src_sc_off, shape=(1,))[0])
                        raw_n = src_rows * (src_k // 64) * 36
                        raw = np.ascontiguousarray(np.memmap(base, dtype=np.uint8, mode="r", offset=src_off, shape=(raw_n,)))
                        x_src = _dequant_nvfp4_blocks(raw, src_rows, src_k, t_sc)
                        del raw
                        x = np.zeros((dst_rows, dst_k), dtype=np.float32)
                        x[:src_rows, :src_k] = x_src
                        del x_src
                        amax = float(np.max(np.abs(x)))
                        sc = float(np.float32(amax) / np.float32(448.0)) if amax > 0.0 else 1.0
                        q = _f32_to_e4m3fn(x / np.float32(sc), pool).tobytes()
                        synth_map[off : off + len(q)] = q
                        synth_map[sc_off : sc_off + 4] = np.array([sc], dtype="<f4").tobytes()
                    elif kind == "router_fold":
                        _, w_off, s_off, embd_dim, n_exp = job
                        w = np.ascontiguousarray(np.memmap(base, dtype="<f4", mode="r", offset=w_off, shape=(n_exp, embd_dim)))
                        s = np.ascontiguousarray(np.memmap(base, dtype="<f4", mode="r", offset=s_off, shape=(embd_dim,)))
                        folded = (w.astype(np.float64) * s.astype(np.float64)[None, :] / math.sqrt(float(embd_dim))).astype("<f4")
                        fb = folded.tobytes()
                        synth_map[off : off + len(fb)] = fb

        if has_moe_experts:
            exp_map = mmap.mmap(-1, exp_total_bytes, tagname=tag + "-exp", access=mmap.ACCESS_WRITE)
            gate_e_bytes = n_ff_exp * sections.nvfp4_row_bytes(E)
            up_e_bytes = n_ff_exp * sections.nvfp4_row_bytes(E)
            down_e_bytes = E * sections.nvfp4_row_bytes(n_ff_exp)
            with open(base, "rb") as f:
                pos = 0
                for l in range(n_layers):
                    b = f"blk.{l}."
                    tg = tmap[b + "ffn_gate_exps.weight"]
                    tu = tmap[b + "ffn_up_exps.weight"]
                    td = tmap[b + "ffn_down_exps.weight"]
                    sg = np.ascontiguousarray(np.memmap(base, dtype="<f4", mode="r", offset=g.data_start + tmap[b + "ffn_gate_exps.scale"].offset, shape=(n_expert,)))
                    su = np.ascontiguousarray(np.memmap(base, dtype="<f4", mode="r", offset=g.data_start + tmap[b + "ffn_up_exps.scale"].offset, shape=(n_expert,)))
                    sd = np.ascontiguousarray(np.memmap(base, dtype="<f4", mode="r", offset=g.data_start + tmap[b + "ffn_down_exps.scale"].offset, shape=(n_expert,)))
                    g_base = g.data_start + tg.offset
                    u_base = g.data_start + tu.offset
                    d_base = g.data_start + td.offset
                    f.seek(g_base)
                    g_all = f.read(gate_e_bytes * n_expert)
                    f.seek(u_base)
                    u_all = f.read(up_e_bytes * n_expert)
                    f.seek(d_base)
                    d_all = f.read(down_e_bytes * n_expert)
                    for e in range(n_expert):
                        g_slice = g_all[e * gate_e_bytes : (e + 1) * gate_e_bytes]
                        u_slice = u_all[e * up_e_bytes : (e + 1) * up_e_bytes]
                        d_slice = d_all[e * down_e_bytes : (e + 1) * down_e_bytes]
                        tail = np.array([sg[e], su[e], sd[e], 0.0], dtype="<f4").tobytes()
                        exp_map[pos : pos + gate_e_bytes] = g_slice
                        pos += gate_e_bytes
                        exp_map[pos : pos + up_e_bytes] = u_slice
                        pos += up_e_bytes
                        exp_map[pos : pos + down_e_bytes] = d_slice
                        pos += down_e_bytes
                        exp_map[pos : pos + 16] = tail
                        pos += 16
                    del g_all, u_all, d_all

        illama_ref: dict[str, str] = {"model": str(base)}
        if synth_len > 0:
            illama_ref["synth"] = f"basalt-ram:{synth_len}:{tag}-synth"
        if has_moe_experts:
            illama_ref["experts"] = f"basalt-ram:{exp_total_bytes}:{tag}-exp"

        meta = {
            "format": "basalt",
            "version": 2,
            "arch": "gemma4",
            "name": f"{kv.get('general.name', base.stem)} basalama reference",
            "gguf_kv": kv,
            "tensors": tensor_refs,
            "illama_reference": illama_ref,
        }
        wr = ModelWriter(str(manifest), exclusive=True)
        with tempfile.TemporaryDirectory(dir=work_dir) as temp:
            for item in convert.export_tokenizer(base, Path(temp)):
                wr.add_bytes("tokenizer/" + item.name, item.read_bytes())
        if has_moe_experts:
            wr.add_bytes("experts.layout", exp_layout_bytes)
        wr.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
        wr.close()

        check = ModelFile(str(manifest))
        if not all(check.verify(section) for section in check.names()):
            raise RuntimeError("Gemma 4 reference manifest verification failed")
        msize = manifest.stat().st_size
        del check, wr, meta, tensor_refs, kv, g, tmap, synth_jobs
        gc.collect()

        def _release_gemma_maps() -> None:
            nonlocal exp_map, synth_map
            for m in (exp_map, synth_map):
                if m is not None:
                    try:
                        m.close()
                    except OSError:
                        pass
            exp_map = synth_map = None

        yield ReferenceSession(
            manifest_path=manifest,
            model_path=base,
            engram_path=base,
            dense_bytes=synth_len,
            hc8_bytes=exp_total_bytes,
            manifest_bytes=msize,
            tag=tag,
            _release_cb=_release_gemma_maps,
        )
    finally:
        try:
            manifest.unlink(missing_ok=True)
        except OSError:
            pass
        for m in (exp_map, synth_map):
            if m is not None:
                try:
                    m.close()
                except OSError:
                    pass


@contextmanager
def open_gguf_reference(
    model_path: str | Path,
    cache_dir: str | Path,
) -> Iterator[ReferenceSession]:
    """Create a lightweight temporary .basalt reference manifest pointing directly at an existing read-only GGUF.

    Used by direct-GGUF Basalt architectures (e.g. qwen35 dense NVFP4) without copying any weights.
    """
    _ensure_basalt_tools_on_path()
    import convert  # type: ignore
    import model_sections as sections  # type: ignore
    from model_file import ModelFile, ModelWriter  # type: ignore

    base = Path(model_path).resolve(strict=True)
    work_dir = Path(cache_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    g = sections.GGUFFile(base)
    kv = {k: v for k, v in g.metadata.items() if not k.startswith("illama.")}
    arch = kv.get("general.architecture", "")
    tensor_names = {t.name for t in g.tensors}
    if arch in ("qwen35", "qwen35moe"):
        bc_key = f"{arch}.block_count"
        bc = int(kv.get(bc_key) or 0)
        if bc > 1 and f"blk.{bc - 1}.nextn.eh_proj.weight" in tensor_names:
            kv[bc_key] = bc - 1

    tensor_refs = {
        t.name: {
            "type_id": t.type_id,
            "shape": list(t.shape),
            "offset": g.data_start + t.offset,
            "bytes": t.expected_bytes(),
        }
        for t in g.tensors
    }

    uid = uuid.uuid4().hex
    # Own the directory before opening the exclusive writer: its constructor
    # can fail after creating a partial file. Never clean up another session's
    # path, even on a filename collision.
    with tempfile.TemporaryDirectory(prefix="reference-gguf-", dir=work_dir, ignore_cleanup_errors=True) as owned:
        manifest = Path(owned) / f"reference-gguf-{uid}.basalt"
        meta = {
            "format": "basalt",
            "version": 2,
            "arch": arch,
            "name": f"{kv.get('general.name', base.stem)} basalama reference",
            "gguf_kv": kv,
            "tensors": tensor_refs,
            "illama_reference": {
                "model": str(base),
            },
        }
        wr = ModelWriter(str(manifest), exclusive=True)
        # Finalize on success, but also release the Windows file handle if
        # tokenizer export, section writing, or finalization raises.
        with wr.f:
            with tempfile.TemporaryDirectory(dir=work_dir) as temp:
                for item in convert.export_tokenizer(base, Path(temp)):
                    wr.add_bytes("tokenizer/" + item.name, item.read_bytes())
            wr.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
            wr.close()

        check = ModelFile(str(manifest))
        if not all(check.verify(section) for section in check.names()):
            raise RuntimeError("GGUF reference manifest verification failed")
        msize = manifest.stat().st_size
        del check, wr, meta, tensor_refs, kv, g
        gc.collect()

        yield ReferenceSession(
            manifest_path=manifest,
            model_path=base,
            engram_path=base,
            dense_bytes=0,
            hc8_bytes=0,
            manifest_bytes=msize,
            tag=f"gguf-{uid}",
        )


@contextmanager
def open_museglimmer_reference(
    model_path: str | Path,
    cache_dir: str | Path,
    *,
    draft_path: str | Path | None = None,
    mmproj_path: str | Path | None = None,
) -> Iterator[ReferenceSession]:
    """Create a lightweight zero-copy .basalt manifest pointing to Muse Glimmer GGUF + optional external draft/vision GGUFs."""
    _ensure_basalt_tools_on_path()
    import model_sections as sections  # type: ignore
    from model_file import ModelWriter  # type: ignore

    base = Path(model_path).resolve(strict=True)
    work_dir = Path(cache_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    base_gg = sections.GGUFFile(base)
    kv = dict(base_gg.metadata)
    external_sources: dict[str, str] = {"gguf": str(base)}
    tensors: dict[str, dict] = {}
    for t in base_gg.tensors:
        tensors[t.name] = {
            "type_id": int(t.type_id),
            "shape": [int(d) for d in t.shape],
            "offset": int(base_gg.data_start + t.offset),
            "bytes": int(t.expected_bytes()),
            "section": "gguf",
        }

    dflash_mounted = bool(kv.get("museglimmer.dflash.block_count"))
    if draft_path:
        dp = Path(draft_path).resolve(strict=True)
        dgg = sections.GGUFFile(dp)
        for k, v in dgg.metadata.items():
            if k.startswith("museglimmer.dflash."):
                kv[k] = v
        external_sources["dflash"] = str(dp)
        for t in dgg.tensors:
            tensors[t.name] = {
                "type_id": int(t.type_id),
                "shape": [int(d) for d in t.shape],
                "offset": int(dgg.data_start + t.offset),
                "bytes": int(t.expected_bytes()),
                "section": "dflash",
            }
        dflash_mounted = bool(kv.get("museglimmer.dflash.block_count"))

    if mmproj_path:
        vp = Path(mmproj_path).resolve(strict=True)
        vgg = sections.GGUFFile(vp)
        for k, v in vgg.metadata.items():
            if k.startswith("museglimmer.vision."):
                kv[k] = v
        external_sources["vision"] = str(vp)
        for t in vgg.tensors:
            tensors[t.name] = {
                "type_id": int(t.type_id),
                "shape": [int(d) for d in t.shape],
                "offset": int(vgg.data_start + t.offset),
                "bytes": int(t.expected_bytes()),
                "section": "vision",
            }

    # Extract tokenizer sections stored in basalt.tokenizer.* KV keys (or fall back to tokenizer.ggml.*)
    tok_sections: dict[str, bytes] = {}
    for sec_key in ("tokenizer/tokenizer.json", "tokenizer/vocab.json", "tokenizer/merges.txt",
                    "tokenizer/token_type.json", "tokenizer/chat_template.jinja"):
        kv_key = "basalt." + sec_key.replace("/", ".")
        raw_val = kv.pop(kv_key, None)
        if isinstance(raw_val, str) and raw_val:
            tok_sections[sec_key] = raw_val.encode("utf-8")
    if "tokenizer/chat_template.jinja" not in tok_sections and isinstance(kv.get("tokenizer.chat_template"), str):
        tok_sections["tokenizer/chat_template.jinja"] = kv["tokenizer.chat_template"].encode("utf-8")

    # Strip large token arrays from meta JSON (keep count metadata only, matching checkpoint_museglimmer.py)
    meta_kv = {}
    for k, v in kv.items():
        if k == "tokenizer.ggml.tokens" and isinstance(v, list):
            meta_kv[k] = [0] * len(v)
        elif k in ("tokenizer.ggml.merges", "tokenizer.ggml.token_type", "tokenizer.ggml.scores"):
            continue
        else:
            meta_kv[k] = v

    uid = uuid.uuid4().hex
    manifest_path = work_dir / f"reference-muse-{uid}.basalt"
    wr = ModelWriter(str(manifest_path))
    try:
        for sec_name, payload in tok_sections.items():
            wr.add_bytes(sec_name, payload)
        meta = {
            "format": "basalt",
            "version": 2,
            "arch": "museglimmer",
            "gguf_kv": meta_kv,
            "tensors": tensors,
            "external_sources": external_sources,
            "illama_reference": {**external_sources, "model": str(base)},
        }
        wr.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
        wr.close()
    except Exception:
        wr.f.close()
        manifest_path.unlink(missing_ok=True)
        raise

    try:
        msize = manifest_path.stat().st_size
        yield ReferenceSession(
            manifest_path=manifest_path,
            model_path=base,
            engram_path=None,
            dense_bytes=0,
            hc8_bytes=0,
            manifest_bytes=msize,
            tag=f"muse-gguf-{uid}",
            dflash2_mounted=dflash_mounted,
        )
    finally:
        manifest_path.unlink(missing_ok=True)


@contextmanager
def open_model_reference(
    model_info: dict,
    engram_path: Optional[str | Path],
    cache_dir: str | Path,
    *,
    rear_stage_cut: int | None = None,
    stage_segments: list[tuple[int, int]] | None = None,
) -> Iterator[ReferenceSession]:
    """Unified architecture-aware reference loader dispatcher (never modifies common decode loops)."""
    arch = str(model_info.get("arch") or "")
    draft_path = model_info.get("mtp_path")
    draft_options = {"draft_kind": str(model_info["draft_kind"])} if model_info.get("draft_kind") else {}
    if draft_path and arch not in ("qwen4exp", "museglimmer"):
        raise ValueError(f"Basalama cannot mount an external draft module for {arch} yet.")
    if rear_stage_cut is not None and arch != "qwen4exp":
        raise ValueError(f"PLE omission is not supported for {arch}.")
    if arch == "qwen4exp":
        if not engram_path and rear_stage_cut is None:
            raise ValueError("qwen4exp 모델은 호환되는 Engram 모듈이 필요합니다.")
        segs = stage_segments if stage_segments is not None else model_info.get("stage_segments")
        extra_opts = dict(draft_options)
        if segs is not None:
            extra_opts["stage_segments"] = segs
        with open_qwen4exp_reference(model_info["path"], engram_path, cache_dir, draft_path=draft_path,
                                     rear_stage_cut=rear_stage_cut, **extra_opts) as ref:
            yield ref
    elif arch == "museglimmer":
        if engram_path:
            raise ValueError("Muse Glimmer는 외부 Engram 모듈을 사용하지 않습니다.")
        mmproj_path = model_info.get("mmproj_path")
        if model_info.get("format") == "basalt-pack" and not draft_path and not mmproj_path:
            from .deepseek_pack import open_native_pack
            path = Path(model_info["path"]).resolve(strict=True)
            _, info = open_native_pack(path)
            if info["arch"] != arch:
                raise ValueError("Expected a Muse Glimmer pack.")
            yield ReferenceSession(path, path, path, 0, 0, 0, "native-muse", dflash2_mounted=info["dflash_embedded"])
        else:
            with open_museglimmer_reference(model_info["path"], cache_dir, draft_path=draft_path, mmproj_path=mmproj_path) as ref:
                yield ref
    elif arch == "deepseek41":
        if model_info.get("format") != "basalt-pack":
            raise ValueError("DeepSeek 단독 실행에는 전체 .basalt 팩이 필요합니다. GGUF 레이어 조각은 분산 실행 전용입니다.")
        if engram_path or model_info.get("mmproj_path"):
            raise ValueError("DeepSeek 단독 실행은 팩에 포함된 Engram만 사용하며 외부 프로젝터를 지원하지 않습니다.")
        from .deepseek_pack import open_deepseek_pack
        path = Path(model_info["path"]).resolve(strict=True)
        _, info = open_deepseek_pack(path)
        yield ReferenceSession(path, path, path, 0, 0, 0, "native-deepseek",
                               dspark_mounted=info["dspark_embedded"])
    elif arch == "gemma4":
        with open_gemma4_reference(model_info["path"], cache_dir) as ref:
            yield ref
    elif arch in ("qwen35", "qwen35moe"):
        with open_gguf_reference(model_info["path"], cache_dir) as ref:
            yield ref
    else:
        raise ValueError(f"참조 로더가 아직 지원하지 않는 아키텍처입니다: {arch}")
