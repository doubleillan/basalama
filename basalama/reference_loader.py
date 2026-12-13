"""Anonymous RAM mapping + temporary .basalt manifest reference loader.

Reuses Basalt's `tools/convert` and `tools/model_file.py` to serve original GGUF
weights and external engram (PLE) tables read-only without copying or modifying
any source weight files.

Lifetime contract:
- The process holding this context manager MUST stay alive while `basalt.exe`
  uses the `basalt-ram:` mappings.
- On normal exit, error, or interruption, ONLY the temporary manifest and RAM
  mappings created by this instance are cleaned up.
"""

from __future__ import annotations

import json
import mmap
import sys
import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from .config import REPO_ROOT


def _ensure_basalt_tools_on_path() -> None:
    tools_dir = REPO_ROOT / "tools"
    convert_dir = tools_dir / "convert"
    for p in (str(convert_dir), str(tools_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)


@dataclass(frozen=True)
class ReferenceSession:
    manifest_path: Path
    model_path: Path
    engram_path: Path
    dense_bytes: int
    hc8_bytes: int
    manifest_bytes: int
    tag: str


@contextmanager
def open_qwen4exp_reference(
    model_path: str | Path,
    engram_path: str | Path,
    cache_dir: str | Path,
) -> Iterator[ReferenceSession]:
    """Create anonymous RAM mappings + temporary .basalt manifest for a qwen4exp NVFP4 GGUF + Q8_0 engram."""
    _ensure_basalt_tools_on_path()
    import convert  # type: ignore
    import hc8  # type: ignore
    import model_sections as sections  # type: ignore
    from model_file import ModelFile, ModelWriter  # type: ignore

    base = Path(model_path).resolve(strict=True)
    engram = Path(engram_path).resolve(strict=True)
    work_dir = Path(cache_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    source_model = sections.SourceModel([base])
    table = sections.GGUFFile(engram)
    if len(table.tensors) != 1 or table.tensors[0].name != "per_layer_token_embd.weight":
        raise ValueError(f"engram GGUF must contain single per_layer_token_embd.weight tensor: {engram}")

    arch = sections.QWEN
    kv = {k: v for k, v in source_model.files[0].metadata.items() if not k.startswith("illama.")}
    arch.split_source(source_model, kv)
    dense = sections.Dense(source_model, True, arch)
    expert = sections.Experts(source_model)
    if not dense.todo:
        raise ValueError("no dense tensors found in source GGUF")
    if not all(record[1] == record[2] == record[6] == 40 for record in expert.layout):
        raise ValueError(
            "reference loader currently supports NVFP4 (type 40) expert layout; "
            f"detected non-NVFP4 expert types in {base.name}"
        )

    uid = uuid.uuid4().hex
    tag = f"Local\\BasaltIllama-{uid}"
    manifest = work_dir / f"reference-{uid}.basalt"
    dense_map: Optional[mmap.mmap] = None
    hc_map: Optional[mmap.mmap] = None

    try:
        dense_chunks = list(dense.chunks())
        dense_len = sum(len(c) for c in dense_chunks)
        dense_map = mmap.mmap(-1, max(dense_len, 1), tagname=tag + "-dense", access=mmap.ACCESS_WRITE)
        for chunk in dense_chunks:
            dense_map.write(chunk)
        del dense_chunks
        dense_index = dense.index_text()

        hc_bytes = hc8.section(
            lambda name, offset, size: dense_map[offset : offset + size] if name == "dense" else b"",
            dense_index,
            None,
        )
        hc_len = len(hc_bytes)
        hc_map = mmap.mmap(-1, hc_len, tagname=tag + "-hc", access=mmap.ACCESS_WRITE)
        hc_map.write(hc_bytes)
        del hc_bytes

        tensor_refs: dict[str, dict] = {}
        served = {name for name, _, _, _, _ in convert.source_tensors(source_model, arch.own_sections)[1]}
        expert_names = {name for row in expert.layout for name in row[5]}
        scale_names = {name[:-6] + "scale" for name in expert_names}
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
            "illama_reference": {
                "model": str(base),
                "engram": str(engram),
                "dense": f"basalt-ram:{dense_len}:{tag}-dense",
                "hc8": f"basalt-ram:{hc_len}:{tag}-hc",
            },
        }

        wr = ModelWriter(str(manifest), exclusive=True)
        with tempfile.TemporaryDirectory(dir=work_dir) as temp:
            for item in convert.export_tokenizer(base, Path(temp)):
                wr.add_bytes("tokenizer/" + item.name, item.read_bytes())
        wr.add_bytes("dense.index", dense_index)
        layout_rows = []
        expert_offset = 0
        for layer, gt, dt, _, blob, _, _ in expert.layout:
            layout_rows.append((layer, gt, dt, expert_offset, blob + sections.NVFP4_TAIL))
            expert_offset += (blob + sections.NVFP4_TAIL) * expert.n_expert
        wr.add_bytes("experts.layout", sections.nvfp4_layout_text(expert.n_expert, expert_offset, layout_rows))
        wr.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
        wr.close()

        check = ModelFile(str(manifest))
        if not all(check.verify(section) for section in check.names()):
            raise RuntimeError("reference manifest verification failed")

        manifest_size = manifest.stat().st_size
        # Release Python-side metadata/builders before yielding so host RAM is available to basalt.exe
        del check, wr, meta, tensor_refs, served, expert_names, scale_names, kv
        del layout_rows, dense_index, dense, expert, source_model, table
        import gc
        gc.collect()

        yield ReferenceSession(
            manifest_path=manifest,
            model_path=base,
            engram_path=engram,
            dense_bytes=dense_len,
            hc8_bytes=hc_len,
            manifest_bytes=manifest_size,
            tag=tag,
        )
    finally:
        try:
            manifest.unlink(missing_ok=True)
        except OSError:
            pass
        if hc_map is not None:
            try:
                hc_map.close()
            except OSError:
                pass
        if dense_map is not None:
            try:
                dense_map.close()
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
    import gc
    import model_sections as sections  # type: ignore
    from model_file import ModelFile, ModelWriter  # type: ignore

    base = Path(model_path).resolve(strict=True)
    work_dir = Path(cache_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    g = sections.GGUFFile(base)
    kv = dict(g.metadata)
    arch = kv.get("general.architecture", "")
    tensor_names = {t.name for t in g.tensors}
    if arch == "gemma4":
        import math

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
    manifest = work_dir / f"reference-gguf-{uid}.basalt"
    try:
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
    finally:
        try:
            manifest.unlink(missing_ok=True)
        except OSError:
            pass


@contextmanager
def open_model_reference(
    model_info: dict,
    engram_path: Optional[str | Path],
    cache_dir: str | Path,
) -> Iterator[ReferenceSession]:
    """Unified architecture-aware reference loader dispatcher (never modifies common decode loops)."""
    arch = str(model_info.get("arch") or "")
    if arch == "qwen4exp":
        if not engram_path:
            raise ValueError("qwen4exp 모델은 호환되는 Engram 모듈이 필요합니다.")
        with open_qwen4exp_reference(model_info["path"], engram_path, cache_dir) as ref:
            yield ref
    elif arch in ("qwen35", "qwen35moe", "gemma4"):
        with open_gguf_reference(model_info["path"], cache_dir) as ref:
            yield ref
    else:
        raise ValueError(f"참조 로더가 아직 지원하지 않는 아키텍처입니다: {arch}")
