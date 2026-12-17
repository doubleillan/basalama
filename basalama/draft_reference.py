"""Translate compatible Qwen4Exp draft GGUFs to native sections, never the base weights."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from functools import lru_cache

import numpy as np


# Token-ID order shared by the installed Qwen3.8 Flash Next NVFP4 and IQ3 bodies.
# The Q2_0 sidecar carries IDs, not a tokenizer. Restrict this bridge to the
# known tokenizer and geometry rather than accepting arbitrary same-size vocabularies.
_QFN_TOKEN_SHA256 = "4e270508876a1377fefdb2b581cd5634bbe60d83269020a6996f4346960ebe1d"
_QFN_MTP_ARCH = "qwen4exp-mtp"
_QFN_MTP_TARGET = {
    "embedding_length": 2560,
    "expert_count": 512,
    "expert_feed_forward_length": 640,
    "attention.head_count": 24,
    "attention.head_count_kv": 2,
    "attention.key_length": 256,
    "attention.value_length": 256,
    "hyper_connection.count": 4,
    "hyper_connection.low_rank": 320,
}


def _qfn_mtp_tensor_specs():
    # Source shapes are GGUF's columns-first order. The first two dimensions
    # of the fused gate/up tensor store gate rows then up rows for each expert.
    top = {
        "fc_embedding.weight": (2560, 2560),
        "fc_hidden.weight": (2560, 2560),
        "pre_fc_norm_embedding.weight": (2560,),
        "pre_fc_norm_hidden.weight": (10240,),
        "hyper_connection_mixer.hc_norm.weight": (10240,),
        "hyper_connection_mixer.input_mix_weight_down.weight": (10240, 320),
        "hyper_connection_mixer.input_mix_weight_up.weight": (320, 10240),
    }
    layer = {
        "mlp.gate.weight": (2560, 512),
        "mlp.shared_expert_gate.weight": (2560, 1),
        "mlp.shared_expert.gate_proj.weight": (2560, 640),
        "mlp.shared_expert.up_proj.weight": (2560, 640),
        "mlp.shared_expert.down_proj.weight": (640, 2560),
        "self_attn.q_proj.weight": (2560, 12288),
        "self_attn.k_proj.weight": (2560, 512),
        "self_attn.v_proj.weight": (2560, 512),
        "self_attn.o_proj.weight": (6144, 2560),
        "self_attn.q_norm.weight": (256,),
        "self_attn.k_norm.weight": (256,),
        "self_attn.indexer.index_qk_proj.weight": (2560, 640),
        "self_attn.indexer.q_layernorm.weight": (128,),
        "self_attn.indexer.k_layernorm.weight": (128,),
        "mlp.experts.gate_up_proj": (2560, 1280, 512),
        "mlp.experts.down_proj": (640, 2560, 512),
    }
    for prefix in ("attn_hyper_connection", "mlp_hyper_connection"):
        for name, shape in (
            ("hc_norm.weight", (10240,)),
            ("input_mix_weight_down.weight", (10240, 320)),
            ("input_mix_weight_up.weight", (320, 10240)),
            ("block_inject_weight.weight", (10240, 4)),
        ):
            layer[f"{prefix}.{name}"] = shape
    return {**{"mtp." + k: v for k, v in top.items()}, **{"mtp.layers.0." + k: v for k, v in layer.items()}}


@dataclass(frozen=True)
class _MtpDense:
    name: str
    kind: str
    rows: int
    cols: int
    offset: int
    nbytes: int
    source_offset: int
    source_bytes: int


@dataclass(frozen=True)
class _QfnMtpPlan:
    path: Path
    fingerprint: tuple
    dense: tuple[_MtpDense, ...]
    gate_up_offset: int
    down_offset: int
    vocab: bytes

    @property
    def dense_index(self) -> bytes:
        return "".join(f"{t.name} {t.kind} {t.rows} {t.cols} {t.offset} {t.nbytes}\n"
                       for t in self.dense).encode("ascii")


def _file_fingerprint(path: Path) -> tuple:
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def plan_qfn_mtp(path: Path, target: dict) -> _QfnMtpPlan:
    """Prove layout and target compatibility without reading tensor payloads."""
    import model_sections as S

    path = path.resolve(strict=True)
    before = _file_fingerprint(path)
    src = S.GGUFFile(path)
    target_tokens = target.get("tokenizer.ggml.tokens")
    trunk = target.get("qwen4exp.block_count")
    nextn = target.get("qwen4exp.nextn_predict_layers", 0)
    if (target.get("general.architecture") != "qwen4exp"
            or type(trunk) is not int or type(nextn) is not int or trunk - nextn != 48
            or any(target.get("qwen4exp." + k) != v for k, v in _QFN_MTP_TARGET.items())
            or not isinstance(target_tokens, list) or len(target_tokens) != 248320
            or hashlib.sha256(json.dumps(target_tokens, ensure_ascii=True, separators=(",", ":")).encode("ascii"))
               .hexdigest() != _QFN_TOKEN_SHA256):
        raise ValueError("QFN MTP requires the Qwen3.8 Flash Next tokenizer and 48-layer geometry.")
    kv = src.metadata
    if kv.get("general.architecture") != _QFN_MTP_ARCH or kv.get("illama.mtp.expert_format") != "q2_0":
        raise ValueError("QFN MTP requires a qwen4exp-mtp Q2_0 sidecar GGUF.")
    vocab = kv.get("illama.mtp.draft_vocab")
    if (not isinstance(vocab, list) or not 1 <= len(vocab) <= len(target_tokens)
            or any(type(v) is not int or not 0 <= v < len(target_tokens) for v in vocab)
            or len(set(vocab)) != len(vocab)):
        raise ValueError("QFN MTP requires unique, in-range embedded draft vocabulary IDs.")

    specs = _qfn_mtp_tensor_specs()
    if len(src.tensors) != len(specs) or set(specs) != {t.name for t in src.tensors}:
        raise ValueError("QFN MTP sidecar must supply exactly the supported 31 tensors.")
    alignment = kv.get("general.alignment", 32)
    if type(alignment) is not int or not 1 <= alignment <= 4096 or alignment & (alignment - 1):
        raise ValueError("QFN MTP GGUF has an invalid alignment.")
    dense, spans, expert_offsets = [], [], {}
    pos = 0
    for t in sorted(src.tensors, key=lambda x: x.name):
        shape = specs[t.name]
        typ = 42 if ".experts." in t.name else 0 if len(shape) == 1 else 30
        if tuple(t.shape) != shape or t.type_id != typ:
            raise ValueError(f"QFN MTP tensor has incompatible geometry or type: {t.name}")
        size = t.expected_bytes()
        off = src.data_start + t.offset
        if (not size or t.offset < 0 or t.offset % alignment or off < src.data_start
                or off + size > before[2]):
            raise ValueError(f"QFN MTP tensor is unaligned or out of bounds: {t.name}")
        spans.append((off, off + size))
        short = t.name.removeprefix("mtp.").removeprefix("layers.0.")
        if typ == 42:
            expert_offsets[short] = off
            continue
        rows, cols = (1, shape[0]) if typ == 0 else (shape[1], shape[0])
        kind = "f32" if typ == 0 else "q8_0" if short in S.MTP_Q8 else "bf16"
        expected = rows * cols // 32 * 34 if kind == "q8_0" else size
        pos = (pos + 255) & ~255
        dense.append(_MtpDense(short, kind, rows, cols, pos, expected, off, size))
        pos += expected
    spans.sort()
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("QFN MTP GGUF tensors overlap.")
    if _file_fingerprint(path) != before:
        raise ValueError("QFN MTP source changed while reading its header.")
    return _QfnMtpPlan(path, before, tuple(dense), expert_offsets["mlp.experts.gate_up_proj"],
                       expert_offsets["mlp.experts.down_proj"], np.asarray(vocab, dtype="<i4").tobytes())


def check_qfn_mtp(path: Path, target: Path) -> None:
    path, target = path.resolve(strict=True), target.resolve(strict=True)
    _cached_qfn_mtp_check(path, _file_fingerprint(path), target, _file_fingerprint(target))


@lru_cache(maxsize=32)
def _cached_qfn_mtp_check(path, _path_stat, target, _target_stat) -> None:
    from .reference_loader import _ensure_basalt_tools_on_path

    _ensure_basalt_tools_on_path()
    import model_sections as S

    plan_qfn_mtp(path, S.GGUFFile(target).metadata)


def _read_draft_range(source, offset: int, size: int) -> bytes:
    source.seek(offset)
    raw = source.read(size)
    if len(raw) != size:
        raise ValueError("QFN MTP sidecar was truncated during loading.")
    return raw


def pack_qfn_mtp_dense(plan: _QfnMtpPlan) -> bytes:
    """Match Basalt CheckpointMtp's six-column index and aligned dense bytes."""
    import model_sections as S

    result = bytearray()
    with plan.path.open("rb") as source:
        for t in plan.dense:
            raw = _read_draft_range(source, t.source_offset, t.source_bytes)
            if t.kind == "f32":
                # Source norms use GemmaRMSNorm, the native drafter takes w + 1.
                values = np.frombuffer(raw, dtype="<f4")
                if not np.isfinite(values).all():
                    raise ValueError(f"Invalid QFN MTP norm values: {t.name}")
                raw = (values + np.float32(1)).astype("<f4", copy=False).tobytes()
            elif t.kind == "q8_0":
                values = S._bf16_to_f32(np.frombuffer(raw, dtype="<u2"))
                if not np.isfinite(values).all():
                    raise ValueError(f"Invalid QFN MTP projection values: {t.name}")
                raw = S.q8_0(values)
            if len(raw) != t.nbytes or len(result) > t.offset:
                raise ValueError(f"QFN MTP native dense layout mismatch: {t.name}")
            result.extend(bytes(t.offset - len(result)))
            result.extend(raw)
    return bytes(result)


def _qfn_mtp_experts(plan: _QfnMtpPlan):
    """Yield one losslessly rearranged native Q2_0 expert blob at a time."""
    import model_sections as S

    h, ff, ne = 2560, 640, 512
    gu_size, dn_size = (2 * ff) * (h // 64) * 18, h * (ff // 64) * 18
    with plan.path.open("rb") as source:
        for index in range(ne):
            gate_up = np.frombuffer(_read_draft_range(source, plan.gate_up_offset + index * gu_size, gu_size),
                                    dtype=np.uint8).reshape(2 * ff, h // 64, 18)
            down = np.frombuffer(_read_draft_range(source, plan.down_offset + index * dn_size, dn_size),
                                 dtype=np.uint8).reshape(h, ff // 64, 18)
            yield S.mtp_blob(gate_up, down)


def add_qfn_mtp(writer, plan: _QfnMtpPlan, dense: bytes) -> None:
    if not plan.dense or len(dense) != plan.dense[-1].offset + plan.dense[-1].nbytes:
        raise ValueError("QFN MTP native dense section size mismatch.")
    writer.add_bytes("mtp/dense", dense)
    writer.add_bytes("mtp/dense.index", plan.dense_index)
    expert_size = writer.add_chunks("mtp/experts", _qfn_mtp_experts(plan))
    if expert_size != 512 * 3 * (2560 * 640 * 18 // 64):
        raise ValueError("QFN MTP native expert section size mismatch.")
    writer.add_bytes("mtp/draft_vocab", plan.vocab)
    if _file_fingerprint(plan.path) != plan.fingerprint:
        raise ValueError("QFN MTP source changed while mounting it.")


def _plan_qwen4_dflash2(path: Path, target: dict):
    import model_sections as S

    src = S.GGUFFile(path)
    kv = src.metadata
    if kv.get("general.architecture") != "dflash":
        raise ValueError(f"Qwen4Exp external draft must be a DFlash2 GGUF; {path.name} is not DFlash2.")

    def integer(key, default=0):
        value = kv.get("dflash." + key, default)
        if type(value) is not int or not 0 < value < (1 << 31):
            raise ValueError(f"Unsupported DFlash2 setting: {key}={value!r}")
        return value

    layers, width = integer("block_count"), integer("embedding_length")
    block, window = integer("block_size"), integer("attention.sliding_window")
    heads, kv_heads = integer("attention.head_count"), integer("attention.head_count_kv")
    head_dim = integer("attention.key_length")
    ff, group, rank, top = (integer(key) for key in (
        "feed_forward_length", "conv_group_size", "selector_rank", "selector_top_k"))
    theta, eps = (float(kv["dflash." + key]) for key in (
        "rope.freq_base", "attention.layer_norm_rms_epsilon"))
    causal = kv.get("dflash.attention.causal", False)
    targets = kv.get("dflash.target_layers")
    mask = kv.get("tokenizer.ggml.mask_token_id")
    tok = kv.get("tokenizer.ggml.tokens")
    vocab = len(tok) if isinstance(tok, list) else 0
    target_layers = int(target.get("qwen4exp.block_count") or 0) - int(target.get("qwen4exp.nextn_predict_layers") or 0)
    if width != target.get("qwen4exp.embedding_length") or not vocab or tok != target.get("tokenizer.ggml.tokens"):
        raise ValueError("DFlash2 GGUF and Qwen4Exp must have the same hidden width and token IDs.")
    if (not isinstance(targets, list) or not targets
            or any(type(layer) is not int or not 0 <= layer < target_layers - 1 for layer in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError("DFlash2 has invalid target layers for this Qwen4Exp model.")
    if (not 2 <= block <= 16 or layers > 128 or top > 64 or head_dim != 128 or heads % kv_heads or width % group
            or integer("attention.value_length") != head_dim or integer("conv_kernel_size") != 2
            or kv.get("dflash.attention.sliding_window_pattern") != [True] * layers
            or type(causal) is not bool or type(mask) is not int or not 0 <= mask < vocab
            or not math.isfinite(theta) or theta <= 0 or not math.isfinite(eps) or eps <= 0):
        raise ValueError("DFlash2 GGUF uses a geometry that the Qwen4Exp draft engine does not support.")

    # Native GGUF shapes use columns first. The DFlash2 section records rows first.
    x = heads * head_dim
    y = kv_heads * head_dim
    g = 4 * (width // group)
    pairs = {
        "fc.weight": ("fc.weight", [width * len(targets), width], True),
        "hidden_norm.weight": ("enc.output_norm.weight", [width], False),
        "norm.weight": ("output_norm.weight", [width], False),
        "candidate_selector.hidden_projection.weight": ("selector_hidden.weight", [width, rank], True),
        "candidate_selector.predecessor_codebook": ("selector_predecessor.weight", [rank, vocab], False),
        "candidate_selector.successor_codebook": ("selector_successor.weight", [rank, vocab], False),
    }
    for layer in range(layers):
        for dst, source, shape, matrix in (
            ("input_layernorm.weight", "attn_norm.weight", [width], False),
            ("post_attention_layernorm.weight", "ffn_norm.weight", [width], False),
            ("self_attn.q_proj.weight", "attn_q.weight", [width, x], True),
            ("self_attn.k_proj.weight", "attn_k.weight", [width, y], True),
            ("self_attn.v_proj.weight", "attn_v.weight", [width, y], True),
            ("self_attn.o_proj.weight", "attn_output.weight", [x, width], True),
            ("self_attn.q_norm.weight", "attn_q_norm.weight", [head_dim], False),
            ("self_attn.k_norm.weight", "attn_k_norm.weight", [head_dim], False),
            ("mlp.gate_proj.weight", "ffn_gate.weight", [width, ff], True),
            ("mlp.up_proj.weight", "ffn_up.weight", [width, ff], True),
            ("mlp.down_proj.weight", "ffn_down.weight", [ff, width], True),
            ("attention_conv.base_kernel", "attn_conv_base", [width, 2, 2], False),
            ("attention_conv.kernel_projection.weight", "attn_conv_proj.weight", [width, g], True),
            ("mlp_conv.base_kernel", "ffn_conv_base", [width, 2, 2], False),
            ("mlp_conv.kernel_projection.weight", "ffn_conv_proj.weight", [width, g], True),
        ):
            pairs[f"layers.{layer}.{dst}"] = (f"blk.{layer}.{source}", shape, matrix)

    tensors = {}
    table = {t.name: t for t in src.tensors}
    pos = 0
    chunks = []
    source_size = path.stat().st_size
    for name, (source, shape, matrix) in pairs.items():
        t = table.get(source)
        if t is None or list(t.shape) != shape or t.type_name not in ("BF16", "F32", "Q8_0"):
            raise ValueError(f"DFlash2 tensor missing, wrong shape, or unsupported type: {source}")
        input_bytes = t.expected_bytes()
        offset = src.data_start + t.offset
        if offset < src.data_start or offset + input_bytes > source_size:
            raise ValueError(f"DFlash2 tensor outside GGUF file: {source}")
        kind = "Q8_0" if matrix and t.type_name == "Q8_0" else "BF16"
        if t.type_name == "Q8_0" and shape[0] % 32:
            raise ValueError(f"DFlash2 Q8_0 tensor has a partial row block: {source}")
        size = input_bytes if kind == t.type_name else math.prod(shape) * 2
        padding = -pos % 256
        pos += padding
        tensors[name] = {"offset": pos, "bytes": size, "type": kind, "shape": list(reversed(shape))}
        chunks.append((padding, offset, input_bytes, t.type_name, kind))
        pos += size

    for layer in range(layers):
        prefix = f"layers.{layer}."
        for same_kind in (
            ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
            ("mlp.gate_proj.weight", "mlp.up_proj.weight"),
        ):
            if len({tensors[prefix + key]["type"] for key in same_kind}) != 1:
                raise ValueError("DFlash2 projections within a fused product must use the same type.")
    record = {"section": "dflash2", "format": "tensors", "layers": layers, "block": block, "window": window,
              "heads": heads, "kv_heads": kv_heads, "head_dim": head_dim, "ff": ff, "conv_group": group,
              "rank": rank, "top_k": top, "rope_theta": theta, "eps": eps, "causal": causal,
              "mask_token_id": mask, "target_layers": targets, "bytes": pos, "tensors": tensors}
    return record, chunks


def check_qwen4_dflash2(path: Path, target: Path) -> None:
    path, target = path.resolve(strict=True), target.resolve(strict=True)

    def fingerprint(file):
        st = file.stat()
        return st.st_size, st.st_mtime_ns, st.st_ino

    _cached_qwen4_dflash2_check(path, fingerprint(path), target, fingerprint(target))


@lru_cache(maxsize=32)
def _cached_qwen4_dflash2_check(path, _path_stat, target, _target_stat) -> None:
    from .reference_loader import _ensure_basalt_tools_on_path

    _ensure_basalt_tools_on_path()
    import model_sections as S

    _plan_qwen4_dflash2(path, S.GGUFFile(target).metadata)


def add_qwen4_dflash2(writer, path: Path, target: dict) -> dict:
    import model_sections as S

    record, chunks = _plan_qwen4_dflash2(path, target)

    def payload():
        with path.open("rb") as f:
            for pad, off, nbytes, source_kind, dest_kind in chunks:
                if pad:
                    yield bytes(pad)
                f.seek(off)
                unit = 34 if source_kind == "Q8_0" else 4 if source_kind == "F32" else 2
                step = unit * (1 << 16)
                while nbytes:
                    amount = min(step, nbytes)
                    raw = f.read(amount)
                    if len(raw) != amount:
                        raise ValueError("DFlash2 GGUF was truncated during loading.")
                    yield raw if source_kind == dest_kind else S.bf16_bytes(
                        np.frombuffer(raw, dtype=np.uint8), source_kind)
                    nbytes -= amount

    size = writer.add_chunks("dflash2", payload())
    if size != record["bytes"]:
        raise ValueError("DFlash2 native draft section size does not match the tensor table.")
    return record
