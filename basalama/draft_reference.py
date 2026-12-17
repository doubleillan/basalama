"""Translate the installed Qwen4 DFlash2 GGUF to the native draft section, never the base weights."""
from __future__ import annotations

import math
from pathlib import Path
from functools import lru_cache

import numpy as np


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
