"""Dense qwen35 wire boundary and zero-copy source extents for two stages.

This plans original GGUF ranges, not converted/duplicated weights or a GPU
runtime. Absolute block numbers are kept; only the front needs an embedding,
and only the rear needs the output norm/head. A token's raw residual (BF16,
not FP32, KV, or recurrent state) is the only tensor that crosses the cut.
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

from tools.gguf_reader import BLOCK_GEOMETRY, GGUFFile


_ARCH = "qwen35"
_LAYER = re.compile(r"blk\.(0|[1-9][0-9]{0,3})\.(.+)", re.ASCII)
_COMMON = {"attn_norm.weight", "post_attention_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}
_GDN = {"attn_qkv.weight", "attn_gate.weight", "ssm_conv1d.weight", "ssm_a", "ssm_dt.bias", "ssm_norm.weight",
        "ssm_alpha.weight", "ssm_beta.weight", "ssm_out.weight"}
_ATTENTION = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm.weight",
              "attn_k_norm.weight"}
_MAX_WIDTH = 65536


@dataclass(frozen=True, slots=True)
class TensorExtent:
    name: str
    offset: int
    size: int
    shape: tuple[int, ...]
    ggml_type: int


@dataclass(frozen=True, slots=True)
class Qwen35StageWeights:
    source: Path
    begin: int
    end: int
    gdn_layers: tuple[int, ...]
    attention_layers: tuple[int, ...]
    weights: tuple[TensorExtent, ...]

    @property
    def source_bytes(self) -> int:
        """Stored range bytes, excluding alignment, KV, GDN state and CUDA workspaces."""
        return sum(t.size for t in self.weights)


@dataclass(frozen=True, slots=True)
class Qwen35StageWeightsPlan:
    layers: int
    width: int
    vocab_size: int
    front: Qwen35StageWeights
    rear: Qwen35StageWeights
    draft_layers: int

    @property
    def handoff_bytes(self) -> int:
        return self.width * 2

    def decode_handoff(self, payload: str) -> bytes:
        """Check wire size/encoding and finite BF16 bit patterns; do not round."""
        if not isinstance(payload, str) or len(payload) != 2 * self.handoff_bytes:
            raise ValueError("qwen35: residual has the wrong byte count")
        try:
            raw = bytes.fromhex(payload)
        except ValueError as exc:
            raise ValueError("qwen35: invalid residual hex") from exc
        if len(raw) != self.handoff_bytes:
            raise ValueError("qwen35: invalid residual hex")
        if any((x & 0x7F80) == 0x7F80 for (x,) in struct.iter_unpack("<H", raw)):
            raise ValueError("qwen35: nonfinite residual")
        return raw


def _extent(g: GGUFFile, t, size: int) -> TensorExtent:
    shape = tuple(t.shape)
    offset = g.data_start + t.offset
    geom = BLOCK_GEOMETRY.get(t.type_name)
    n = t.expected_bytes()
    if (not shape or not all(shape) or not geom or not n or shape[0] % geom[0] or offset < g.data_start or
            t.offset % g.alignment or offset > size or n > size - offset):
        raise ValueError(f"qwen35: invalid source extent for {t.name}")
    return TensorExtent(t.name, offset, n, shape, t.type_id)


def _positive(meta: dict, name: str, limit: int) -> int:
    v = meta.get(f"{_ARCH}.{name}")
    if type(v) is not int or not 0 < v <= limit:
        raise ValueError(f"qwen35: invalid {name}")
    return v


def plan_qwen35_stage_weights(source: Path | str, cut: int) -> Qwen35StageWeightsPlan:
    """Inspect an existing single-file dense GGUF; never read or copy tensor payloads."""
    source = Path(source).resolve(strict=True)
    g = GGUFFile(source)
    meta = g.metadata
    if (meta.get("general.architecture") != _ARCH or meta.get("qwen35.expert_count", 0) != 0 or
            meta.get("split.count", 1) != 1 or "illama.stage.lo" in meta or "illama.stage.hi" in meta):
        raise ValueError("qwen35: a complete single-file dense source is required")
    total = _positive(meta, "block_count", 1024)
    width = _positive(meta, "embedding_length", _MAX_WIDTH // 2)
    vocab = meta.get("tokenizer.ggml.tokens")
    if not isinstance(vocab, list) or not vocab:
        raise ValueError("qwen35: missing tokenizer vocabulary")
    draft = meta.get("qwen35.nextn_predict_layers", 0)
    if type(draft) is not int or draft not in (0, 1) or total - draft < 2:
        raise ValueError("qwen35: unsupported embedded draft geometry")
    layers = total - draft
    if type(cut) is not int or not 0 < cut < layers:
        raise ValueError("qwen35: cut must leave base layers on both stages")
    if g.alignment <= 0 or g.alignment & (g.alignment - 1):
        raise ValueError("qwen35: invalid GGUF alignment")

    recurrence = meta.get("qwen35.attention.recurrent_layers")
    if recurrence is not None:
        if not isinstance(recurrence, list) or len(recurrence) not in (layers, total) or any(
                type(v) not in (bool, int) or v not in (0, 1) for v in recurrence):
            raise ValueError("qwen35: invalid recurrent layer inventory")
    else:
        interval = _positive(meta, "full_attention_interval", 1024)
        recurrence = [(i + 1) % interval != 0 for i in range(layers)]

    size = source.stat().st_size
    tensors = {}
    grouped = [set() for _ in range(layers)]
    parts = ([], [])
    draft_head = False
    for t in g.tensors:
        if t.name in tensors:
            raise ValueError(f"qwen35: duplicate tensor {t.name}")
        tensors[t.name] = _extent(g, t, size)
        if t.name in ("token_embd.weight", "token_embd.scale"):
            parts[0].append(tensors[t.name])
        elif t.name in ("output_norm.weight", "output.weight", "output.scale", "output.input_scale"):
            parts[1].append(tensors[t.name])
        elif t.name.startswith("blk."):
            m = _LAYER.fullmatch(t.name)
            if not m or int(m[1]) >= total:
                raise ValueError(f"qwen35: invalid layer tensor {t.name}")
            layer, suffix = int(m[1]), m[2]
            if suffix.endswith("_exps.weight") or suffix == "ffn_gate_inp.weight":
                raise ValueError(f"qwen35: routed experts are not part of this dense stage path ({t.name})")
            if layer < layers:
                if suffix.startswith("nextn."):
                    raise ValueError(f"qwen35: draft tensor overlaps a base layer ({t.name})")
                grouped[layer].add(suffix)
                parts[layer >= cut].append(tensors[t.name])
            elif suffix == "nextn.eh_proj.weight":
                draft_head = True
    if bool(draft) != draft_head:
        raise ValueError("qwen35: embedded draft metadata does not match its tensors")

    ordered = sorted(tensors.values(), key=lambda t: t.offset)
    if any(a.offset + a.size > b.offset for a, b in zip(ordered, ordered[1:])):
        raise ValueError("qwen35: overlapping source tensor extents")
    for layer, present in enumerate(grouped):
        needed = _COMMON | (_GDN if recurrence[layer] else _ATTENTION)
        if missing := needed - present:
            raise ValueError(f"qwen35: missing layer {layer} tensors: {', '.join(sorted(missing))}")
    for name, shape in (("token_embd.weight", (width, len(vocab))), ("output.weight", (width, len(vocab))),
                        ("output_norm.weight", (width,))):
        if name not in tensors or tensors[name].shape != shape:
            raise ValueError(f"qwen35: unsupported or missing {name}")

    def part(lo: int, hi: int, idx: int) -> Qwen35StageWeights:
        return Qwen35StageWeights(source, lo, hi, tuple(i for i in range(lo, hi) if recurrence[i]),
                                  tuple(i for i in range(lo, hi) if not recurrence[i]), tuple(parts[idx]))

    return Qwen35StageWeightsPlan(layers, width, len(vocab), part(0, cut, 0), part(cut, layers, 1), draft)
