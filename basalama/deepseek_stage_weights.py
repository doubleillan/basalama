"""Prepare actual native DeepSeek 1214 non-expert read/allocation records.

One endpoint needs only its own GGUF header.  This plans the canonical packed
meta.tensors/gguf section or direct startup reads, but deliberately emits no
file, creates no CUDA allocation, and does not implement stage execution.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from tools.model_file import TENSOR_ALIGN

from .deepseek_experts import EngramExtent, ExpertLayer, ExpertRange, _plan_deepseek_experts
from .deepseek_handoff import LAYER_CUT, MODEL_LAYERS, STAGE_CUTS, DeepseekHandoff
from .deepseek_reference import inspect_deepseek_reference
from .deepseek_stages import CacheImport, StageCacheImports, StageTensor, _select_stage

_WIDTH, _VOCAB, _LAYERS = 5120, 129280, MODEL_LAYERS
_RATIOS = (0, 0) + (2,) * 18 + (1,) * 20
_ENGRAM_LAYERS = (1, 14)
# Explicit verified shape contract, not a default for all DeepSeek releases.
_GEOMETRY = {
    "block_count": _LAYERS, "embedding_length": _WIDTH, "expert_count": 384,
    "expert_used_count": 6, "expert_shared_count": 1, "expert_feed_forward_length": 2304,
    "attention.head_count": 64, "attention.head_count_kv": 1, "attention.key_length": 512,
    "attention.value_length": 512, "attention.q_lora_rank": 1280, "attention.sliding_window": 128,
    "attention.output_group_count": 8, "attention.output_lora_rank": 1024,
    "attention.indexer.head_count": 32, "attention.indexer.key_length": 128,
    "attention.indexer.top_k": 512, "hyper_connection.count": 4, "rope.dimension_count": 64,
}
_Q = (8, 13, 14)  # Q8_0, Q5_K, Q6_K as read by this pack's dense paths.
# Shapes are in GGUF order, innermost (input) first.
_LAYOUT = {
    "attn_norm.weight": ((_WIDTH,), (0,)), "attn_kv.weight": ((_WIDTH, 512), _Q),
    "attn_kv_a_norm.weight": ((512,), (0,)), "attn_q_a.weight": ((_WIDTH, 1280), _Q),
    "attn_q_a_norm.weight": ((1280,), (0,)), "attn_q_b.weight": ((1280, 32768), _Q),
    "attn_output_a.weight": ((4096, 8192), _Q), "attn_output_b.weight": ((8192, _WIDTH), _Q),
    "attn_sinks.weight": ((64,), (0,)), "ffn_norm.weight": ((_WIDTH,), (0,)),
    "ffn_gate_inp.weight": ((_WIDTH, 384), (0, 30)),
    "exp_probs_b.bias": ((384,), (0,)),
    "ffn_gate_shexp.weight": ((_WIDTH, 2304), _Q), "ffn_up_shexp.weight": ((_WIDTH, 2304), _Q),
    "ffn_down_shexp.weight": ((2304, _WIDTH), _Q),
    **{f"hc_{side}_fn.weight": ((4 * _WIDTH, 24), (0,)) for side in ("attn", "ffn")},
    **{f"hc_{side}_base.weight": ((24,), (0,)) for side in ("attn", "ffn")},
    **{f"hc_{side}_scale.weight": ((3,), (0,)) for side in ("attn", "ffn")},
    "engram_gate.weight": ((_WIDTH, 4), (0,)), "engram_kv.weight": ((6144, 5 * _WIDTH), _Q),
    "attn_compressor_kv.weight": ((_WIDTH, 512), (30,)),
    "attn_compressor_gate.weight": ((_WIDTH, 512), (30,)),
    "attn_compressor_norm.weight": ((512,), (0,)), "indexer.attn_k.weight": ((512, 128), (30,)),
    "indexer.k_norm.weight": ((128,), (0,)), "indexer.attn_q_b.weight": ((1280, 4096), (30,)),
    "indexer.proj.weight": ((_WIDTH, 32), (30,)),
    "output_norm.weight": ((_WIDTH,), (0,)), "output.weight": ((_WIDTH, _VOCAB), _Q),
    "token_embd.weight": ((_WIDTH, _VOCAB), _Q),
}
# Native math consuming these tensors directly must not see a different row stride.
_BLOCKS = {0: (1, 4), 8: (32, 34), 13: (256, 176), 14: (256, 210), 30: (1, 2)}


@dataclass(frozen=True, slots=True)
class TensorLoad:
    source: StageTensor
    section_offset: int  # relative to a possible canonical gguf section, not the source offset
    device_bytes: int
    device_type: int
    conversion: Literal["copy", "bf16-to-f32"]

    def packed_record(self) -> dict:
        """Canonical Pack::TensorRef metadata, not a direct source-file descriptor."""
        return {"section": "gguf", "offset": self.section_offset, "type_id": self.source.type_id,
                "shape": list(self.source.shape), "bytes": self.source.bytes}


@dataclass(frozen=True, slots=True)
class DiskEngram:
    source: EngramExtent
    layers: tuple[int, ...]
    token_map: tuple[int, ...]
    multipliers: tuple[int, ...]
    head_sizes: tuple[int, ...]
    head_offsets: tuple[int, ...]
    n_gram: int
    n_head: int
    pad: int


@dataclass(frozen=True, slots=True)
class NativeStageWeightPlan:
    begin: int
    end: int
    loads: tuple[TensorLoad, ...]
    expert_layers: tuple[ExpertLayer, ...]
    token_embedding: StageTensor | None  # read by row directly from source; never a GPU load
    engram: DiskEngram | None            # read by row, front only, never packed or copied by this plan
    compressed_kv_owners: tuple[int, ...]
    index_query_layers: tuple[int, ...]
    unassigned: tuple[str, ...]
    gguf_section_bytes: int
    shards: tuple[tuple[Path, int], ...]
    source_signatures: tuple[tuple[int, int, int, int, int], ...] = ()
    cache_imports: StageCacheImports = StageCacheImports()

    @property
    def external_engram(self) -> Path | None:
        if self.engram and self.engram.source.path not in {p for p, _ in self.shards}:
            return self.engram.source.path
        return None

    @property
    def device_tensor_bytes(self) -> int:
        """Mandatory tensor bytes only, excluding GPU runtime, cache and experts."""
        return sum(item.device_bytes for item in self.loads)

    def native_descriptor(self) -> dict:
        """The C++ stage device reader's local recipe; no paths, payloads, or disk-row tables."""
        where = {path: i for i, (path, _) in enumerate(self.shards)}
        return {
            "format": "deepseek1214-device-extents-v1", "role": "front" if self.begin == 0 else "rear",
            "begin": self.begin, "end": self.end, "shard_sizes": [size for _, size in self.shards],
            "tensors": {
                item.source.name: {
                    "shard": where[item.source.path], "type_id": item.source.type_id, "shape": list(item.source.shape),
                    "offset": item.source.offset, "bytes": item.source.bytes,
                }
                for item in self.loads
            },
        }


def _shape(tensor: StageTensor, suffix: str) -> None:
    from math import prod

    shape, types = _LAYOUT[suffix]
    if tensor.shape != shape or tensor.type_id not in types:
        raise ValueError(f"DeepSeek 1214: unsupported native layout for {tensor.name}")
    n, size = _BLOCKS[tensor.type_id]
    if shape[0] % n or tensor.bytes != prod(shape) // n * size:
        raise ValueError(f"DeepSeek 1214: incompatible native byte count for {tensor.name}")


def _disk_engram(extent: EngramExtent | None, layers, metadata) -> DiskEngram:
    if extent is None or tuple(layers) != _ENGRAM_LAYERS or extent.rows <= 0 or extent.rows >= 1 << 31:
        raise ValueError("DeepSeek 1214: missing front disk Engram or invalid row IDs")
    if extent.type_id != 20 or extent.row_bytes != 144 or extent.size != extent.rows * extent.row_bytes:
        raise ValueError("DeepSeek 1214: expected native IQ4_NL Engram rows")
    n_gram, n_head, pad = (metadata.get(key) for key in ("ple.ngram_size", "ple.heads_per_ngram", "engram.pad_token_id"))
    if (type(n_gram) is not int or type(n_head) is not int or (n_gram, n_head) != (4, 8) or
            type(pad) is not int or not 0 <= pad < _VOCAB):
        raise ValueError("DeepSeek 1214: invalid Engram hash geometry")

    def values(key, count, lo, hi):
        arr = metadata.get(key)
        if not isinstance(arr, (tuple, list)) or len(arr) != count or any(
                type(x) is not int or not lo <= x < hi for x in arr):
            raise ValueError(f"DeepSeek 1214: invalid Engram {key}")
        return tuple(arr)

    cols = len(layers) * (n_gram - 1) * n_head
    token_map = values("engram.token_map", _VOCAB, -(1 << 31), 1 << 31)
    mult = values("ple.layer_multipliers", len(layers) * n_gram, 0, 1 << 64)
    sizes = values("ple.head_vocab_sizes", cols, 1, extent.rows + 1)
    offsets = values("ple.head_offsets", cols, 0, extent.rows)
    if any(off + size > extent.rows for off, size in zip(offsets, sizes)):
        raise ValueError("DeepSeek 1214: Engram head range exceeds source table")
    return DiskEngram(extent, tuple(layers), token_map, mult, sizes, offsets, n_gram, n_head, pad)


def _front_source(key, report, engram=None, modules_dir=None):
    """An explicit choice must match. Automatic selection requires a unique table."""
    import struct
    from .modules import deepseek_attachments

    table = "per_layer_token_embd.weight"
    if table in report["tensors"]:
        if engram is not None:
            raise ValueError("DeepSeek 1214: the front already has an embedded Engram table")
        return report
    paths = ((Path(engram).resolve(strict=True),) if engram is not None
             else deepseek_attachments(key, "engram", modules_dir))
    candidates = []
    for path in paths:
        try:
            other = inspect_deepseek_reference(path, runtime_header=True)
        except (OSError, ValueError, struct.error, EOFError):
            continue
        if (len(other["sources"]) == 1 and set(other["tensors"]) == {table}
                and other["tensors"][table]["type_id"] == 20
                and all(other[k] == report[k] for k in ("native_geometry", "vocab_size", "engram_hash",
                                                       "engram_layers",))):
            candidates.append(other)
            if len(candidates) > 1:
                break
    if len(candidates) != 1:
        raise ValueError("DeepSeek 1214: source has no Engram table; a single matching external Engram table is required")
    external, = candidates
    return {**report, "tensors": {**report["tensors"], **external["tensors"]},
            "source_signatures": (*report["source_signatures"], *external["source_signatures"])}


def _expected_cache_imports(cut: int) -> StageCacheImports:
    wire = DeepseekHandoff(0, 1, 1024, cut)
    src = wire.cache_source
    if src is None:
        return StageCacheImports()
    if src < LAYER_CUT:
        # The next producer starts a new cache and does its own full search.
        group = (CacheImport(src, tuple(range(cut, src + 6))),)
        return StageCacheImports(latent=group, selection=group)
    indexers = tuple(layer for layer in (24, 28, 32, 36) if layer >= cut)
    first = indexers[0] if indexers else MODEL_LAYERS
    return StageCacheImports(
        latent=(CacheImport(20, tuple(range(cut, MODEL_LAYERS))),),
        keys=(CacheImport(20, indexers),) if indexers else (),
        selection=(CacheImport(wire.selection_layer, tuple(range(cut, first))),) if first > cut else (),
        candidates=(CacheImport(20, indexers),) if indexers else (),
    )


def plan_deepseek1214_stage_weights(source: str | Path, role: Literal["front", "rear"], *,
                                    cut: int = LAYER_CUT, engram: str | Path | None = None,
                                    modules_dir: Path | None = None) -> NativeStageWeightPlan:
    """Plan stage-local extents; do not load weights, build caches, or verify GPU support."""
    if role not in ("front", "rear"):
        raise ValueError("DeepSeek 1214: stage role must be front or rear")
    if type(cut) is not int or cut not in STAGE_CUTS:
        raise ValueError("DeepSeek 1214: invalid stage cut")
    key = Path(source).resolve(strict=True)
    front = role == "front"
    lo, hi = (0, cut) if front else (cut, _LAYERS)
    part = ExpertRange(key, lo, hi)
    report = inspect_deepseek_reference(key, runtime_header=True)
    if report["declared_stage_bounds"] is None:
        raise ValueError("DeepSeek 1214: explicit source stage bounds are required")
    first, end = report["declared_stage_bounds"]
    if lo < first or hi > end:
        raise ValueError("assigned DeepSeek41 layer exceeds the source's declared stage bounds")
    geometry = report["native_geometry"]
    if (any(type(geometry.get(k)) is not int or geometry[k] != v for k, v in _GEOMETRY.items()) or
            tuple(geometry.get("attention.compress_ratios") or ())[:_LAYERS] != _RATIOS or
            tuple(report["engram_layers"]) != _ENGRAM_LAYERS or report.get("vocab_size") != _VOCAB):
        raise ValueError(f"DeepSeek 1214: source does not match the cut{cut} native header geometry")
    if front:
        report = _front_source(key, report, engram, modules_dir)
    elif engram is not None:
        raise ValueError("DeepSeek 1214: only the front stage accepts an external Engram")
    experts = _plan_deepseek_experts((part,), {key: report}, front_reads_engram=True)
    import_data = not front and DeepseekHandoff(0, 1, 1024, cut).cache_source is not None
    stage = _select_stage(part, report, experts, geometry, _ENGRAM_LAYERS, front=front, last=not front,
                          output_vocab=_VOCAB, permit_cache_imports=import_data)
    if import_data and stage.cache_imports != _expected_cache_imports(cut):
        raise ValueError(f"DeepSeek 1214: cut{cut} cache dependencies changed")
    if stage.embedding is not None:
        _shape(stage.embedding, stage.embedding.name)
    engram = _disk_engram(stage.engram, stage.engram_layers, report["engram_hash"]) if front else None

    # Use the converter's actual canonical alignment: the legacy dense.index
    # duplicate is irrelevant to Pack::TensorRef and intentionally not planned.
    cursor, loads, unassigned = 0, [], list(stage.unassigned)
    for tensor in stage.tensors:
        if tensor.name.startswith("blk."):
            _, layer, suffix = tensor.name.split(".", 2)
            if layer != str(int(layer)):
                raise ValueError(f"DeepSeek 1214: noncanonical layer in {tensor.name}")
        else:
            suffix = tensor.name
        if suffix not in _LAYOUT:   # e.g. the vision-specific router bias in the text-only tranche
            unassigned.append(tensor.name)
            continue
        _shape(tensor, suffix)
        # Same exact promotion as DsModel::load; don't write a widened duplicate to disk.
        widen = suffix == "ffn_gate_inp.weight" and tensor.type_id == 30
        cursor += (-cursor) % TENSOR_ALIGN
        loads.append(TensorLoad(tensor, cursor, tensor.bytes * (2 if widen else 1), 0 if widen else tensor.type_id,
                                "bf16-to-f32" if widen else "copy"))
        cursor += tensor.bytes
    return NativeStageWeightPlan(lo, hi, tuple(loads), stage.expert_layers, stage.embedding, engram,
                                 stage.compressed_kv_owners, stage.index_owners, tuple(sorted(unassigned)), cursor,
                                 tuple((Path(p), s) for p, s in zip(report["sources"], report["source_sizes"], strict=True)),
                                 report.get("source_signatures", ()), stage.cache_imports)
