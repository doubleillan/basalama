"""Plan read-only DeepSeek41 stage ownership from overlapping source files.

This is a validated extent manifest, not a runtime or a weight conversion. Stage
boundaries are half-open global layer IDs, given by the caller rather than guessed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

from .deepseek_experts import EngramExtent, ExpertLayer, ExpertRange, _plan_deepseek_experts
from .deepseek_reference import inspect_deepseek_reference
from .deepseek_handoff import INDEX_OWNERS as _INDEX_OWNERS, KV_OWNERS as _KV_OWNERS

_LAYER = re.compile(r"^blk\.(\d+)\.(.+)$")
_ROUTED = frozenset(f"ffn_{role}_exps.weight" for role in ("gate", "up", "down"))
_ENGRAM = "per_layer_token_embd.weight"
_HEAD = ("output_norm.weight", "output.weight")
_TOKEN = "token_embd.weight"
_LAYER_REQUIRED = frozenset({
    "attn_norm.weight", "attn_kv.weight", "attn_kv_a_norm.weight", "attn_q_a.weight", "attn_q_a_norm.weight",
    "attn_q_b.weight", "attn_output_a.weight", "attn_output_b.weight", "attn_sinks.weight",
    "ffn_norm.weight", "ffn_gate_inp.weight", "hc_attn_fn.weight", "hc_attn_scale.weight", "hc_attn_base.weight",
    "hc_ffn_fn.weight", "hc_ffn_scale.weight", "hc_ffn_base.weight",
})
_SHARED = frozenset(f"ffn_{role}_shexp.weight" for role in ("gate", "up", "down"))
_PLE_WEIGHTS = frozenset({"engram_kv.weight", "engram_gate.weight"})
# Native DeepSeek attention reads compressed rows from these producer layers, not independently per layer.
# Mirrors context_policy.hpp::kSplitCuts / ops_kernels.cpp::index_source.
_COMPRESSOR = frozenset({"attn_compressor_kv.weight", "attn_compressor_norm.weight"})
_INDEX_KEYS = frozenset({"indexer.attn_k.weight", "indexer.k_norm.weight"})
_INDEX_QUERY = frozenset({"indexer.attn_q_b.weight", "indexer.proj.weight"})


@dataclass(frozen=True, slots=True)
class CacheImport:
    source_layer: int
    consumers: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class StageCacheImports:
    """Computed state, not extra model weights on the rear."""

    latent: tuple[CacheImport, ...] = ()
    keys: tuple[CacheImport, ...] = ()
    selection: tuple[CacheImport, ...] = ()
    candidates: tuple[CacheImport, ...] = ()


def _cache_imports(ratios, begin: int, end: int) -> StageCacheImports:
    latent, keys, selection, candidates = {}, {}, {}, {}

    def record(mapping, source, consumer):
        if source < begin:
            mapping.setdefault(source, []).append(consumer)

    for layer in range(begin, end):
        ratio = ratios[layer]
        if not ratio:
            continue
        kv = max((owner for owner in _KV_OWNERS if owner <= layer), default=-1)
        index = max((owner for owner in _INDEX_OWNERS if owner <= layer), default=-1)
        if kv < 0 or index < 0 or ratios[kv] != ratio or ratios[index] != ratio:
            raise ValueError(f"DeepSeek41 layer {layer}: inconsistent compressed KV/index cache geometry")
        record(latent, kv, layer)
        record(selection, index, layer)
        if index == layer:
            record(keys, kv, layer)
            if layer > 20:
                # Level2 reranks the current-token blocks selected at layer 20.
                record(candidates, 20, layer)
    return StageCacheImports(*(tuple(CacheImport(k, tuple(v)) for k, v in sorted(m.items()))
                               for m in (latent, keys, selection, candidates)))


@dataclass(frozen=True, slots=True)
class StageTensor:
    name: str
    path: Path
    offset: int
    bytes: int
    type_id: int
    shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DeepseekStage:
    begin: int
    end: int
    tensors: tuple[StageTensor, ...]       # stage-owned non-expert device weights
    expert_layers: tuple[ExpertLayer, ...]
    embedding: StageTensor | None        # read from the front source, not a GPU weight
    engram: EngramExtent | None           # file-only: do not pack or pre-load the whole table
    engram_layers: tuple[int, ...]
    compressed_kv_owners: tuple[int, ...]
    index_owners: tuple[int, ...]
    unassigned: tuple[str, ...]          # e.g. MTP/vision tensors, not silently added to the core run
    cache_imports: StageCacheImports = StageCacheImports()

    @property
    def nonexpert_bytes(self) -> int:
        return sum(t.bytes for t in self.tensors)


@dataclass(frozen=True, slots=True)
class DeepseekStageManifest:
    n_layers: int
    n_expert: int
    stages: tuple[DeepseekStage, ...]

    @property
    def runtime_ready(self) -> bool:
        return False


def _extent(name: str, raw: dict) -> StageTensor:
    return StageTensor(name, Path(raw["path"]), raw["offset"], raw["bytes"], raw["type_id"], tuple(raw["shape"]))


def plan_deepseek_stage_manifest(assignments: Iterable[ExpertRange]) -> DeepseekStageManifest:
    """Inspect headers only and assign every base-model layer once.

    The embedding and Engram may only be owned by the front, and the output
    head only by the rear. Even when another input file contains copies of
    those tensors, this neither copies bytes nor falls back across nodes.
    """
    parts = tuple(assignments)
    if len(parts) < 2 or parts[0].begin != 0:
        raise ValueError("DeepSeek41 stages must begin at 0 and have at least two assignments")
    reports: dict[Path, dict] = {}
    network = len(parts) == 2 and parts[-1].end == 40
    expert_plan = _plan_deepseek_experts(parts, reports, front_reads_engram=network)
    if parts[-1].end != expert_plan.n_layers:
        raise ValueError("DeepSeek41 stages must cover the complete model")
    front_report = reports[Path(parts[0].source).resolve(strict=True)]
    geometry = front_report["native_geometry"]
    engram_layers = tuple(front_report["engram_layers"])
    if not network and any(layer >= parts[0].end for layer in engram_layers):
        raise ValueError("DeepSeek41 Engram must remain disk-backed on the front stage")
    result = []
    for i, part in enumerate(parts):
        report = reports[Path(part.source).resolve(strict=True)]
        if report["native_geometry"] != geometry:
            raise ValueError("DeepSeek41 stage sources disagree on native attention/router geometry")
        result.append(_select_stage(part, report, expert_plan, geometry, engram_layers,
                                    front=i == 0, last=i == len(parts) - 1,
                                    output_vocab=result[0].embedding.shape[1] if result else None,
                                    permit_cache_imports=network and i == 1))
    return DeepseekStageManifest(expert_plan.n_layers, expert_plan.n_expert, tuple(result))


def _select_stage(part, report, expert_plan, geometry, engram_layers, *, front, last, output_vocab,
                  permit_cache_imports=False):
    """Project source extents for one stage; no other machine's file is needed here."""
    ratios = geometry.get("attention.compress_ratios")
    if (not isinstance(ratios, (list, tuple)) or len(ratios) < expert_plan.n_layers or
            any(type(ratio) is not int or ratio not in (0, 1, 2) for ratio in ratios[:expert_plan.n_layers])):
        raise ValueError("DeepSeek41 stages require the declared native compression ratios")
    imports = _cache_imports(ratios, part.begin, part.end)
    if imports != StageCacheImports() and not permit_cache_imports:
        raise ValueError(f"DeepSeek41: cut at {part.begin} leaves compressed KV/index cache nonlocal")

    if report["pack_tensor_constraint_errors"]:
        raise ValueError("incompatible DeepSeek41 nonexpert type: " + report["pack_tensor_constraint_errors"][0])
    raw_tensors = report["tensors"]
    if front and _TOKEN not in raw_tensors:
        raise ValueError("DeepSeek41 front stage is missing its token embedding")
    if last and any(name not in raw_tensors for name in _HEAD):
        raise ValueError("DeepSeek41 rear stage is missing its output head or output norm")
    embedding = _extent(_TOKEN, raw_tensors[_TOKEN]) if front else None
    if embedding is not None and (len(embedding.shape) != 2 or embedding.shape[0] != expert_plan.n_embd):
        raise ValueError("DeepSeek41 token embedding disagrees with the model width")
    device = []
    if last:
        norm, head = (_extent(name, raw_tensors[name]) for name in _HEAD)
        vocab = output_vocab
        if norm.shape != (expert_plan.n_embd,) or norm.type_id != 0 or head.shape != (expert_plan.n_embd, vocab):
            raise ValueError("DeepSeek41 output head/norm disagrees with the front embedding geometry")
        device.extend((norm, head))

    by_layer: dict[int, set[str]] = {layer: set() for layer in range(part.begin, part.end)}
    unassigned = []
    for key, raw in sorted(raw_tensors.items()):
        match = _LAYER.fullmatch(key)
        if match:
            layer, suffix = int(match[1]), match[2]
            if layer in by_layer and suffix not in _ROUTED:
                by_layer[layer].add(suffix)
                device.append(_extent(key, raw))
            elif layer >= expert_plan.n_layers:
                unassigned.append(key)
        elif key not in (_TOKEN, _ENGRAM, *_HEAD):
            unassigned.append(key)
    for layer, present in by_layer.items():
        required = _LAYER_REQUIRED
        if geometry.get("expert_shared_count", 0):
            required = required | _SHARED
        if layer in engram_layers:
            required = required | _PLE_WEIGHTS
        ratio = ratios[layer]
        if ratio:
            kv = max((owner for owner in _KV_OWNERS if owner <= layer), default=-1)
            index = max((owner for owner in _INDEX_OWNERS if owner <= layer), default=-1)
            if kv == layer:
                # `compress_args` makes comp_ik at the compressed-KV producer.
                required = required | _COMPRESSOR | _INDEX_KEYS
                if ratio == 2:
                    required = required | {"attn_compressor_gate.weight"}
            if index == layer:
                # The later Level2 query layers read comp_ik[kv], rather than rebuilding keys.
                required = required | _INDEX_QUERY
        missing = required - present
        if missing:
            raise ValueError(f"DeepSeek41 layer {layer}: missing nonexpert tensors: {', '.join(sorted(missing))}")
    return DeepseekStage(part.begin, part.end, tuple(device),
                                tuple(expert_plan.layer(l) for l in range(part.begin, part.end)), embedding,
                                expert_plan.engram if front else None, engram_layers if front else (),
                                tuple(l for l in _KV_OWNERS if part.begin <= l < part.end and ratios[l]),
                                tuple(l for l in _INDEX_OWNERS if part.begin <= l < part.end and ratios[l]), tuple(unassigned),
                                imports)
