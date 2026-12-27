"""Assemble DeepSeek 1214 GGUF experts into the native ``[gate|up|down]`` ABI.

This adapter actually reads source ranges on demand. It does not make a model
pack or implement the DeepSeek stage protocol; the C++ engine does not call it
yet. A stage can cover part of a GGUF, and overlap between two *files* is safe
only if each global layer is assigned once by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import BinaryIO, Iterable

from .deepseek_reference import inspect_deepseek_reference

_ROLES = ("gate", "up", "down")
_ENGRAM = "per_layer_token_embd.weight"
# All four types in the 1214 IQ1_M reference slice, with 256-value blocks,
# match GU_FMTS / D_FMTS in the native CUDA path. Intentionally exclude types
# that have padding or sidecar scales not represented by this blob ABI.
_BLOCK_BYTES = {16: 66, 19: 50, 22: 82, 29: 56}


@dataclass(frozen=True, slots=True)
class ExpertRange:
    source: str | Path
    begin: int
    end: int  # exclusive, global model layer IDs


@dataclass(frozen=True, slots=True)
class RoleExtent:
    path: Path
    offset: int
    bytes_per_expert: int
    type_id: int


@dataclass(frozen=True, slots=True)
class ExpertLayer:
    index: int
    gate: RoleExtent
    up: RoleExtent
    down: RoleExtent
    packed_offset: int  # virtual, relative to the plan's first included layer

    @property
    def roles(self) -> tuple[RoleExtent, RoleExtent, RoleExtent]:
        return self.gate, self.up, self.down

    @property
    def blob_bytes(self) -> int:
        return self.gate.bytes_per_expert + self.up.bytes_per_expert + self.down.bytes_per_expert


@dataclass(frozen=True, slots=True)
class EngramExtent:
    path: Path
    offset: int
    size: int
    row_bytes: int
    rows: int
    type_id: int


@dataclass(frozen=True, slots=True)
class ExpertPlan:
    n_layers: int
    n_expert: int
    n_embd: int
    n_ff: int
    layers: tuple[ExpertLayer, ...]
    packed_bytes: int
    engram: EngramExtent | None  # only required if this plan owns an Engram layer

    def layer(self, index: int) -> ExpertLayer:
        if type(index) is not int or not self.layers[0].index <= index <= self.layers[-1].index:
            raise IndexError(f"expert layer is outside the assigned range: {index}")
        return self.layers[index - self.layers[0].index]


def _engine_geometry(report: dict) -> tuple[int, int, int, int, tuple[int, ...]]:
    g = report["routed_geometry"]
    layers = report["declared_layers"]
    embd, ff, expert = (g[k] for k in ("embedding_length", "expert_feed_forward_length", "expert_count"))
    if any(type(n) is not int or n <= 0 for n in (layers, embd, ff, expert)) or embd % 256 or ff % 256:
        raise ValueError("invalid DeepSeek41 IQ expert geometry")
    placed = report["engram_layers"]
    if not isinstance(placed, (tuple, list)) or any(type(i) is not int or not 0 <= i < layers for i in placed):
        raise ValueError("invalid DeepSeek41 Engram layer list")
    if len(placed) != len(set(placed)):
        raise ValueError("duplicate DeepSeek41 Engram layer")
    return layers, expert, embd, ff, tuple(placed)


def plan_deepseek_experts(ranges: Iterable[ExpertRange]) -> ExpertPlan:
    """Validate ordered, contiguous ownership and exact native role byte spans.

    GGUF headers from each shard family are inspected once. Geometry and Engram
    placement must match, but identical geometry is not a checkpoint attestation.
    No tensor payload is read until :class:`DeepseekExpertReader` is used.
    """
    return _plan_deepseek_experts(ranges, {})


def _plan_deepseek_experts(ranges: Iterable[ExpertRange], reports: dict[Path, dict], *,
                           front_reads_engram: bool = False) -> ExpertPlan:
    expected = None
    next_layer = None
    plans: list[ExpertLayer] = []
    packed_at = 0
    engram = None
    for assignment in ranges:
        lo, hi = assignment.begin, assignment.end
        if type(lo) is not int or type(hi) is not int or lo < 0 or hi <= lo or (next_layer is not None and lo != next_layer):
            raise ValueError("DeepSeek41 expert assignments must be ordered, disjoint and contiguous")
        key = Path(assignment.source).resolve(strict=True)
        if key not in reports:
            reports[key] = inspect_deepseek_reference(key)
        report = reports[key]
        shape = _engine_geometry(report)
        if expected is None:
            expected = shape
        elif expected != shape:
            raise ValueError("DeepSeek41 expert sources disagree on model geometry or Engram placement")
        n_layers, n_expert, n_embd, n_ff, engram_layers = shape
        if hi > n_layers:
            raise ValueError("assigned DeepSeek41 layer exceeds model geometry")
        bounds = report["declared_stage_bounds"]
        if bounds is not None and (lo < bounds[0] or hi > bounds[1]):
            raise ValueError("assigned DeepSeek41 layer exceeds the source's declared stage bounds")
        # For a network split only the front reads the disk table, even at cut 1.
        need_table = (lo == 0 and bool(engram_layers)) if front_reads_engram else any(
            lo <= layer < hi for layer in engram_layers)
        if need_table:
            table = report["tensors"].get(_ENGRAM)
            if table is None:
                raise ValueError("DeepSeek41 stage owns an Engram layer but its source has no Engram table")
            rows = table["shape"][1]
            here = EngramExtent(Path(table["path"]), table["offset"], table["bytes"], table["bytes"] // rows,
                                rows, table["type_id"])
            if engram is not None and engram != here:
                raise ValueError("DeepSeek41 Engram layers need a single unambiguous table source")
            engram = here
        for layer in range(lo, hi):
            raw = report["expert_layers"].get(layer, {})
            if any(role not in raw for role in _ROLES):
                raise ValueError(f"DeepSeek41 layer {layer} lacks a complete gate/up/down expert triplet")
            spans = []
            for role in _ROLES:
                t = raw[role]
                width, height = (n_ff, n_embd) if role == "down" else (n_embd, n_ff)
                qtype = t["type_id"]
                if t["shape"] != [width, height, n_expert] or qtype not in _BLOCK_BYTES:
                    raise ValueError(f"DeepSeek41 layer {layer} {role} has unsupported expert shape/type")
                stride = (width // 256) * height * _BLOCK_BYTES[qtype]
                if t["bytes_per_expert"] != stride or t["bytes"] != stride * n_expert:
                    raise ValueError(f"DeepSeek41 layer {layer} {role} does not match native expert byte layout")
                spans.append(RoleExtent(Path(t["path"]), t["offset"], stride, qtype))
            gate, up, down = spans
            if gate.type_id != up.type_id:
                raise ValueError(f"DeepSeek41 layer {layer} gate/up types differ; its native kernels need one type")
            packed = ExpertLayer(layer, gate, up, down, packed_at)
            plans.append(packed)
            packed_at += packed.blob_bytes * n_expert
        next_layer = hi
    if expected is None:
        raise ValueError("no DeepSeek41 expert ranges")
    return ExpertPlan(*expected[:4], tuple(plans), packed_at, engram)


class DeepseekExpertReader:
    """Read only an expert's three blocks, in native ABI order, into caller storage."""

    def __init__(self, plan: ExpertPlan):
        self.plan = plan
        self._files: dict[Path, BinaryIO] = {}
        self._lock = Lock()
        self._closed = False

    def __enter__(self) -> DeepseekExpertReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            for file in self._files.values():
                file.close()
            self._files.clear()
            self._closed = True

    def read_into(self, layer: int, expert: int, out: bytearray | memoryview) -> None:
        row = self.plan.layer(layer)
        if type(expert) is not int or not 0 <= expert < self.plan.n_expert:
            raise IndexError(f"invalid DeepSeek41 expert ID: {expert}")
        target = memoryview(out).cast("B")
        if target.readonly or target.nbytes != row.blob_bytes:
            raise ValueError("DeepSeek41 expert output buffer has the wrong size or is read-only")
        with self._lock:
            if self._closed:
                raise ValueError("DeepSeek41 expert reader is closed")
            at = 0
            for role in row.roles:
                file = self._files.get(role.path)
                if file is None:
                    file = role.path.open("rb", buffering=0)
                    self._files[role.path] = file
                file.seek(role.offset + expert * role.bytes_per_expert)
                end = at + role.bytes_per_expert
                while at < end:
                    n = file.readinto(target[at:end])
                    if not n:
                        raise EOFError(f"truncated DeepSeek41 expert: layer {layer}, expert {expert}, {role.path.name}")
                    at += n
