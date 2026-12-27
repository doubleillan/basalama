"""Byte layout for the DeepSeek41 1214 native handoff.

This mirrors the local CUDA split hand-off, not a distributed engine. The caller
still owns sequence IDs, positions, frame authentication and cache commit/reset.
The hidden row keeps the original FP32 bits. The tail carries nonlocal
compressed attention state, then selected disk rows for rear Engram layers.
"""
from __future__ import annotations

from dataclasses import dataclass

MODEL_LAYERS = 40
LAYER_CUT = 20
CACHE_LAYER_CUT = 31
STAGE_CUTS = range(1, MODEL_LAYERS)
ENGRAM_ROW_BYTES = 24 * 144
KV_OWNERS = (2, 8, 14, 20)
INDEX_OWNERS = (*KV_OWNERS, 24, 28, 32, 36)
EMBEDDING_WIDTH = 5120
HC_STREAMS = 4
HC_COEFFICIENTS = 24  # pre(4), post(4), comb(16), then next row
F32_BYTES = 4
MODEL_CONTEXT_MAX = 1048576
MODEL_CONTEXT_MIN = 1024
NATIVE_PREFILL_ROWS_MAX = 16384
# Cache tail: FP16 latent and index-key bits, then signed LE indices.
CACHE_LATENT_BYTES = 512 * 2
CACHE_INDEX_KEY_BYTES = 128 * 2
CACHE_SELECTED_BYTES = 512 * 4
CACHE_CANDIDATE_COUNT_BYTES = 4
CACHE_CANDIDATE_IDS_BYTES = 2048 * 4
CACHE_TAIL_BYTES = (CACHE_LATENT_BYTES + CACHE_INDEX_KEY_BYTES + CACHE_SELECTED_BYTES +
                    CACHE_CANDIDATE_COUNT_BYTES + CACHE_CANDIDATE_IDS_BYTES)


@dataclass(frozen=True, slots=True)
class DeepseekHandoff:
    """Residuals, previous mix, and the auxiliary data needed across this cut."""

    first_pos: int
    rows: int
    context: int
    cut: int = LAYER_CUT

    def __post_init__(self) -> None:
        if (type(self.cut) is not int or self.cut not in STAGE_CUTS or
                type(self.first_pos) is not int or
                type(self.rows) is not int or type(self.context) is not int or self.first_pos < 0 or
                not 1 <= self.rows <= NATIVE_PREFILL_ROWS_MAX or
                not MODEL_CONTEXT_MIN <= self.context <= MODEL_CONTEXT_MAX or self.next_pos > self.context):
            raise ValueError("invalid DeepSeek41 cut or row/position geometry")

    @property
    def next_pos(self) -> int:
        return self.first_pos + self.rows

    @property
    def previous_mix_slot(self) -> int:
        return (self.cut - 1) & 1

    @property
    def residual_shape(self) -> tuple[int, int, int]:
        return self.rows, HC_STREAMS, EMBEDDING_WIDTH

    @property
    def mix_shape(self) -> tuple[int, int]:
        return self.rows, HC_COEFFICIENTS

    @property
    def residual_bytes(self) -> int:
        return self.rows * HC_STREAMS * EMBEDDING_WIDTH * F32_BYTES

    @property
    def previous_mix_bytes(self) -> int:
        return self.rows * HC_COEFFICIENTS * F32_BYTES

    @property
    def cache_source(self) -> int | None:
        if self.cut in KV_OWNERS:
            return None
        return max((i for i in KV_OWNERS if i < self.cut), default=None)

    @property
    def selection_layer(self) -> int | None:
        return max(i for i in INDEX_OWNERS if i < self.cut) if self.cache_source is not None else None

    @property
    def delta_bytes(self) -> int:
        if self.cache_source is None:
            return 0
        if self.cut < LAYER_CUT:
            return CACHE_LATENT_BYTES + CACHE_INDEX_KEY_BYTES + CACHE_SELECTED_BYTES
        return CACHE_TAIL_BYTES

    @property
    def engram_layers(self) -> tuple[int, ...]:
        return tuple(i for i in (1, 14) if i >= self.cut)

    @property
    def cache_bytes(self) -> int:
        # One cache delta per position, then one [rows, IQ4_NL] block per rear Engram layer.
        return self.rows * (self.delta_bytes + len(self.engram_layers) * ENGRAM_ROW_BYTES)

    @property
    def wire_layout(self) -> str:
        layout = "mhc4-f32le+mix24-f32le"
        src = self.cache_source
        if src is not None:
            layout += f"+kv{src}-fp16+idx{src}-fp16+sel{self.selection_layer}-i32"
            layout += "+cand20-i32-v1" if src == LAYER_CUT else "+ratio2-v1"
        for layer in self.engram_layers:
            layout += f"+ple{layer}-iq4nl-v1"
        return layout

    @property
    def payload_bytes(self) -> int:
        return self.residual_bytes + self.previous_mix_bytes + self.cache_bytes

    @staticmethod
    def _byte_view(buffer: bytes | bytearray | memoryview, expected: int, what: str) -> memoryview:
        try:
            view = memoryview(buffer).cast("B")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"DeepSeek41 {what} must be a contiguous byte buffer") from exc
        if view.nbytes != expected:
            raise ValueError(f"DeepSeek41 {what} has {view.nbytes} bytes, expected {expected}")
        return view.toreadonly()

    def encode(self, residuals: bytes | bytearray | memoryview, previous_mix: bytes | bytearray | memoryview,
               *, cache: bytes | bytearray | memoryview = b"") -> bytes:
        a = self._byte_view(residuals, self.residual_bytes, "mHC residuals")
        b = self._byte_view(previous_mix, self.previous_mix_bytes, "previous mHC mix")
        c = self._byte_view(cache, self.cache_bytes, "cache delta")
        return b"".join((a, b, c))

    def decode(self, payload: bytes | bytearray | memoryview) -> tuple[memoryview, memoryview]:
        """Keep the cut-20 API strict; never silently discard a cache delta."""
        if self.cache_bytes:
            raise ValueError("DeepSeek41 cache delta requires decode_parts")
        residuals, mix, _ = self.decode_parts(payload)
        return residuals, mix

    def decode_parts(self, payload: bytes | bytearray | memoryview) -> tuple[memoryview, memoryview, memoryview]:
        raw = self._byte_view(payload, self.payload_bytes, "handoff payload")
        a = self.residual_bytes
        b = a + self.previous_mix_bytes
        return raw[:a], raw[a:b], raw[b:]
