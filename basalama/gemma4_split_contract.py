"""CPU-side layout contract for a future native, dense Gemma4 split.

Not a runtime capability: no launcher imports this module. The boundary is
the raw post-FFN residual (`x.x`, written by `ffn_end_kernel`), not `x.xn`
or `x.act`. The rear must preserve that residual and apply its first layer's
attention norm/input packing, which the unsplit engine fuses on the front.
"""

from dataclasses import dataclass

from .native_stage import MAX_ROW, valid_hidden


@dataclass(frozen=True, slots=True)
class DenseGemma4Split:
    layers: int
    n_embd: int
    cut: int

    def __post_init__(self):
        if type(self.layers) is not int or not 2 <= self.layers:
            raise ValueError("expected at least two model layers")
        if type(self.cut) is not int or not 0 < self.cut < self.layers:
            raise ValueError("split must leave layers on both PCs")
        if type(self.n_embd) is not int or not 0 < self.n_embd <= MAX_ROW // 4:
            raise ValueError("Gemma4 residual row is outside the native handoff limit")

    @property
    def front(self):
        return range(0, self.cut)

    @property
    def rear(self):
        return range(self.cut, self.layers)

    @property
    def row_bytes(self):
        return self.n_embd * 4  # one little-endian IEEE 754 binary32 per channel

    def encode_residual(self, raw: bytes) -> str:
        if type(raw) is not bytes or len(raw) != self.row_bytes:
            raise ValueError("expected exactly one dense Gemma4 FP32 residual row")
        return raw.hex()

    def decode_residual(self, encoded: str) -> bytes:
        return bytes.fromhex(valid_hidden(encoded, self.row_bytes))
