import struct

import pytest

from basalama.gemma4_split_contract import DenseGemma4Split
from basalama.native_stage import MAX_ROW, StageError


def test_gemma4_12b_geometry_and_contiguous_stage_ownership():
    # The installed Q4 and NVFP4 12B models both report this dense geometry.
    split = DenseGemma4Split(layers=48, n_embd=3840, cut=24)
    assert split.front == range(24)
    assert split.rear == range(24, 48)
    assert split.row_bytes == 15_360


def test_native_hex_keeps_the_raw_f32_residual_bytes():
    split = DenseGemma4Split(layers=48, n_embd=3840, cut=24)
    # Raw bit patterns, including signed zero and a NaN payload: do not normalize,
    # quantize or convert through Python floats at the handoff boundary.
    raw = struct.pack("<IIII", 0x3F800000, 0x80000000, 0x7FC12345, 0xC0200000) * 960
    payload = split.encode_residual(raw)
    assert payload.startswith("0000803f000000804523c17f000020c0")
    assert len(payload) == 30_720
    assert split.decode_residual(payload) == raw
    assert split.decode_residual(payload.upper()) == raw


@pytest.mark.parametrize("layers,n_embd,cut", [
    (1, 3840, 0), (48, 3840, 0), (48, 3840, 48), (48, 0, 24),
    (48, MAX_ROW // 4 + 1, 24), (48, 3840, True), (48, True, 24), (48, 3840, 24.0),
])
def test_invalid_split_is_rejected(layers, n_embd, cut):
    with pytest.raises(ValueError):
        DenseGemma4Split(layers, n_embd, cut)


def test_wrong_row_width_or_nonhex_is_rejected():
    split = DenseGemma4Split(48, 3840, 24)
    with pytest.raises(ValueError):
        split.encode_residual(bytes(split.row_bytes - 1))
    with pytest.raises(StageError):
        split.decode_residual("0" * (split.row_bytes * 2 - 1))
    with pytest.raises(StageError):
        split.decode_residual("g" * (split.row_bytes * 2))
