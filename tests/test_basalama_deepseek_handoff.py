import struct
import unittest

from basalama.deepseek_handoff import DeepseekHandoff


class DeepseekHandoffTest(unittest.TestCase):
    def test_exact_native_shape_and_bit_preserving_roundtrip(self):
        handoff = DeepseekHandoff(65534, 2, 65536)
        self.assertEqual(handoff.residual_shape, (2, 4, 5120))
        self.assertEqual(handoff.mix_shape, (2, 24))
        self.assertEqual(handoff.previous_mix_slot, 1)
        self.assertEqual(handoff.next_pos, 65536)
        self.assertEqual(handoff.residual_bytes, 163840)
        self.assertEqual(handoff.previous_mix_bytes, 192)
        # Quiet NaN with a payload, signed zero, and a subnormal must survive bit-for-bit.
        residuals = struct.pack("<IIII", 0x7fc01234, 0x80000000, 1, 0x7f800000) * (163840 // 16)
        mixes = bytes(range(192))
        encoded = handoff.encode(residuals, mixes)
        self.assertEqual(encoded, residuals + mixes)
        self.assertEqual(len(encoded), 2 * 82016)
        a, b = handoff.decode(encoded)
        self.assertEqual(a.tobytes(), residuals)
        self.assertEqual(b.tobytes(), mixes)
        self.assertTrue(a.readonly and b.readonly)

    def test_rejects_qwen_shape_and_incomplete_previous_mix(self):
        handoff = DeepseekHandoff(0, 1, 1024)
        with self.assertRaisesRegex(ValueError, "residuals has 20480 bytes"):
            handoff.encode(bytes(5120 * 4), bytes(96))
        with self.assertRaisesRegex(ValueError, "mix has 16 bytes"):
            handoff.encode(bytes(81920), bytes(16))
        for invalid in (bytes(82015), bytes(82017), memoryview(bytes(164032))[::2]):
            with self.assertRaises(ValueError):
                handoff.decode(invalid)

    def test_rejects_other_cut_and_bad_sequence_bounds(self):
        for pos, rows, ctx, cut in ((0, 1, 1024, 0), (0, 1, 1024, 40), (0, 1, 1024, 21.0), (1024, 1, 1024, 20), (0, 0, 1024, 20),
                                    (0, True, 1024, 20), (-1, 1, 1024, 20), (0, 16385, 32768, 20),
                                    (0, 1, 1048577, 20)):
            with self.subTest(pos=pos, rows=rows, ctx=ctx, cut=cut), self.assertRaises(ValueError):
                DeepseekHandoff(pos, rows, ctx, cut)

    def test_every_nonempty_split_has_an_exact_wire_contract(self):
        for cut in range(1, 40):
            wire = DeepseekHandoff(0, 1, 1024, cut)
            delta = 11524 if cut > 20 else 0 if cut in (1, 2, 8, 14, 20) else 3328
            self.assertEqual(wire.payload_bytes, 82016 + delta + 3456 * ((cut <= 1) + (cut <= 14)))
            self.assertEqual(wire.previous_mix_slot, (cut - 1) % 2)
            for n in (2, 31, 52, 256):
                batch = DeepseekHandoff(17, n, 262144, cut)
                self.assertEqual(batch.payload_bytes, n * wire.payload_bytes)
                self.assertEqual(batch.cache_bytes, n * wire.cache_bytes)
                self.assertLess(4 * ((batch.payload_bytes + 2) // 3) + 8192, 32 * 1024 * 1024)
        self.assertEqual(DeepseekHandoff(0, 1, 1024, 1).engram_layers, (1, 14))
        self.assertEqual(DeepseekHandoff(0, 1, 1024, 11).cache_source, 8)
        self.assertEqual(DeepseekHandoff(0, 1, 1024, 39).selection_layer, 36)

    def test_cut31_wire_appends_one_position_delta_without_repacking_hidden(self):
        original = DeepseekHandoff(1023, 1, 1024)
        candidate = DeepseekHandoff(1023, 1, 1024, 31)
        self.assertEqual(original.wire_layout, "mhc4-f32le+mix24-f32le")
        self.assertNotEqual(original.wire_layout, candidate.wire_layout)
        self.assertEqual((original.payload_bytes, candidate.payload_bytes, candidate.cache_bytes),
                         (82016, 93540, 11524))
        self.assertEqual(candidate.previous_mix_slot, 0)
        residuals = struct.pack("<I", 0x7fc01234) * (candidate.residual_bytes // 4)
        mix = bytes(range(96))
        chunks = (b"\x00\x80" * 512, b"\x00\x3c" * 128, struct.pack("<512i", 0, *([-1] * 511)),
                  struct.pack("<i", 1), struct.pack("<2048i", 0, *([-1] * 2047)))
        tail = b"".join(chunks)
        payload = candidate.encode(residuals, mix, cache=tail)
        self.assertEqual(payload[:82016], original.encode(residuals, mix))
        self.assertEqual([view.tobytes() for view in candidate.decode_parts(payload)], [residuals, mix, tail])
        for lo, hi, chunk in zip((82016, 83040, 83296, 85344, 85348), (83040, 83296, 85344, 85348, 93540), chunks):
            self.assertEqual(payload[lo:hi], chunk)
        with self.assertRaisesRegex(ValueError, "cache delta requires"):
            candidate.decode(payload)
        with self.assertRaises(ValueError):
            candidate.encode(residuals, mix)
        with self.assertRaises(ValueError):
            candidate.decode_parts(payload[:82016])
        with self.assertRaises(ValueError):
            original.decode_parts(payload)
        with self.assertRaises(ValueError):
            DeepseekHandoff(1023, 2, 1024, 31)

    def test_batch_wire_groups_residuals_mixes_deltas_and_engram_rows(self):
        for cut in (1, 11, 20, 24, 39):
            h = DeepseekHandoff(19, 3, 1024, cut)
            residuals = b"x" * h.residual_bytes
            mix = b"m" * h.previous_mix_bytes
            tails = b"".join(bytes([row]) * h.delta_bytes for row in range(h.rows))
            ple = b"".join(bytes([layer]) * (3456 * h.rows) for layer in h.engram_layers)
            frame = h.encode(residuals, mix, cache=tails + ple)
            self.assertEqual(tuple(h.decode_parts(frame)), (residuals, mix, tails + ple))
            with self.assertRaises(ValueError):
                h.decode_parts(frame[:-1])
