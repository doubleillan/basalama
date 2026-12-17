import sys
import tempfile
import unittest
from pathlib import Path

from basalama.deepseek_experts import DeepseekExpertReader, ExpertRange, plan_deepseek_experts

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gguf_writer import GGUFWriter


def make_slice(path, layers, seed, *, engram=False, up="IQ1_M", embd=512, transpose_down=True, declared=None):
    gg = GGUFWriter()
    for key, number in (("block_count", 4), ("embedding_length", embd),
                        ("expert_feed_forward_length", 256), ("expert_count", 3)):
        gg.add(f"deepseek41.{key}", number, "u32")
    gg.add("general.architecture", "deepseek41")
    gg.add("deepseek41.ple.layers", [1], "array:i32")
    if declared is not None:
        gg.add("basalama.stage.first_layer", declared[0], "u32")
        gg.add("basalama.stage.last_layer", declared[1], "u32")
    if engram:
        gg.add_raw("per_layer_token_embd.weight", [256, 1], "IQ4_NL", b"E" * 144)
    blocks = {"IQ1_M": 56, "IQ1_S": 50, "Q2_0": 72}
    reference = {}
    for layer in layers:
        gg.add_raw(f"blk.{layer}.ffn_gate_inp.weight", [embd, 3], "F32", bytes(embd * 3 * 4))
        reference[layer] = [[] for _ in range(3)]
        for i, (name, qtype) in enumerate((("gate", "IQ1_M"), ("up", up), ("down", "IQ1_S"))):
            role = []
            for expert in range(3):
                pattern = bytes([seed, layer, i, expert])
                blob = pattern * (embd * blocks[qtype] // len(pattern))
                role.append(blob)
                reference[layer][expert].append(blob)
            shape = [256, embd, 3] if name == "down" and transpose_down else [embd, 256, 3]
            gg.add_raw(f"blk.{layer}.ffn_{name}_exps.weight", shape, qtype, b"".join(role))
    gg.write(path)
    return reference


class DeepseekExpertsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.front = self.root / "layers-00-02.gguf"
        self.rear = self.root / "layers-02-03.gguf"
        self.expected_front = make_slice(self.front, [0, 1, 2], 0x11, engram=True)
        self.expected_rear = make_slice(self.rear, [2, 3], 0x77)

    def test_global_range_and_exact_native_bytes_for_overlapping_inputs(self):
        plan = plan_deepseek_experts([ExpertRange(self.front, 0, 2), ExpertRange(self.rear, 2, 4)])
        self.assertEqual((plan.n_layers, plan.n_expert, plan.n_embd, plan.n_ff), (4, 3, 512, 256))
        self.assertEqual((plan.engram.type_id, plan.engram.row_bytes, plan.engram.rows), (20, 144, 1))
        native_bytes = 512 * (56 + 56 + 50)
        self.assertEqual([layer.index for layer in plan.layers], [0, 1, 2, 3])
        self.assertEqual([layer.packed_offset for layer in plan.layers], [i * 3 * native_bytes for i in range(4)])
        self.assertEqual(plan.packed_bytes, 4 * 3 * native_bytes)
        with DeepseekExpertReader(plan) as reader:
            out = bytearray(native_bytes)
            for layer in range(4):
                expected = self.expected_front if layer < 2 else self.expected_rear
                for expert in (0, 2, 1):
                    reader.read_into(layer, expert, out)
                    self.assertEqual(out, b"".join(expected[layer][expert]))
            with self.assertRaisesRegex(IndexError, "assigned range"):
                reader.read_into(4, 0, out)
            with self.assertRaisesRegex(IndexError, "expert ID"):
                reader.read_into(0, 3, out)
            with self.assertRaisesRegex(ValueError, "wrong size"):
                reader.read_into(0, 0, out[:-1])
        with self.assertRaisesRegex(ValueError, "closed"):
            reader.read_into(0, 0, out)

    def test_matches_official_converter_byte_for_byte(self):
        plan = plan_deepseek_experts([ExpertRange(self.front, 0, 2)])
        from model_sections import Experts, SourceModel

        packed = Experts(SourceModel([self.front]), [0, 1])
        expect = b"".join(packed.chunks())
        actual = bytearray(plan.packed_bytes)
        view = memoryview(actual)
        with DeepseekExpertReader(plan) as reader:
            for layer in plan.layers:
                for expert in range(plan.n_expert):
                    i = layer.packed_offset + expert * layer.blob_bytes
                    reader.read_into(layer.index, expert, view[i:i + layer.blob_bytes])
        self.assertEqual(actual, expect)

    def test_rejects_ownership_overlap_gap_and_missing_layer(self):
        for parts in ([ExpertRange(self.front, 0, 3), ExpertRange(self.rear, 2, 4)],
                      [ExpertRange(self.front, 0, 1), ExpertRange(self.rear, 2, 4)]):
            with self.subTest(parts=parts), self.assertRaisesRegex(ValueError, "contiguous"):
                plan_deepseek_experts(parts)
        with self.assertRaisesRegex(ValueError, "lacks a complete"):
            plan_deepseek_experts([ExpertRange(self.front, 3, 4)])

    def test_missing_engram_only_valid_for_non_engram_stage(self):
        rear = plan_deepseek_experts([ExpertRange(self.rear, 2, 4)])
        self.assertIsNone(rear.engram)
        without = self.root / "no-engram.gguf"
        make_slice(without, [1], 0x22)
        with self.assertRaisesRegex(ValueError, "source has no Engram"):
            plan_deepseek_experts([ExpertRange(without, 1, 2)])

    def test_rejects_mixed_gate_up_and_wrong_down_orientation(self):
        bad = self.root / "bad.gguf"
        make_slice(bad, [3], 0x22, up="IQ1_S")
        with self.assertRaisesRegex(ValueError, "gate/up types differ"):
            plan_deepseek_experts([ExpertRange(bad, 3, 4)])
        make_slice(bad, [3], 0x33, transpose_down=False)
        with self.assertRaisesRegex(ValueError, "unsupported expert shape"):
            plan_deepseek_experts([ExpertRange(bad, 3, 4)])

    def test_rejects_truncation_after_plan(self):
        plan = plan_deepseek_experts([ExpertRange(self.rear, 2, 4)])
        layer = plan.layer(3)
        with self.rear.open("r+b") as file:
            file.truncate(layer.down.offset + 3 * layer.down.bytes_per_expert - 1)
        with DeepseekExpertReader(plan) as reader:
            with self.assertRaisesRegex(EOFError, "truncated DeepSeek41 expert"):
                reader.read_into(3, 2, bytearray(layer.blob_bytes))

    def test_slice_bounds_are_checked_but_do_not_call_a_pack_ready(self):
        stage = self.root / "declared.gguf"
        make_slice(stage, [2, 3], 0x77, declared=(2, 2))
        self.assertEqual([layer.index for layer in plan_deepseek_experts([ExpertRange(stage, 2, 3)]).layers], [2])
        with self.assertRaisesRegex(ValueError, "source's declared stage bounds"):
            plan_deepseek_experts([ExpertRange(stage, 2, 4)])


if __name__ == "__main__":
    unittest.main()
