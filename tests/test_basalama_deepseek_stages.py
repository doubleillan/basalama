import tempfile
import unittest
from pathlib import Path

from basalama.deepseek_experts import ExpertRange
from basalama.deepseek_stages import (
    _COMPRESSOR, _INDEX_KEYS, _INDEX_OWNERS, _INDEX_QUERY, _KV_OWNERS, _LAYER_REQUIRED, _PLE_WEIGHTS, _SHARED,
    plan_deepseek_stage_manifest,
)
from tests.test_basalama_deepseek_experts import GGUFWriter


def stage_file(path, layers, first, last, *, output=True, embedding=True, engram=False, skip=(), extra=False,
               ratios=(0, 0, 2, 2), engram_layers=(1,)):
    gg = GGUFWriter()
    gg.add("general.architecture", "deepseek41")
    for key, number in (("block_count", len(ratios)), ("embedding_length", 256), ("expert_feed_forward_length", 256),
                        ("expert_count", 2), ("expert_shared_count", 1)):
        gg.add(f"deepseek41.{key}", number, "u32")
    gg.add("basalama.stage.first_layer", first, "u32")
    gg.add("basalama.stage.last_layer", last, "u32")
    gg.add("deepseek41.ple.layers", list(engram_layers), "array:i32")
    gg.add("deepseek41.attention.compress_ratios", list(ratios), "array:i32")
    if embedding:
        gg.add_raw("token_embd.weight", [256, 8], "F32", bytes(256 * 8 * 4))
    if output:
        gg.add_raw("output.weight", [256, 8], "F32", bytes(256 * 8 * 4))
        gg.add_raw("output_norm.weight", [256], "F32", bytes(256 * 4))
    if engram:
        gg.add_raw("per_layer_token_embd.weight", [256, 1], "IQ4_NL", b"E" * 144)
    if extra:
        gg.add_raw(f"blk.{len(ratios)}.ffn_norm.weight", [256], "F32", bytes(256 * 4))
    for layer in layers:
        for role in ("gate", "up", "down"):
            gg.add_raw(f"blk.{layer}.ffn_{role}_exps.weight", [256, 256, 2], "IQ1_M", bytes(56 * 256 * 2))
        wanted = _LAYER_REQUIRED | _SHARED
        if layer in engram_layers:
            wanted |= _PLE_WEIGHTS
        if ratios[layer] and layer in _KV_OWNERS:
            wanted |= _COMPRESSOR | _INDEX_KEYS
            if ratios[layer] == 2:
                wanted |= {"attn_compressor_gate.weight"}
        if ratios[layer] and layer in _INDEX_OWNERS:
            wanted |= _INDEX_QUERY
        for name in sorted(wanted):
            full = f"blk.{layer}.{name}"
            if full in skip:
                continue
            ty = "BF16" if name in {"attn_compressor_kv.weight", "attn_compressor_gate.weight", "indexer.attn_k.weight",
                                    "indexer.attn_q_b.weight", "indexer.proj.weight"} else "F32"
            gg.add_raw(full, [256], ty, bytes(256 * (2 if ty == "BF16" else 4)))
    gg.write(path)


class DeepseekStageManifestTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.front = Path(tmp.name) / "front.gguf"
        self.back = Path(tmp.name) / "rear.gguf"
        stage_file(self.front, [0, 1, 2], 0, 2, engram=True)
        stage_file(self.back, [2, 3], 2, 3, extra=True)

    def plan(self, cut=2, end=4):
        return plan_deepseek_stage_manifest([ExpertRange(self.front, 0, cut), ExpertRange(self.back, cut, end)])

    def test_overlapping_files_assign_nonoverlapping_stages_and_disk_engram(self):
        manifest = self.plan()
        self.assertFalse(manifest.runtime_ready)
        front, rear = manifest.stages
        self.assertEqual(([l.index for l in front.expert_layers], [l.index for l in rear.expert_layers]), ([0, 1], [2, 3]))
        self.assertEqual(front.embedding.path, self.front.resolve())
        self.assertIsNone(rear.embedding)
        self.assertEqual((front.engram.path, front.engram.size, front.engram_layers), (self.front.resolve(), 144, (1,)))
        self.assertIsNone(rear.engram)
        self.assertNotIn("output.weight", {t.name for t in front.tensors})
        self.assertIn("output.weight", {t.name for t in rear.tensors})
        self.assertEqual((rear.compressed_kv_owners, rear.index_owners), ((2,), (2,)))
        self.assertEqual(rear.unassigned, ("blk.4.ffn_norm.weight",))

    def test_refuses_cut_that_would_require_cross_node_compressed_cache(self):
        with self.assertRaisesRegex(ValueError, "compressed KV/index cache nonlocal"):
            self.plan(cut=3)
        with self.assertRaisesRegex(ValueError, "cover the complete model"):
            self.plan(end=3)

    def test_refuses_missing_rear_head_or_local_nonexpert_tensor(self):
        stage_file(self.back, [2, 3], 2, 3, output=False)
        with self.assertRaisesRegex(ValueError, "rear stage is missing its output"):
            self.plan()
        stage_file(self.back, [2, 3], 2, 3, skip={"blk.2.attn_compressor_gate.weight"})
        with self.assertRaisesRegex(ValueError, "missing nonexpert tensors: attn_compressor_gate.weight"):
            self.plan()

    def test_post_layer20_indexer_has_queries_but_reuses_layer20_keys(self):
        ratios = (0, 0) + (2,) * 18 + (1,) * 20
        layout = dict(ratios=ratios, engram_layers=(1, 14))
        stage_file(self.front, range(31), 0, 30, engram=True, **layout)
        stage_file(self.back, range(20, 40), 20, 39, **layout)
        _, rear = self.plan(cut=20, end=40).stages
        names = {t.name for t in rear.tensors}
        self.assertEqual(rear.compressed_kv_owners, (20,))
        self.assertEqual(rear.index_owners, (20, 24, 28, 32, 36))
        for layer in (24, 28, 32, 36):
            self.assertIn(f"blk.{layer}.indexer.attn_q_b.weight", names)
            self.assertNotIn(f"blk.{layer}.indexer.attn_k.weight", names)
        stage_file(self.back, range(20, 40), 20, 39, skip={"blk.20.indexer.attn_k.weight"}, **layout)
        with self.assertRaisesRegex(ValueError, "layer 20: missing nonexpert tensors: indexer.attn_k.weight"):
            self.plan(cut=20, end=40)
