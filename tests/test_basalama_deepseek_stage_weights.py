import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from basalama.deepseek_stage_weights import (
    _BLOCKS, _GEOMETRY, _LAYOUT, _RATIOS, _VOCAB, plan_deepseek1214_stage_weights,
)
from basalama.deepseek_stages import (
    CacheImport, StageCacheImports, _COMPRESSOR, _INDEX_KEYS, _INDEX_OWNERS, _INDEX_QUERY, _KV_OWNERS,
    _LAYER_REQUIRED, _PLE_WEIGHTS, _SHARED,
)
from tools.model_file import TENSOR_ALIGN


def reference_fixture(path, begin, end):
    """An already extent-validated synthetic header; cannot read an actual payload."""
    from math import prod

    at = 128
    tensors, expert_layers = {}, {}
    geometry = dict(_GEOMETRY, **{"attention.compress_ratios": list(_RATIOS) + [0, 0, 0]})

    def add(name, shp, ty, block=None):
        nonlocal at
        n, b = block or _BLOCKS[ty]
        size = prod(shp) // n * b
        t = dict(path=str(path), offset=at, bytes=size, type_id=ty, shape=list(shp))
        at += size
        tensors[name] = t
        return t

    for name in ("output.weight", "output_norm.weight", "token_embd.weight"):
        shape, types = _LAYOUT[name]
        add(name, shape, types[-1])
    if begin == 0:
        add("per_layer_token_embd.weight", (256, 48), 20, (32, 18))
    for layer in range(begin, end):
        tags = _LAYER_REQUIRED | _SHARED | {"exp_probs_b.bias", "exp_probs_b_vl.bias"}
        if layer in (1, 14):
            tags |= _PLE_WEIGHTS
        if layer in _KV_OWNERS:
            tags |= _COMPRESSOR | _INDEX_KEYS
            if _RATIOS[layer] == 2:
                tags |= {"attn_compressor_gate.weight"}
        if layer in _INDEX_OWNERS:
            tags |= _INDEX_QUERY
        for name in sorted(tags):
            shape, types = _LAYOUT.get(name, ((384,), (0,)))
            add(f"blk.{layer}.{name}", shape, types[-1])
        trio = expert_layers[layer] = {}
        for role in ("gate", "up", "down"):
            w, h = (2304, 5120) if role == "down" else (5120, 2304)
            t = add(f"blk.{layer}.ffn_{role}_exps.weight", (w, h, 384), 29, (256, 56))
            trio[role] = {**t, "bytes_per_expert": t["bytes"] // 384}
    return dict(native_geometry=geometry, declared_layers=40,
                routed_geometry={k: geometry[k] for k in ("embedding_length", "expert_feed_forward_length", "expert_count")},
                declared_stage_bounds=[begin, end], engram_layers=[1, 14], tensors=tensors, expert_layers=expert_layers,
                sources=[str(path)], source_sizes=[at],
                vocab_size=_VOCAB, pack_tensor_constraint_errors=[],
                engram_hash={
                    "ple.ngram_size": 4, "ple.heads_per_ngram": 8, "engram.pad_token_id": 2,
                    "engram.token_map": list(range(_VOCAB)), "ple.layer_multipliers": [7] * 8,
                    "ple.head_vocab_sizes": [1] * 48, "ple.head_offsets": list(range(48)),
                } if begin == 0 else {})


class DeepseekStageWeightsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.front, self.rear = (Path(temp.name).resolve() / name for name in ("front.gguf", "rear.gguf"))
        for p in (self.front, self.rear):
            p.write_bytes(b"")  # fixtures measure header planning, not giant bytes
        self.headers = {self.front: reference_fixture(self.front, 0, 31), self.rear: reference_fixture(self.rear, 20, 40)}
        self.read = self.enterContext(patch("basalama.deepseek_stage_weights.inspect_deepseek_reference",
                                            side_effect=lambda path, *, runtime_header: self.headers[path]))

    def test_each_role_needs_only_its_local_file_and_gets_no_offstage_weights(self):
        f = plan_deepseek1214_stage_weights(self.front, "front")
        self.read.assert_called_once_with(self.front, runtime_header=True)
        self.read.reset_mock()
        r = plan_deepseek1214_stage_weights(self.rear, "rear")
        self.read.assert_called_once_with(self.rear, runtime_header=True)
        self.assertEqual((f.begin, f.end, r.begin, r.end), (0, 20, 20, 40))
        self.assertEqual([e.index for e in f.expert_layers], list(range(20)))
        self.assertEqual([e.index for e in r.expert_layers], list(range(20, 40)))
        self.assertEqual((f.compressed_kv_owners, r.compressed_kv_owners), ((2, 8, 14), (20,)))
        self.assertEqual(r.index_query_layers, (20, 24, 28, 32, 36))
        self.assertEqual(f.engram.source.path, self.front)
        self.assertEqual(f.engram.source.size, 48 * 144)
        self.assertEqual(f.token_embedding.path, self.front)
        self.assertIsNone(r.engram)
        self.assertIsNone(r.token_embedding)
        for plan, file in [(f, self.front), (r, self.rear)]:
            names = {t.source.name for t in plan.loads}
            for t in plan.loads:
                self.assertEqual(t.source.path, file)
                if t.source.name.startswith("blk."):
                    self.assertIn(int(t.source.name.split(".")[1]), range(plan.begin, plan.end))
            self.assertEqual("output.weight" in names, plan is r)
            self.assertEqual("output_norm.weight" in names, plan is r)
            self.assertNotIn("token_embd.weight", names)
            self.assertNotIn("per_layer_token_embd.weight", names)
            self.assertNotIn(f"blk.{plan.begin}.exp_probs_b_vl.bias", names)
            self.assertIn(f"blk.{plan.begin}.exp_probs_b_vl.bias", plan.unassigned)

    def test_shared_engram_matches_by_header_and_explicit_choice_is_strict(self):
        # The directory and both stems deliberately have nothing in common.
        model = self.front.parent / "models" / "blue" / "island.gguf"
        module = model.parents[1] / "attachments" / "engram" / "sub" / "forest.GGUF"
        for file in (model, module):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        r = self.headers[model] = reference_fixture(model, 0, 31)
        r["source_signatures"] = ["body"]
        name = "per_layer_token_embd.weight"
        item = r["tensors"].pop(name)
        table = self.headers[module] = dict(r, sources=[str(module)], source_signatures=["disk"],
                                            tensors={name: dict(item, path=str(module))})
        plan = plan_deepseek1214_stage_weights(model, "front", cut=31)
        self.assertEqual(plan.external_engram, module)
        self.assertEqual(plan.source_signatures, ("body", "disk"))
        other = module.with_name("different.gguf")
        other.touch()
        self.headers[other] = dict(table, sources=[str(other)], tensors={name: dict(item, path=str(other))},
                                   engram_hash={**r["engram_hash"], "engram.pad_token_id": 3})
        self.assertEqual(plan_deepseek1214_stage_weights(model, "front").external_engram, module)
        with self.assertRaisesRegex(ValueError, "single matching"):
            plan_deepseek1214_stage_weights(model, "front", engram=other)
        self.headers[other]["engram_hash"] = r["engram_hash"]
        with self.assertRaisesRegex(ValueError, "single matching"):
            plan_deepseek1214_stage_weights(model, "front")
        self.assertEqual(plan_deepseek1214_stage_weights(model, "front", engram=other).external_engram, other)
        with self.assertRaises(ValueError):
            plan_deepseek1214_stage_weights(self.front, "front", engram=other)
        with self.assertRaises(ValueError):
            plan_deepseek1214_stage_weights(self.rear, "rear", engram=other)

    def test_custom_module_directory_deduplicates_the_same_table(self):
        folder = self.front.parent / "custom" / "engram"
        folder.mkdir(parents=True)
        original = folder / "a.gguf"
        original.touch()
        alias = folder / "b.gguf"
        try:
            alias.hardlink_to(original)
        except PermissionError:
            self.skipTest("hard links unavailable in this temporary directory")
        r = self.headers[self.front]
        r["source_signatures"] = ["front"]
        name = "per_layer_token_embd.weight"
        item = r["tensors"].pop(name)
        for path in (original, alias):
            self.headers[path] = dict(r, sources=[str(path)], source_signatures=["disk"],
                                      tensors={name: dict(item, path=str(path))})
        result = plan_deepseek1214_stage_weights(self.front, "front", modules_dir=folder.parent)
        self.assertTrue(original.samefile(result.external_engram))

    def test_front_external_engram_requires_one_matching_table(self):
        main = self.front.with_name("front-external-engram.gguf")
        main.touch()
        report = self.headers[main] = reference_fixture(main, 0, 31)
        report["source_signatures"] = ["main"]
        key = "per_layer_token_embd.weight"
        item = report["tensors"].pop(key)
        with self.assertRaisesRegex(ValueError, "single matching"):
            plan_deepseek1214_stage_weights(main, "front")
        table = main.with_name("engram-1.gguf")
        table.touch()
        other = self.headers[table] = dict(report, sources=[str(table)], tensors={key: dict(item, path=str(table))},
                                           source_signatures=["table"], vocab_size=3)
        with self.assertRaisesRegex(ValueError, "single matching"):
            plan_deepseek1214_stage_weights(main, "front")
        other["vocab_size"] = report["vocab_size"]
        plan = plan_deepseek1214_stage_weights(main, "front")
        self.assertEqual(plan.external_engram, table)
        self.assertEqual(plan.engram.source.path, table)
        self.assertEqual(plan.token_embedding.path, main)
        duplicate = main.with_name("engram-2.gguf")
        duplicate.touch()
        self.headers[duplicate] = dict(other, sources=[str(duplicate)], tensors={key: dict(item, path=str(duplicate))})
        with self.assertRaisesRegex(ValueError, "single matching"):
            plan_deepseek1214_stage_weights(main, "front")

    def test_packed_metadata_has_section_offsets_but_devices_widen_alone(self):
        p = plan_deepseek1214_stage_weights(self.rear, "rear")
        head = next(item for item in p.loads if item.source.name == "output.weight")
        gate = next(item for item in p.loads if item.source.name == "blk.20.ffn_gate_inp.weight")
        self.assertEqual((head.conversion, head.device_bytes, head.device_type), ("copy", head.source.bytes, 14))
        self.assertEqual((gate.conversion, gate.device_bytes, gate.device_type), ("bf16-to-f32", 2 * gate.source.bytes, 0))
        self.assertEqual(gate.packed_record()["type_id"], 30)
        self.assertEqual(gate.packed_record()["bytes"], gate.source.bytes)
        self.assertNotEqual(gate.packed_record()["offset"], gate.source.offset)
        pos = 0
        for item in p.loads:
            self.assertEqual(item.section_offset, (pos + TENSOR_ALIGN - 1) // TENSOR_ALIGN * TENSOR_ALIGN)
            self.assertEqual(item.packed_record()["section"], "gguf")
            pos = item.section_offset + item.source.bytes
        self.assertEqual(p.gguf_section_bytes, pos)
        desc = p.native_descriptor()
        self.assertEqual(desc["role"], "rear")
        self.assertEqual(desc["shard_sizes"], self.headers[self.rear]["source_sizes"])
        self.assertEqual(desc["tensors"][gate.source.name], {"shard": 0, "offset": gate.source.offset,
                         "type_id": 30, "bytes": gate.source.bytes, "shape": list(gate.source.shape)})

    def test_cut31_transfers_only_computed_dependencies_without_rear_weight_duplication(self):
        # Verify even a rear shard storing only 31..39 works; the actual
        # installed overlapping 20..39 shard must be accepted equally.
        self.headers[self.rear] = reference_fixture(self.rear, 31, 40)
        f = plan_deepseek1214_stage_weights(self.front, "front", cut=31)
        r = plan_deepseek1214_stage_weights(self.rear, "rear", cut=31)
        self.assertEqual((f.begin, f.end, r.begin, r.end), (0, 31, 31, 40))
        self.assertEqual(f.cache_imports, StageCacheImports())
        self.assertEqual(r.cache_imports, StageCacheImports(
            latent=(CacheImport(20, tuple(range(31, 40))),),
            keys=(CacheImport(20, (32, 36)),),
            selection=(CacheImport(28, (31,)),),
            candidates=(CacheImport(20, (32, 36)),),
        ))
        self.assertEqual(r.compressed_kv_owners, ())
        self.assertEqual(r.index_query_layers, (32, 36))
        self.assertEqual([e.index for e in r.expert_layers], list(range(31, 40)))
        self.assertFalse(any(load.source.name.startswith(("blk.20.", "blk.28.")) for load in r.loads))
        self.headers[self.rear] = reference_fixture(self.rear, 20, 40)
        overlapping = plan_deepseek1214_stage_weights(self.rear, "rear", cut=31)
        self.assertEqual([load.source.name for load in r.loads], [load.source.name for load in overlapping.loads])
        self.assertEqual((overlapping.native_descriptor()["begin"], overlapping.native_descriptor()["end"]), (31, 40))
        with self.assertRaisesRegex(ValueError, "invalid stage cut"):
            plan_deepseek1214_stage_weights(self.rear, "rear", cut=40)

    def test_intermediate_cuts_use_the_front_selection_until_the_next_indexer(self):
        self.headers[self.rear] = reference_fixture(self.rear, 20, 40)
        for cut in range(21, 32):
            with self.subTest(cut=cut):
                f = plan_deepseek1214_stage_weights(self.front, "front", cut=cut)
                r = plan_deepseek1214_stage_weights(self.rear, "rear", cut=cut)
                self.assertEqual((f.begin, f.end, r.begin, r.end), (0, cut, cut, 40))
                self.assertEqual(f.cache_imports, StageCacheImports())
                ids = tuple(i for i in (24, 28, 32, 36) if i >= cut)
                source = 20 if cut <= 24 else 24 if cut <= 28 else 28
                self.assertEqual(r.cache_imports.selection, () if cut in (24, 28) else
                                 (CacheImport(source, tuple(range(cut, ids[0]))),))
                self.assertEqual(r.cache_imports.latent, (CacheImport(20, tuple(range(cut, 40))),))
                self.assertEqual(r.cache_imports.keys, (CacheImport(20, ids),))
                self.assertEqual(r.cache_imports.candidates, r.cache_imports.keys)
                self.assertEqual(r.index_query_layers, ids)

    def test_all_39_stage_plans_assign_every_layer_once_and_keep_one_disk_reader(self):
        for cut in range(1, 40):
            with self.subTest(cut=cut):
                self.headers[self.front] = reference_fixture(self.front, 0, cut)
                self.headers[self.rear] = reference_fixture(self.rear, cut, 40)
                f = plan_deepseek1214_stage_weights(self.front, "front", cut=cut)
                r = plan_deepseek1214_stage_weights(self.rear, "rear", cut=cut)
                self.assertEqual([e.index for e in f.expert_layers + r.expert_layers], list(range(40)))
                self.assertIsNotNone(f.engram)
                self.assertIsNone(r.engram)
                self.assertEqual(f.compressed_kv_owners + r.compressed_kv_owners, (2, 8, 14, 20))
                self.assertEqual(f.index_query_layers + r.index_query_layers, (2, 8, 14, 20, 24, 28, 32, 36))
                for layer in (1, 14):
                    target = r if layer >= cut else f
                    self.assertIn(f"blk.{layer}.engram_kv.weight", {x.source.name for x in target.loads})

    def test_fail_closed_for_invalid_source_and_bad_native_shape(self):
        with self.assertRaisesRegex(ValueError, "assigned.*stage bounds"):
            plan_deepseek1214_stage_weights(self.rear, "front")
        r = self.headers[self.rear]
        r["tensors"]["blk.20.hc_attn_fn.weight"]["shape"][1] = 25
        with self.assertRaisesRegex(ValueError, "layout.*hc_attn_fn"):
            plan_deepseek1214_stage_weights(self.rear, "rear")
        r["native_geometry"]["attention.compress_ratios"][39] = 0
        with self.assertRaisesRegex(ValueError, "cut20 native header geometry"):
            plan_deepseek1214_stage_weights(self.rear, "rear")

    def test_rejects_missing_or_bad_front_disk_layout_only_where_owned(self):
        f = self.headers[self.front]
        f["engram_hash"]["ple.head_vocab_sizes"][3] = 48
        with self.assertRaisesRegex(ValueError, "Engram head range"):
            plan_deepseek1214_stage_weights(self.front, "front")
        del f["tensors"]["per_layer_token_embd.weight"]
        with self.assertRaisesRegex(ValueError, "source has no Engram table"):
            plan_deepseek1214_stage_weights(self.front, "front")
        self.assertIsNone(plan_deepseek1214_stage_weights(self.rear, "rear").engram)
