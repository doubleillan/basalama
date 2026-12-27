"""CPU-only unit tests for basalama catalog, NTFS junction/cycle safety, and module validation."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO = str(Path(__file__).resolve().parent.parent)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from basalama.catalog import ModelCatalog
from basalama.gguf_meta import HEADER_SCHEMA
from basalama.config import BasalamaConfig, resolve_config
from basalama.modules import apply as apply_modules
from basalama.modules import basalt_expert_profile, inspect_rank_file
from basalama.modules import view as view_modules


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class RankProfileTest(unittest.TestCase):
    def test_converts_illama_ranks_in_order_and_keeps_original(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pairs = (1, 0, 0, 1, 0, 0, 1, 1)
            expected = struct.pack("<5I8H4i", 1, 2, 2, 4, 4, *pairs, 2, 1, 0, 3)
            sources = {"qfn.bin": b"STRP" + expected, "pairs.bin": struct.pack("<8i", *pairs)}
            results = []
            for filename, data in sources.items():
                source = root / filename
                source.write_bytes(data)
                converted = basalt_expert_profile(source, root / "cache", 2, 2)
                results.append(converted)
                self.assertEqual(converted.read_bytes(), expected)
                self.assertEqual(source.read_bytes(), data)
                with self.assertRaisesRegex(ValueError, "레이어/전문가"):
                    basalt_expert_profile(source, root / "cache", 1, 2)
            self.assertEqual(*results)
            self.assertEqual(inspect_rank_file(results[0])["format"], "basalt")
            self.assertEqual(basalt_expert_profile(results[0], root / "unused", 2, 2), results[0])


def _write_minimal_gguf(
    path: Path,
    *,
    arch: str,
    name: str,
    layers: int = 4,
    experts: int = 0,
    embd: int = 2048,
    ple_width: int | None = None,
    ple_rows: int | None = None,
    ple_tensor_only: bool = False,
    deepseek_bounds: tuple[int, int] | None = None,  # inclusive GGUF fields
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kvs: list[tuple[str, int, bytes]] = []
    if not ple_tensor_only:
        kvs.append(("general.architecture", 8, _pack_gguf_str(arch)))
        kvs.append(("general.name", 8, _pack_gguf_str(name)))
        kvs.append((f"{arch}.block_count", 4, struct.pack("<I", layers)))
        kvs.append((f"{arch}.embedding_length", 4, struct.pack("<I", embd)))
        kvs.append((f"{arch}.context_length", 4, struct.pack("<I", 16384)))
        if deepseek_bounds is not None:
            first, last = deepseek_bounds
            kvs.append(("basalama.stage.first_layer", 4, struct.pack("<I", first)))
            kvs.append(("basalama.stage.last_layer", 4, struct.pack("<I", last)))
        if experts > 0:
            kvs.append((f"{arch}.expert_count", 4, struct.pack("<I", experts)))
        if ple_width is not None:
            # array of uint32 [1]
            kvs.append((f"{arch}.ple.layers", 9, struct.pack("<IQI", 4, 1, 1)))
            kvs.append((f"{arch}.embedding_length_per_layer_input", 4, struct.pack("<I", ple_width)))
            kvs.append((f"{arch}.ple.head_vocab_sizes", 9, struct.pack("<IQI", 4, 1, 1000)))
            kvs.append((f"{arch}.ple.head_offsets", 9, struct.pack("<IQI", 4, 1, 0)))

    tensors: list[tuple[str, list[int], int, int]] = []
    if ple_tensor_only and ple_width is not None and ple_rows is not None:
        tensors.append(("per_layer_token_embd.weight", [ple_width, ple_rows], 8, 0))  # Q8_0
    else:
        tensors.append(("token_embd.weight", [embd, 32], 1, 0))  # F16

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vtype, payload in kvs:
        buf += _pack_gguf_str(k)
        buf += struct.pack("<I", vtype)
        buf += payload
    for tname, shape, ttype, toff in tensors:
        buf += _pack_gguf_str(tname)
        buf += struct.pack("<I", len(shape))
        for d in shape:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ttype, toff)
    path.write_bytes(bytes(buf))


class BasalamaCatalogAndModulesTest(unittest.TestCase):
    def test_deepseek_overlapping_physical_members_and_v1_cache_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models = root / "models"
            folder = models / "deepseek1214"
            front = folder / "layers-00-30.gguf"
            rear = folder / "layers-20-39.gguf"
            for path, bounds in ((front, (0,30)), (rear, (20,39))):
                _write_minimal_gguf(path, arch="deepseek41", name="fixture", layers=40, experts=384,
                                    embd=5120, deepseek_bounds=bounds)
            cfg = resolve_config(models_dir_arg=models, local_config_path=root / "absent.json")
            from dataclasses import replace
            cfg = replace(cfg, cache_dir=root / "cache")
            cat = ModelCatalog(cfg)
            for path in (front, rear):
                st = path.stat()
                cat.heads[str(path)] = [[st.st_size, st.st_mtime_ns], {"arch":"deepseek41", "schema":1, "stage":None}]
            found = cat.refresh()
            self.assertEqual(found["deepseek1214"]["stage_members"], [
                {"path":str(front), "stage":[0,31]}, {"path":str(rear), "stage":[20,40]}])
            self.assertEqual(cat.heads[str(front)][1]["schema"], HEADER_SCHEMA)

    def test_shared_rank_is_selected_by_contents_and_never_breaks_a_tie_by_name(self):
        from basalama import split_rank
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            body = root / "model" / "unnamed.gguf"
            body.parent.mkdir()
            body.touch()
            modules = root / "central"
            folder = modules / "rank" / "subfolder"
            folder.mkdir(parents=True)
            profile = folder / "arbitrary.prof"
            profile.write_bytes(struct.pack("<5I8H4i", 1, 2, 2, 4, 4, 1, 0, 0, 1, 0, 0, 1, 1, 2, 1, 0, 3))
            (folder / "mismatch.prof").write_bytes(struct.pack("<5I2Hi", 1, 1, 1, 1, 1, 0, 0, 0))
            (folder / "broken.bin").write_bytes(b"bad")
            model = dict(path=str(body), arch="deepseek41", layers=2, expert_count=2, _modules_dir=modules)
            self.assertEqual(split_rank.deepseek_default(model), profile.resolve())
            (folder / "second.prof").write_bytes(profile.read_bytes())
            with self.assertRaises(split_rank.SplitRankError):
                split_rank.deepseek_default(model)
            catalog = SimpleNamespace(config=SimpleNamespace(modules_dir=modules, models_dir=root / "model"))
            self.assertEqual(split_rank.resolve(catalog, model, inspect_rank_file(profile)["id"]), profile)

    def test_deepseek_gate_without_lookup_table_is_external(self):
        from basalama.gguf_meta import read_gguf_header
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "front.gguf"
            _write_minimal_gguf(path, arch="deepseek41", name="front", deepseek_bounds=(0, 2))
            path.write_bytes(path.read_bytes().replace(_pack_gguf_str("token_embd.weight"),
                                                       _pack_gguf_str("blk.1.engram_gate.weight")))
            head = read_gguf_header(path)
            self.assertFalse(head["engram_embedded"])
            self.assertIsNone(head["ple_tensor"])
            self.assertEqual(head["stage"], [0, 3])

    def test_invalid_deepseek_bounds_are_not_cataloged_as_a_full_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_path = root / "models" / "invalid" / "layers-20-40.gguf"
            _write_minimal_gguf(model_path, arch="deepseek41", name="fixture", layers=40,
                                experts=384, embd=5120, deepseek_bounds=(20,40))
            from dataclasses import replace
            cfg = resolve_config(models_dir_arg=root / "models", local_config_path=root / "absent.json")
            cat = ModelCatalog(replace(cfg, cache_dir=root / "cache"))
            self.assertEqual(cat.refresh(), {})
            self.assertIn("invalid declared DeepSeek stage bounds", cat.warnings[0]["reason"])

    def test_models_dir_resolution_priority(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            local_cfg = root / "local_config.json"
            local_cfg.write_text(json.dumps({"models_dir": str(root / "from_local")}), encoding="utf-8")

            old_env = os.environ.get("BASALAMA_MODELS_DIR")
            try:
                os.environ["BASALAMA_MODELS_DIR"] = str(root / "from_env")
                c1 = resolve_config(models_dir_arg=root / "from_cli", local_config_path=local_cfg)
                self.assertEqual(c1.models_dir, root / "from_cli")
                self.assertEqual(c1.models_dir_source, "cli")

                c2 = resolve_config(local_config_path=local_cfg)
                self.assertEqual(c2.models_dir, root / "from_env")
                self.assertEqual(c2.models_dir_source, "env:BASALAMA_MODELS_DIR")

                del os.environ["BASALAMA_MODELS_DIR"]
                c3 = resolve_config(local_config_path=local_cfg)
                self.assertEqual(c3.models_dir, root / "from_local")
                self.assertEqual(c3.models_dir_source, "local_config")
                self.assertEqual(c3.modules_dir, root / "from_local" / "attachments")
                self.assertEqual(c3.modules_dir_source, "models_dir/attachments")
            finally:
                if old_env is None:
                    os.environ.pop("BASALAMA_MODELS_DIR", None)
                else:
                    os.environ["BASALAMA_MODELS_DIR"] = old_env

    def test_modules_dir_resolution_and_separate_folder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            custom_mods = root / "custom_modules"
            local_cfg = root / "local_config.json"
            local_cfg.write_text(
                json.dumps({"models_dir": str(models_dir), "modules_dir": str(custom_mods)}),
                encoding="utf-8",
            )
            _write_minimal_gguf(
                models_dir / "qwen4_35b_q4" / "qwen4.gguf",
                arch="qwen4exp",
                name="Qwen4",
                layers=40,
                experts=256,
                ple_width=128,
            )
            _write_minimal_gguf(
                custom_mods / "engram" / "ext-engram.gguf",
                arch="qwen4exp",
                name="engram",
                ple_width=128,
                ple_rows=1024,
                ple_tensor_only=True,
            )

            old_env = os.environ.get("BASALAMA_MODULES_DIR")
            try:
                os.environ["BASALAMA_MODULES_DIR"] = str(root / "env_mods")
                c1 = resolve_config(modules_dir_arg=root / "cli_mods", local_config_path=local_cfg)
                self.assertEqual(c1.modules_dir, root / "cli_mods")
                self.assertEqual(c1.modules_dir_source, "cli")

                c2 = resolve_config(local_config_path=local_cfg)
                self.assertEqual(c2.modules_dir, root / "env_mods")
                self.assertEqual(c2.modules_dir_source, "env:BASALAMA_MODULES_DIR")

                del os.environ["BASALAMA_MODULES_DIR"]
                c3 = resolve_config(local_config_path=local_cfg)
                self.assertEqual(c3.modules_dir, custom_mods)
                self.assertEqual(c3.modules_dir_source, "local_config")

                cat = ModelCatalog(c3)
                models = cat.refresh()
                mv = view_modules(cat, models["qwen4_35b_q4"])
                self.assertEqual(len(mv["engram"]), 1)
                self.assertEqual(mv["engram"][0]["label"], "ext-engram.gguf")
                self.assertEqual(mv["engram"][0]["compatibility"], "compatible")
            finally:
                if old_env is None:
                    os.environ.pop("BASALAMA_MODULES_DIR", None)
                else:
                    os.environ["BASALAMA_MODULES_DIR"] = old_env

    def test_mismatched_filename_excludes_attachments_and_archives(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            cache_dir = root / "cache"
            # Folder name != gguf filename
            _write_minimal_gguf(
                models_dir / "qwen4_35b_q4" / "Qwen4-35B-A3B-UD-Q4_K_XL-nomtp.gguf",
                arch="qwen4exp",
                name="Qwen4-35B-A3B",
                layers=40,
                experts=256,
                ple_width=128,
            )
            # Archive & intermediate files must NOT be registered as bodies
            _write_minimal_gguf(
                models_dir / "qwen4_35b_q4" / "archive" / "old.gguf",
                arch="qwen4exp",
                name="Old",
            )
            (models_dir / "qwen4_35b_q4" / "convert.gguf.tmp").write_bytes(b"GGUF")
            # Attachment engram must NOT be registered as a chat model
            _write_minimal_gguf(
                models_dir / "attachments" / "engram" / "qwen4-engram.gguf",
                arch="qwen4exp",
                name="engram",
                ple_width=128,
                ple_rows=1024,
                ple_tensor_only=True,
            )
            # Dense model without PLE
            _write_minimal_gguf(
                models_dir / "gemma4-12b" / "gemma4-12b.gguf",
                arch="gemma4",
                name="Gemma4-12B",
                layers=48,
                experts=0,
                embd=3840,
            )

            cfg = BasalamaConfig(
                repo_root=root,
                models_dir=models_dir,
                models_dir_source="test",
                modules_dir=models_dir / "attachments",
                modules_dir_source="models_dir/attachments",
                cache_dir=cache_dir,
                readonly_mmproj_bindings=None,
                default_engine_exe=None,
                default_engine_source="none",
            )
            cat = ModelCatalog(cfg)
            models = cat.refresh()
            self.assertEqual(set(models.keys()), {"qwen4_35b_q4", "gemma4-12b"})
            self.assertEqual(Path(models["qwen4_35b_q4"]["path"]).name, "Qwen4-35B-A3B-UD-Q4_K_XL-nomtp.gguf")

            # Compatible engram passes
            mv = view_modules(cat, models["qwen4_35b_q4"])
            self.assertEqual(len(mv["engram"]), 1)
            self.assertEqual(mv["engram"][0]["compatibility"], "compatible")
            applied = apply_modules(cat, models["qwen4_35b_q4"], {"engram-module": "qwen4-engram.gguf"})
            self.assertIsNotNone(applied["engram_path"])

            # Incompatible engram on dense model is rejected
            with self.assertRaises(ValueError):
                apply_modules(cat, models["gemma4-12b"], {"engram-module": "qwen4-engram.gguf"})

            # Nonexistent module is rejected
            with self.assertRaises(ValueError):
                apply_modules(cat, models["qwen4_35b_q4"], {"engram-module": "does-not-exist.gguf"})

    def test_ntfs_junction_and_cycle_prevention(self) -> None:
        if os.name != "nt":
            self.skipTest("NTFS junction test is Windows-only")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_dir = root / "models"
            ext_dir = root / "external_drive" / "jmodel"
            _write_minimal_gguf(ext_dir / "ext-model.gguf", arch="qwen4exp", name="ExtModel", layers=40, experts=256)
            models_dir.mkdir(parents=True, exist_ok=True)

            # Create junction models/jmodel -> external_drive/jmodel
            jpath = models_dir / "jmodel"
            res = subprocess.run(["cmd", "/c", "mklink", "/J", str(jpath), str(ext_dir)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            # Create a cycle junction inside ext_dir pointing back to ext_dir
            cycle = ext_dir / "loop_back"
            res2 = subprocess.run(["cmd", "/c", "mklink", "/J", str(cycle), str(ext_dir)], capture_output=True, text=True)
            self.assertEqual(res2.returncode, 0, res2.stderr)

            cfg = BasalamaConfig(
                repo_root=root,
                models_dir=models_dir,
                models_dir_source="test",
                modules_dir=models_dir / "attachments",
                modules_dir_source="models_dir/attachments",
                cache_dir=root / "cache",
                readonly_mmproj_bindings=None,
                default_engine_exe=None,
                default_engine_source="none",
            )
            cat = ModelCatalog(cfg)
            models = cat.refresh()
            self.assertIn("jmodel", models)
            self.assertTrue(models["jmodel"]["is_junction"])
            self.assertEqual(len(cat.warnings), 0)


if __name__ == "__main__":
    unittest.main()
