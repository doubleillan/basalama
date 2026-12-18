
import json
import tempfile
from pathlib import Path
from unittest import TestCase, mock

from basalama.manager_stage_config import read_view, save_config

class StageSettingsTests(TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.key = mock.patch.dict("os.environ", {"BASALAMA_STAGE_KEY": "x" * 32})
        self.key.start()
        self.addCleanup(self.key.stop)
        self.models = {"test/model": {"layers": 48, "arch": "qwen4exp"}}
        self.row = {"host": "192.168.137.177", "front_host": "192.168.137.1",
                    "port": 19549, "model": "test/model", "cut": 36, "context": 16384,
                    "kv_cache": "fp16", "allow_prepare": True}

    def test_worker_save_and_read_are_configuration_only(self):
        self.assertEqual(read_view(self.root, "rear"), {})
        self.assertEqual(save_config(self.root, "rear", self.row, self.models), self.row)
        raw = (self.root / "native_worker.json").read_text(encoding="utf-8")
        self.assertNotIn("x" * 32, raw)
        self.assertNotIn("load_model_on_start", json.loads(raw))
        self.assertEqual(read_view(self.root, "rear"), self.row)

    def test_invalid_config_preserves_the_previous_file(self):
        save_config(self.root, "rear", self.row, self.models)
        for change in ({"cut": 48}, {"host": "8.8.8.8"}, {"port": True},
                       {"front_host": self.row["host"]}, {"kv_cache": "fp8"}, {"model": "not local"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                save_config(self.root, "rear", {**self.row, **change}, self.models)
            self.assertEqual(read_view(self.root, "rear"), self.row)
        self.assertEqual(len(list(self.root.glob("*.json"))), 1)

    def test_front_and_rear_preset_mode_need_no_duplicate_model_settings(self):
        front = {k: v for k, v in self.row.items() if k != "front_host"}
        front.update(model="", allow_prepare=True)
        self.assertEqual(save_config(self.root, "front", front, {}),
                         {"host": front["host"], "port": front["port"], "allow_prepare": True})
        self.assertEqual(save_config(self.root, "rear", {**self.row, "model": "", "allow_prepare": True}, {}),
                         {"host": self.row["host"], "front_host": self.row["front_host"],
                          "port": self.row["port"], "allow_prepare": True})

    def test_front_can_be_saved_for_connection_checks(self):
        front = {k: v for k, v in self.row.items() if k != "front_host"}
        front.update(model="", allow_prepare=False)
        self.assertEqual(save_config(self.root, "front", front, {}),
                         {"host": front["host"], "port": front["port"], "allow_prepare": False})



    def test_reject_non_native_and_partial_models_before_replacing_settings(self):
        save_config(self.root, "rear", self.row, self.models)
        bad = (
            {"arch": "inkling2", "layers": 48},
            {"arch": "qwen35moe", "layers": 48, "structure": "moe", "expert_count": 128},
            {"arch": "gemma4", "layers": 48, "structure": "moe", "expert_count": 128},
            {"arch": "qwen4exp", "layers": 48, "stage": [36, 48]},
        )
        for entry in bad:
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                save_config(self.root, "rear", self.row, {"test/model": entry})
            self.assertEqual(read_view(self.root, "rear"), self.row)

    def test_deepseek_rejects_invalid_cut_or_missing_pins_without_opening_weights(self):
        save_config(self.root, "rear", self.row, self.models)
        models = {"deepseek": {"arch": "deepseek41", "layers": 40, "embedding_length": 5120,
                              "stage": [20, 40], "path": "not-a-real-file"}}
        with mock.patch("basalama.stage_model.bind_stage_source") as bind:
            with self.assertRaisesRegex(ValueError, "20 또는 31"):
                save_config(self.root, "rear", dict(self.row, model="deepseek", cut=30), models)
            with self.assertRaisesRegex(ValueError, "stage_pair"):
                save_config(self.root, "rear", dict(self.row, model="deepseek", cut=31), models)
            bind.assert_not_called()
        self.assertEqual(read_view(self.root, "rear"), self.row)

    def test_deepseek_changes_cannot_discard_existing_pins_or_change_role_extent(self):
        row = dict(self.row, model="deepseek", cut=31)
        pins = ["a"*64, "b"*64]
        file = self.root / "native_worker.json"
        file.write_text(json.dumps(dict(row, stage_pair=pins)), encoding="utf-8")
        models = {"deepseek": {"arch": "deepseek41", "layers": 40, "embedding_length": 5120,
                              "stage_members": [{"stage": [0, 31]}, {"stage": [20, 40]}],
                              "path": "not-a-real-file"}}
        with mock.patch("basalama.stage_model.bind_stage_source") as bind:
            # The rear shard may include extra layers before the execution cut.
            self.assertEqual(save_config(self.root, "rear", row, models), row)
            self.assertEqual(json.loads(file.read_text(encoding="utf-8"))["stage_pair"], pins)
            before = file.read_bytes()
            with self.assertRaisesRegex(ValueError, "stage_pair"):
                save_config(self.root, "rear", dict(row, cut=20), models)
            models["deepseek"]["stage_members"] = [{"stage": [0, 31]}]
            with self.assertRaisesRegex(ValueError, "31~39"):
                save_config(self.root, "rear", row, models)
            for bad_members in (["malformed"], {"stage": [20, 40]}, 20):
                models["deepseek"]["stage_members"] = bad_members
                with self.subTest(members=bad_members), self.assertRaises(ValueError):
                    save_config(self.root, "rear", row, models)
            bind.assert_not_called()
        self.assertEqual(file.read_bytes(), before)
