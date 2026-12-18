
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
        for change in ({"cut": 48}, {"host": "8.8.8.8"}, {"model": ""}, {"port": True},
                       {"front_host": self.row["host"]}, {"kv_cache": "fp8"}, {"model": "not local"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                save_config(self.root, "rear", {**self.row, **change}, self.models)
            self.assertEqual(read_view(self.root, "rear"), self.row)
        self.assertEqual(len(list(self.root.glob("*.json"))), 1)

    def test_front_preset_mode_needs_no_duplicate_model_settings(self):
        front = {k: v for k, v in self.row.items() if k != "front_host"}
        front.update(model="", allow_prepare=True)
        self.assertEqual(save_config(self.root, "front", front, {}),
                         {"host": front["host"], "port": front["port"], "allow_prepare": True})
        with self.assertRaises(ValueError):
            save_config(self.root, "rear", {**self.row, "model": ""}, {})
        self.assertEqual(read_view(self.root, "rear"), {})

    def test_front_can_be_saved_for_connection_checks(self):
        front = {k: v for k, v in self.row.items() if k != "front_host"}
        front.update(model="", allow_prepare=False)
        self.assertEqual(save_config(self.root, "front", front, {}),
                         {"host": front["host"], "port": front["port"]})

