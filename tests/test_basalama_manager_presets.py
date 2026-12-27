from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from basalama.cluster import ClusterCoordinator
from basalama.presets import PresetStore
from basalama_app import make_unified_handler


class BasalamaManagerPresetTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = PresetStore(Path(tmp.name) / "presets.json")
        self.model = {"id": "sample", "arch": "qwen4exp", "layers": 40, "path": "sample.gguf"}
        self.session = SimpleNamespace(status=lambda: {"loaded": False}, load=Mock(return_value={"loaded": True}))
        ctl = SimpleNamespace(
            session=self.session, presets=self.store, cluster=ClusterCoordinator(Path(tmp.name) / "nodes.json"),
            catalog=SimpleNamespace(get=lambda mid: self.model if mid == "sample" else None,
                                    refresh=lambda: {"sample": self.model}),
            config=SimpleNamespace(modules_dir=Path(tmp.name)),
            get_saved_model_settings=lambda mid: {"kv-cache": "k8v4", "context": 8192, "draft": True},
        )
        for name, value in (("_pc_web_memory", {}), ("module_library", {})):
            mock = patch("basalama_app." + name, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)
        def respond(handler, payload, status=200):
            handler.result = status, payload
        cls = make_unified_handler(SimpleNamespace(Handler=object, json_response=respond), ctl)
        self.handler = cls()
        self.local = {"pc": "local", "model": "sample", "start": 0, "end": 40, "memory": "gpu", "gpu": 0}

    def post(self, route, payload=None):
        self.handler.path = "/manager/api/" + route
        self.handler.command = "POST"
        self.handler._read_manager_body = lambda: payload or {}
        self.assertTrue(self.handler._handle_manager())
        return self.handler.result

    def test_saved_local_preset_roundtrips_and_applies_with_actual_arguments(self):
        code, layout = self.post("layout/info", {"model": "sample"})
        self.assertEqual(code, 200)
        self.assertEqual(layout["rows"], [self.local])
        self.assertEqual(layout["pcs"][0]["id"], "local")
        row = {**self.local, "expert_rank": "rank-42", "projector": "none", "engram": ["F:/engram"]}
        code, data = self.post("presets/save", {"model": "sample", "name": "Preset A", "rows": [row]})
        self.assertEqual(code, 200, data)
        pid = data["preset"]["id"]
        self.assertEqual(data["profile"]["presets"][0]["base_model"], "sample")
        self.assertFalse(data["profile"]["capabilities"]["chimera_presets"])
        self.assertEqual(self.store.get(pid)["modules"], {"rank-module": "rank-42", "mmproj-module": "none", "engram-module": "F:/engram"})
        self.assertEqual(self.post("layout/info", {"model": pid})[1]["rows"], [row])
        code, applied = self.post("presets/apply", {"preset_id": pid})
        self.assertEqual(code, 200, applied)
        self.session.load.assert_called_once_with("sample", rank="rank-42", mmproj="none", engram="F:/engram",
                                                  mtp=None, context=8192, kv="k8v4", spec_mode="lookup")
        self.assertEqual(self.post("presets/delete", {"preset_id": pid})[1]["name"], "Preset A")

    def test_layout_reports_local_physical_range_separately_from_total(self):
        self.model.update(arch="deepseek41", stage=[0, 31])
        code, body = self.post("layout/models", {"pc": "local"})
        self.assertEqual(code, 200)
        self.assertEqual(body["models"][0]["file_layers"], [0, 31])
        self.assertEqual(body["models"][0]["layers"], 40)
        self.model["stage_members"] = [{"stage": [0, 31]}, {"stage": [20, 40]}]
        code, body = self.post("profile/info")
        self.assertEqual(code, 200)
        self.assertEqual(body["models"][0]["file_layer_ranges"], [[0, 31], [20, 40]])

    def test_no_silent_local_fallback_or_mock_mutation(self):
        for row in ({**self.local, "pc": "peer"}, {**self.local, "end": 39},
                    {**self.local, "memory": "ram"}, {**self.local, "start": False},
                    {**self.local, "expert_placement": False}):
            with self.subTest(row=row):
                self.assertEqual(self.post("presets/save", {"model": "sample", "name": "bad", "rows": [row]})[0], 400)
        self.assertEqual(self.store.list_presets(), [])
        self.session.load.assert_not_called()
        status, settings = self.post("pc-exec-settings")
        self.assertEqual(status, 200)
        self.assertFalse(settings["supported"])
        status, data = self.post("residency/lru-policy")
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        self.handler.headers = {"Host": "127.0.0.1:8100"}
        self.handler.server = SimpleNamespace(server_port=8100)
        self.handler.client_address = ("127.0.0.1", 12345)
        for endpoint in ("move-experts", "slot-limits", "save-preset", "lru-policy"):
            with self.subTest(endpoint=endpoint):
                status, data = self.post("residency/" + endpoint, {"pid": 1})
                self.assertEqual(status, 403)
                self.assertIn("error", data)
        status, data = self.post("residency/move-component")
        self.assertEqual(status, 501)
        self.assertFalse(data["ok"])

    def test_external_draft_requires_explicit_dflash_and_preserves_the_mode(self):
        payload = {"model": "sample", "name": "DFlash", "rows": [self.local]}
        self.assertEqual(self.post("presets/save", {**payload, "spec_mode": "dflash"})[0], 400)
        self.assertEqual(self.post("presets/save", {**payload, "spec_mode": "mtp"})[0], 400)
        payload["rows"] = [{**self.local, "draft_model": {"module": "dflash-module"}}]
        self.assertEqual(self.post("presets/save", {**payload, "spec_mode": "lookup"})[0], 400)
        code, saved = self.post("presets/save", {**payload, "spec_mode": "dflash"})
        self.assertEqual(code, 200, saved)
        self.assertEqual(saved["preset"]["spec_mode"], "dflash")
        code, applied = self.post("presets/apply", {"preset_id": saved["preset"]["id"]})
        self.assertEqual(code, 200, applied)
        self.assertEqual(self.session.load.call_args.kwargs["spec_mode"], "dflash")
        self.assertEqual(self.session.load.call_args.kwargs["mtp"], "dflash-module")

    def test_remote_pc_register_plan_roundtrip_and_cannot_apply_as_local(self):
        code, reg = self.post("nodes/save", {"name": "rear", "url": "http://192.168.137.177:19542"})
        self.assertEqual(code, 200, reg)
        peer = reg["node"]["id"]
        self.assertEqual(self.post("layout/info", {"model": "sample"})[1]["pcs"][-1],
                         {"id": peer, "name": "rear"})
        remote_models = [{"id": "other-rear", "arch": "qwen4exp", "layers": 40}]
        with patch.object(ClusterCoordinator, "node_catalog", return_value=remote_models) as catalog:
            self.assertEqual(self.post("layout/models", {"pc": peer})[1]["models"], remote_models)
            catalog.assert_called_once_with(peer, timeout=4.0)
        rows = [{**self.local, "end": 20}, {**self.local, "pc": peer, "model": "other-rear", "start": 20}]
        payload = {"model": "sample", "name": "Split", "rows": rows, "plan_only": True}
        code, saved = self.post("presets/save", payload)
        self.assertEqual(code, 200, saved)
        pid = saved["preset"]["id"]
        self.assertEqual(self.post("layout/info", {"model": pid})[1]["rows"], rows)
        self.assertEqual(self.post("presets/apply", {"preset_id": pid})[0], 400)
        self.session.load.assert_not_called()
        for invalid in ({**rows[1], "start": 21}, {**rows[1], "pc": "removed"}, {**rows[1], "end": 39}):
            self.assertEqual(self.post("presets/save", {**payload, "rows": [rows[0], invalid]})[0], 400)

    def test_draft_mode_inferred_without_frontend_selector(self):
        payload = {"model": "sample", "name": "Inferred", "rows": [
            {**self.local, "draft_model": {"module": "draft-asset"}}]}
        with patch("basalama_app.module_library", return_value={"mtp": [{"id": "draft-asset", "method": "dflash"}]}):
            code, data = self.post("presets/save", payload)
        self.assertEqual(code, 200, data)
        self.assertEqual(data["preset"]["spec_mode"], "dflash")
        pid = data["preset"]["id"]
        code, updated = self.post("presets/save", {**payload, "preset_id": pid})
        self.assertEqual(code, 200, updated)
        self.assertEqual(updated["preset"]["spec_mode"], "dflash")

    def test_external_mtp_preset_roundtrips_without_embedded_flag(self):
        payload = {"model": "sample", "name": "MTP", "spec_mode": "mtp",
                   "rows": [{**self.local, "draft_model": {"module": "qfn-mtp-module"}}]}
        code, saved = self.post("presets/save", payload)
        self.assertEqual(code, 200, saved)
        self.assertEqual(self.post("presets/apply", {"preset_id": saved["preset"]["id"]})[0], 200)
        self.assertEqual(self.session.load.call_args.kwargs["spec_mode"], "mtp")
        self.assertEqual(self.session.load.call_args.kwargs["mtp"], "qfn-mtp-module")
        self.model["arch"] = "gemma4"
        self.assertEqual(self.post("presets/save", payload)[0], 400)
