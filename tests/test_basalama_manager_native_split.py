"""Manager native split control flow; no network, GPU or child process required."""

from contextlib import contextmanager
from email.message import Message
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from basalama import manager_native_split as split
from basalama.native_stage import StageError, StageWorker
from basalama_app import make_unified_handler


_CONFIG = dict(model="Qwen test", host="192.168.10.18", port=19549, cut=2, context=128)
_SECRET = "abc0123456789" * 3


class NativeSplitTests(TestCase):
    def setUp(self):
        self.settings = split.NativeSplitSettings.parse(_CONFIG, _SECRET)
        self.model = dict(id=self.settings.model, arch="qwen4exp", layers=4, path="model.gguf")
        self.catalog = Mock()
        self.catalog.get.return_value = self.model
        self.engine = Mock()
        self.engine.resolve.return_value = Path("basalt-test.exe")
        config = SimpleNamespace(default_engine_exe=self.engine, cache_dir=Path("cache"))
        self.session = Mock()

        @contextmanager
        def reserve_idle_engine(require_unloaded=True):
            yield config, self.catalog

        self.session.reserve_idle_engine.side_effect = reserve_idle_engine
        self.manager = split.ManagerNativeSplit(self.session, self.settings)
        self.front = Mock(stage=1, shape=dict(lo=0, hi=2, width=4, context=128))
        self.front.step.return_value = "00000000"
        self.rear = Mock(stage=2, shape=dict(lo=2, hi=4, width=4, context=128))
        worker = StageWorker(self.rear, "sample-id", 4, 2, lease_seconds=300)
        self.peer = Mock()
        self.peer.call.side_effect = worker.handle
        self.enterContext(patch.object(split, "_sampled_model_id", return_value="sample-id"))
        self.make_peer = self.enterContext(patch.object(split, "Peer", return_value=self.peer))
        self.make_front = self.enterContext(patch.object(split, "NativeStage", return_value=self.front))
        self.enterContext(patch.object(split, "apply_modules", return_value={"path": "model.gguf", "engram_path": "engram.gguf"}))
        self.enterContext(patch.object(split, "default_expert_profile", return_value=None))

        @contextmanager
        def make_reference(*args):
            yield SimpleNamespace(manifest_path=Path("model.basalt"))

        self.reference = self.enterContext(patch.object(split, "open_model_reference", side_effect=make_reference))
        self.tok = Mock()
        self.tok.encode.side_effect = lambda text, **kwargs: [99] if text.startswith("<|") and len(text) < 20 else [1, 2]
        self.tok.decode.return_value = "split answer"
        self.enterContext(patch.object(split, "_load_basalt_tokenizer", return_value=self.tok))

    def test_settings_deny_any_untrusted_target_or_command(self):
        for host in ("all-hosts", "example.com", "127.0.0.1", "8.8.8.8", "100.64.10.5", "169.254.5.1", "::1"):
            with self.subTest(host=host), self.assertRaises(ValueError):
                split.NativeSplitSettings.parse({**_CONFIG, "host": host}, _SECRET)
        for extra in (dict(port=True), dict(context=0), dict(cut=1), dict(resident_budget_gib=float("inf")), dict(command=["run"])):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                split.NativeSplitSettings.parse({**_CONFIG, **extra}, _SECRET)
        with self.assertRaises(ValueError):
            split.NativeSplitSettings.parse(_CONFIG, "short")
        self.assertNotIn(_SECRET, repr(self.settings))

    def test_probe_waiting_worker_is_not_generation(self):
        result = self.manager.check()
        self.assertEqual(result, dict(rear_ready=True, model="Qwen test", front=[0, 2], rear=[2, 4], context=128,
                                      executed_layers=False, capabilities=split.split_capabilities()))
        self.make_peer.assert_called_once_with(("192.168.10.18", 19549), self.settings.key, timeout=5)
        self.peer.call.assert_called_once_with({"op": "describe"})
        self.peer.close.assert_called_once()
        self.make_front.assert_not_called()
        self.reference.assert_not_called()

    def test_generation_exercises_both_stages_and_releases_everything(self):
        # Two prompt steps, first output, second output, then EOS.
        self.rear.step.side_effect = [5, 6, 7, 99]
        result = self.manager.generate("hello", 3)
        self.assertTrue(result["executed_layers"])
        self.assertEqual(result["output_tokens"], 2)
        self.assertEqual(result["executed_steps"], 4)
        self.assertEqual(result["capabilities"]["decode"], "greedy")
        self.assertEqual(result["text"], "split answer")
        self.tok.decode.assert_called_once_with([6, 7])
        self.assertEqual(self.tok.encode.call_args_list[0].kwargs["plain"], [(17, 22)])
        self.assertEqual([call.args for call in self.front.step.call_args_list], [(0, 1), (1, 2), (2, 6), (3, 7)])
        self.assertEqual(self.rear.step.call_count, 4)
        self.assertEqual(self.peer.call.call_args.args[0]["op"], "release")
        self.front.reset.assert_called_once()
        self.rear.reset.assert_called_once()
        self.front.close.assert_called_once()
        self.peer.close.assert_called_once()
        self.assertIn("network-stage=1", self.make_front.call_args.args[0])

    def test_wrong_rear_identity_cannot_start_front_or_fall_back(self):
        self.peer.call.side_effect = None
        self.peer.call.return_value = dict(protocol=1, model="wrong", layers=4, lo=2, hi=4, cut=2, width=4, context=128)
        with self.assertRaisesRegex(StageError, "일치하지"):
            self.manager.generate("hello", 3)
        self.make_front.assert_not_called()
        self.reference.assert_not_called()
        self.session.load.assert_not_called()
        self.peer.close.assert_called_once()

    def test_step_failure_is_not_a_success(self):
        self.rear.step.side_effect = StageError("rear failed")
        with self.assertRaises(StageError):
            self.manager.generate("hello", 3)
        self.assertEqual(self.peer.call.call_args.args[0]["op"], "release")
        self.peer.close.assert_called_once()
        self.front.close.assert_called_once()
        self.session.load.assert_not_called()


class ManagerRouteTests(TestCase):
    def setUp(self):
        self.chat = SimpleNamespace(Handler=object, json_response=Mock())
        self.controller = Mock()
        self.controller.session.status.return_value = {}
        self.native = Mock(settings=SimpleNamespace(model="test model"))
        self.handler_type = make_unified_handler(self.chat, self.controller, self.native)
        self.token = self.request("GET", "/manager/api/state")[0]["native_split"]["token"]

    def request(self, method, path, *, client="127.0.0.1", host="127.0.0.1:8100", origin=None, token=None, body=b"{}"):
        h = self.handler_type.__new__(self.handler_type)
        h.client_address = (client, 11000)
        h.server = SimpleNamespace(server_port=8100)
        h.path = path
        h.command = method
        h.headers = Message()
        h.headers["Host"] = host
        h.headers["Content-Type"] = "application/json"
        h.headers["Content-Length"] = str(len(body))
        if origin is not None:
            h.headers["Origin"] = origin
        if token is not None:
            h.headers["X-Basalama-Native-Token"] = token
        h.rfile = BytesIO(body)
        self.assertTrue(h._handle_manager())
        call = self.chat.json_response.call_args
        return call.args[1], call.kwargs["status"]

    def test_readiness_token_hidden_from_remote_hosts(self):
        self.assertNotIn("native_split", self.request("GET", "/manager/api/state", client="192.168.0.6")[0])
        self.assertNotIn("native_split", self.request("GET", "/manager/api/state", host="rebind.example:8100")[0])
        self.native.check.assert_not_called()

    def test_side_effect_routes_require_loopback_origin_and_csrf(self):
        path = "/manager/api/native-split/check"
        for extra in (dict(), dict(origin="https://example.com", token=self.token),
                      dict(origin="http://127.0.0.1:8100", token="bad"),
                      dict(origin="http://127.0.0.1:8100", token=self.token, client="192.168.0.6")):
            with self.subTest(extra=extra):
                self.assertEqual(self.request("POST", path, **extra)[1], 403)
        self.native.check.assert_not_called()
        self.assertEqual(self.request("POST", path, origin="http://127.0.0.1:8100", token=self.token)[1], 200)
        self.native.check.assert_called_once()

    def test_connect_route_is_local_and_takes_no_target(self):
        path = "/manager/api/native-split/connect"
        args = dict(origin="http://127.0.0.1:8100", token=self.token)
        self.assertEqual(self.request("POST", path)[1], 403)
        self.assertEqual(self.request("POST", path, client="192.168.0.9", **args)[1], 403)
        self.assertEqual(self.request("POST", path, body=b'{"host":"192.168.0.2"}', **args)[1], 400)
        self.native.connect.assert_not_called()
        self.native.connect.return_value = {"status": "model_not_ready"}
        self.assertEqual(self.request("POST", path, **args), (self.native.connect.return_value, 200))
        self.native.connect.assert_called_once_with()
        self.native.check.assert_not_called()
        self.native.generate.assert_not_called()

    def test_generate_routes_only_text_and_token_limit(self):
        self.native.generate.return_value = {"executed_layers": True}
        path = "/manager/api/native-split/generate"
        args = dict(origin="http://127.0.0.1:8100", token=self.token)
        self.assertEqual(self.request("POST", path, body=b'{"host":"192.168.0.2"}', **args)[1], 400)
        self.native.generate.assert_not_called()
        result, status = self.request("POST", path, body=b'{"prompt":"hello","max_tokens":10}', **args)
        self.assertEqual(status, 200)
        self.assertTrue(result["executed_layers"])
        self.native.generate.assert_called_once_with("hello", 10)
