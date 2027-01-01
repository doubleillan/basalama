import json
import threading
import unittest
import urllib.error
import urllib.request
from unittest.mock import patch

from basalama import api_compat
from basalama.api_server import make_api_server


class _FakeCatalog:
    def get(self, model_id):
        if model_id == "qwen4_test":
            return {"id": "qwen4_test", "arch": "qwen4exp", "context_length": 131072}
        return None

    def refresh(self):
        return []

    def list_models(self):
        return [{"id": "qwen4_test", "arch": "qwen4exp", "context_length": 131072}]


class _FakeSession:
    def __init__(self):
        self.catalog = _FakeCatalog()
        self.state = None
        self._gen_lock = threading.Lock()
        self.calls = []

    def status(self):
        return {"loaded": False}

    def stream_chat(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        yield {"content": "ok"}
        yield {
            "done": True,
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }


class BasalamaApiContextTests(unittest.TestCase):
    def setUp(self):
        self.session = _FakeSession()
        self.server = make_api_server(self.session, host="127.0.0.1", port=0)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop)

    def _stop(self):
        self.server.shutdown()
        self.server.server_close()

    def _post(self, path, body):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_unauthenticated_port_accepts_basalama_context_and_random_seed(self):
        status, data = self._post("/v1/chat/completions", {
            "model": "qwen4_test",
            "messages": [{"role": "user", "content": "hi"}],
            "basalama_context": 32768,
            "seed": -1,
            "stream": False,
        })
        self.assertEqual(status, 200, data)
        self.assertEqual(len(self.session.calls), 1)
        _, kwargs = self.session.calls[0]
        self.assertEqual(kwargs["requested_context"], 32768)
        self.assertIsNone(kwargs["seed"])

    def test_invalid_basalama_context_rejected(self):
        for bad in (True, "32768", 32.5):
            status, _ = self._post("/v1/chat/completions", {
                "model": "qwen4_test",
                "messages": [{"role": "user", "content": "hi"}],
                "basalama_context": bad,
            })
            self.assertEqual(status, 400)

    def test_preset_stream_forwards_basalama_context_and_drops_negative_one_seed(self):
        captured = {}

        def fake_stream(controller, payload, check_cancel):
            captured.update(payload)
            yield {"content": "ok"}
            yield {
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 5,
                "eval_count": 2,
                "load_duration": 0,
                "prompt_eval_duration": 1000,
                "eval_duration": 1000,
            }

        cancel = threading.Event()
        with patch.object(api_compat.preset_chat, "stream", side_effect=fake_stream):
            events = list(api_compat.preset_stream(
                object(),
                {"messages": [{"role": "user", "content": "hi"}], "basalama_context": 49152, "seed": -1, "top_p": 0.9},
                "saved-preset/demo",
                2048,
                cancel,
            ))
        self.assertEqual(events[-1]["done"], True)
        self.assertEqual(captured["options"]["num_ctx"], 49152)
        self.assertEqual(captured["options"]["num_predict"], 2048)
        self.assertEqual(captured["options"]["top_p"], 0.9)
        self.assertNotIn("seed", captured["options"])


if __name__ == "__main__":
    unittest.main()
