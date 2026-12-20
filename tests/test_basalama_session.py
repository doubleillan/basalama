"""Exercise the session and HTTP protocol with an isolated CPU worker."""

from contextlib import nullcontext
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request, build_opener, ProxyHandler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from basalama.api_server import make_api_server
from basalama import engine_session as engine


class SessionChatTest(unittest.TestCase):
    def setUp(self):
        self.config = Mock(default_engine_exe=Path(sys.executable))
        catalog = Mock()
        catalog.get.side_effect = lambda name: {"id": name, "arch": name, "path": "fixture"}
        self.s = engine.BasalamaEngineSession(self.config, catalog)
        self.addCleanup(self.s.unload)
        self.tok = Mock(special_tokens={}, ids={})
        self.tok.encode.return_value = [42]
        self.tok.token_bytes.return_value = b"answer"
        self.ref = Mock(manifest_path=Path("fixture"))
        self.enterContext(patch.object(engine, "apply_modules", side_effect=lambda _, m, *a, **kw: m))
        self.enterContext(patch.object(engine, "_load_basalt_tokenizer", return_value=self.tok))
        self.loader = self.enterContext(patch.object(engine, "open_model_reference", return_value=nullcontext(self.ref)))
        self.real_popen = subprocess.Popen
        self.popen = self.enterContext(patch.object(engine.subprocess, "Popen", side_effect=self.spawn))
        self.workers = []

    def spawn(self, cmd, **kw):
        code = """import sys
print('READY 128 stop')
for line in sys.stdin:
    if line.startswith('QUIT'):
        break
    if line.startswith('GEN ') and line.strip().endswith(' 42'):
        print('T 7')
        print('DONE 1 1 2 3 stop 1 2 1 17 20 3 0 0.0 0 0 1')
"""
        p = self.real_popen([sys.executable, "-u", "-c", code], **kw)
        self.workers.append(p)
        return p

    def test_http_first_turn_followup_and_switch(self):
        srv = make_api_server(self.s, "127.0.0.1", 0)
        base = f"http://127.0.0.1:{srv.server_port}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        opener = build_opener(ProxyHandler({}))
        for arch, stream in [("gemma4", False), ("gemma4", True), ("qwen35", True)]:
            body = dict(model=arch, stream=stream, messages=[dict(role="user", content="hello")])
            request = Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                              headers={"Content-Type": "application/json"})
            with opener.open(request, timeout=8) as response:
                result = response.read().decode()
            if stream:
                self.assertIn("[DONE]", result)
                self.assertIn("answer", result)
                self.assertNotIn('"error"', result)
                timings = next(e["timings"] for line in result.splitlines() if line.startswith("data: {")
                               for e in (json.loads(line[6:]),) if "timings" in e)
            else:
                reply = json.loads(result)
                self.assertEqual(reply["choices"][0]["message"]["content"], "answer")
                timings = reply["timings"]
            self.assertEqual({k: timings[k] for k in ("cache_n", "prompt_n", "predicted_ms", "draft_n", "draft_n_accepted", "draft_verif_steps")},
                             dict(cache_n=1, prompt_n=0, predicted_ms=3.0, draft_n=2, draft_n_accepted=1, draft_verif_steps=1))
            prompt = self.tok.encode.call_args.args[0]
            self.assertIn("<|turn>user" if arch == "gemma4" else "<|im_start|>user", prompt)
            self.assertEqual(self.s.status()["arch"], arch)
        self.assertEqual(len(self.workers), 2)
        self.assertFalse(self.s.unload()["loaded"])
        self.assertTrue(all(w.poll() is not None for w in self.workers))

    def test_done_timings_without_drafting_or_old_optional_fields(self):
        empty = {}
        engine._apply_done_timings("DONE 20 50 250 400 stop".split(), empty)
        self.assertEqual(empty["predicted_per_second"], 50)
        self.assertEqual(empty["prompt_per_second"], 200)
        self.assertNotIn("draft_n", empty)
        engine._apply_done_timings("DONE 20 50 inf 400 stop".split(), empty)
        self.assertEqual(empty["prompt_ms"], 250)

    def test_load_reuses_only_identical_execution_settings(self):
        saved = {"batch": 128, "threads": 8, "draft": True, "draft-max": 4}
        self.s.saved_settings_getter = lambda _model: saved
        self.s.load("qwen4exp", engram="fixture-ple")
        self.s.load("qwen4exp", engram="fixture-ple")
        self.assertEqual(len(self.workers), 1)
        saved.update(batch=256, threads=6, **{"draft-max": 5})
        self.s.load("qwen4exp", engram="fixture-ple")
        self.assertEqual(len(self.workers), 2)
        self.assertIsNotNone(self.workers[0].poll())
        cmd = self.popen.call_args.args[0]
        self.assertEqual([cmd[cmd.index(flag) + 1] for flag in ("--prefill", "--pool-workers", "--spec")], ["256", "6", "5"])

    def test_auto_prefill_preserves_worker_limit(self):
        self.s.saved_settings_getter = lambda _: {"batch-auto": True, "threads": 6}
        self.s.load("qwen4exp", engram="fixture-ple")
        cmd = self.popen.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--prefill") + 1], "auto")
        self.assertEqual(cmd[cmd.index("--pool-workers") + 1], "6")

    def test_expert_prediction_is_opt_in_and_reloads_only_supported_engine(self):
        saved = {}
        self.s.saved_settings_getter = lambda _model: saved
        self.s.load("qwen4exp", engram="fixture-ple")
        self.assertNotIn("expert-prediction=1", self.popen.call_args.args[0])
        saved["expert-prediction"] = True
        self.s.load("qwen4exp", engram="fixture-ple")
        cmd = self.popen.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--exp") + 1], "expert-prediction=1")
        self.s.load("qwen4exp", engram="fixture-ple")
        self.assertEqual(len(self.workers), 2)
        saved["expert-prediction"] = False
        self.s.load("qwen4exp", engram="fixture-ple")
        self.assertNotIn("expert-prediction=1", self.popen.call_args.args[0])
        self.assertEqual(len(self.workers), 3)
        saved["expert-prediction"] = True
        self.s.load("gemma4")
        self.assertNotIn("expert-prediction=1", self.popen.call_args.args[0])

    def test_status_during_reference_conversion(self):
        entered, release = threading.Event(), threading.Event()
        def hold(*args):
            entered.set()
            release.wait(4)
            return nullcontext(self.ref)
        self.loader.side_effect = hold
        t = threading.Thread(target=self.s.load, args=("gemma4",))
        t.start()
        try:
            self.assertTrue(entered.wait(2))
            st = self.s.status()
            self.assertEqual(st["phase"], "loading")
            self.assertIn("변환", st["load_step"])
        finally:
            release.set()
            t.join(6)
        self.assertTrue(self.s.status()["loaded"])

    def test_timeout_reaps_child_and_reports_reason(self):
        with patch.object(queue.Queue, "get", side_effect=queue.Empty):
            with self.assertRaisesRegex(RuntimeError, "180초"):
                self.s.load("gemma4")
        self.assertIsNotNone(self.workers[0].poll())
        self.assertIn("READY", self.s.status()["error"])
        self.assertIsNone(self.s.state)

    def test_eof_includes_kv_reason(self):
        def fail(cmd, **kw):
            return self.real_popen([sys.executable, "-c",
                "print('basalt: error: gemma4: the KV pool is too small')"], **kw)
        self.popen.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "FP8"):
            self.s.load("gemma4", context=262144)
        self.assertIn("262144", self.s.last_error)
        self.assertIn("KV pool", self.s.last_error)

    def test_request_error_is_separate_from_engine_status(self):
        self.s.load("gemma4")
        self.tok.encode.side_effect = ValueError("bad input")
        with self.assertRaisesRegex(ValueError, "bad input"):
            list(self.s.stream_chat([{"role": "user", "content": "hello"}]))
        self.assertEqual(self.s.status()["phase"], "ready")
        self.assertEqual(self.s.status()["request_error"], "bad input")
