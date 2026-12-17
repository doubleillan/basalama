"""Validate Basalama API requests and the real newline-delimited native wire encoding."""

from contextlib import nullcontext
import io
import json
import queue
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from basalama.api_server import make_api_server
from basalama import engine_session as native
from basalama.engine_session import BasalamaEngineSession


class StructuredOutputProtocolTest(unittest.TestCase):
    def setUp(self):
        self.session = BasalamaEngineSession(Mock(), Mock())
        self.session.state = SimpleNamespace(model_id="fixture", arch="qwen4exp", context=256)
        self.stdin = io.StringIO()
        self.session._proc = Mock(stdin=self.stdin)
        self.session._proc.poll.return_value = None
        self.session._messages = queue.Queue()
        self.session._tokenizer = Mock()
        self.session._tokenizer.encode.return_value = [8, 42]
        self.answer = '{"한 국":"<think>literal</think>"}'
        self.session._tokenizer.token_bytes.return_value = self.answer.encode()
        self.api = make_api_server(self.session, port=0)
        self.addCleanup(self.api.server_close)
        self.addCleanup(self.api.shutdown)
        threading.Thread(target=self.api.serve_forever, daemon=True).start()
        self.opener = build_opener(ProxyHandler({}))

    def post(self, path, body):
        return self.opener.open(Request(
            f"http://127.0.0.1:{self.api.server_port}{path}",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
        ), timeout=5)

    def chat(self, **kwargs):
        return self.post("/v1/chat/completions", dict(
            model="fixture", messages=[{"role": "user", "content": "test"}], **kwargs,
        ))

    def reply(self):
        self.session._messages.put("T 7")
        self.session._messages.put("DONE 1 2 2 3 stop")

    def test_schema_reaches_native_as_one_flag_and_reply_is_not_token_filtered(self):
        key = "한 국\nname"
        schema = {"type": "object", "properties": {key: {"const": "space tab\tnewline\n"}}}
        expected = {"kind": "json_schema", "schema": schema, "think": False}
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.reply()
                self.stdin.seek(0)
                self.stdin.truncate()
                with self.chat(stream=stream, response_format={
                    "type": "json_schema", "json_schema": {"schema": schema},
                }) as response:
                    payload = response.read().decode()
                commands = self.stdin.getvalue().splitlines()
                self.assertEqual(len(commands), 1)
                prefix, count, flag, ids = commands[0].split()
                self.assertEqual((prefix, count, ids), ("GEN", "253", "8,42"))
                self.assertEqual(json.loads(flag.removeprefix("grammar=")), expected)
                if stream:
                    delta = json.loads(payload.splitlines()[0][6:])["choices"][0]["delta"]
                    self.assertEqual(delta, {"content": self.answer})
                else:
                    msg = json.loads(payload)["choices"][0]["message"]
                    self.assertEqual(msg, {"role": "assistant", "content": self.answer})

    def test_json_object_reaches_native_and_text_does_not_use_grammar(self):
        for request, wire in (({"type": "json_object"}, {"kind": "json_object", "think": False}),
                              ({"type": "text"}, None)):
            self.reply()
            self.stdin.seek(0)
            self.stdin.truncate()
            with self.chat(response_format=request) as response:
                response.read()
            fields = self.stdin.getvalue().split()
            if wire is None:
                self.assertEqual(fields, ["GEN", "253", "8,42"])
            else:
                self.assertEqual(json.loads(fields[2].removeprefix("grammar=")), wire)

    def test_invalid_schema_and_structured_continue_fail_before_native_send(self):
        for args in [
            {"response_format": {"type": "json_schema"}},
            {"response_format": {"type": "invisible"}},
            {"response_format": {"type": "json_object"}, "continue_final_message": "reasoning_content"},
        ]:
            with self.assertRaises(HTTPError) as outcome:
                self.chat(stream=True, **args)
            self.assertEqual(outcome.exception.code, 400)
        self.assertEqual(self.stdin.getvalue(), "")

    def test_live_input_fails_without_stopping_and_pause_is_output_only(self):
        with self.assertRaises(HTTPError) as outcome:
            self.post("/v1/basalama/live-input", {"text": "extra"})
        self.assertEqual(outcome.exception.code, 501)
        with outcome.exception as response:
            self.assertFalse(json.load(response)["accepted"])
        self.assertEqual(self.stdin.getvalue(), "")
        with self.post("/v1/basalama/pause", {"paused": True}) as response:
            self.assertEqual(json.load(response), {"paused": True, "scope": "output", "inference_paused": False})


class DFlashSessionTest(unittest.TestCase):
    def setUp(self):
        catalog = Mock()
        self.model = {"id": "fixture", "arch": "qwen4exp", "path": "model"}
        catalog.get.return_value = self.model
        self.session = BasalamaEngineSession(Mock(default_engine_exe=Path(sys.executable)), catalog)
        self.session.pick_default_engram = Mock(return_value="engram")
        self.settings = {"draft-max": 4}
        self.session.saved_settings_getter = lambda _model: self.settings
        self.proc = Mock(stdout=["READY 128 stop"], stdin=io.StringIO())
        self.proc.poll.return_value = None
        self.ref = Mock(manifest_path=Path("manifest.basalt"), dflash2_mounted=True)
        self.enterContext(patch.object(native, "_load_basalt_tokenizer", return_value=Mock(special_tokens={}, ids={})))
        self.enterContext(patch.object(native, "default_expert_profile", return_value=None))
        self.popen = self.enterContext(patch.object(native.subprocess, "Popen", return_value=self.proc))
        self.loader = self.enterContext(patch.object(native, "open_model_reference", return_value=nullcontext(self.ref)))
        self.apply = self.enterContext(patch.object(native, "apply_modules", side_effect=lambda catalog, model, opts, **kw: {
            **model, "engram_path": opts["engram-module"], "mtp_path": opts["mtp-module"],
        }))

    def test_mount_and_explicit_drafter_flag(self):
        self.session.load("fixture", mtp="draft.gguf", spec_mode="dflash2")
        cmd = self.popen.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--drafter") + 1], "dflash2")
        self.assertEqual(cmd[cmd.index("--spec") + 1], "4")
        self.assertEqual(cmd[cmd.index("--grammar") + 1], "on")
        self.assertEqual(self.loader.call_args.args[0]["mtp_path"], "draft.gguf")
        self.assertEqual(self.session.spec_mode, "dflash")

    def test_inactive_module_does_not_mount_in_lookup_mode(self):
        self.session.load("fixture", mtp="draft.gguf", spec_mode="lookup")
        self.assertIsNone(self.loader.call_args.args[0]["mtp_path"])
        self.assertNotIn("--drafter", self.popen.call_args.args[0])

    def test_unmounted_failure_never_starts_native_subprocess(self):
        self.ref.dflash2_mounted = False
        with self.assertRaisesRegex(RuntimeError, "DFlash2"):
            self.session.load("fixture", mtp="draft.gguf", spec_mode="dflash")
        self.popen.assert_not_called()

    def test_rejects_missing_wrong_arch_small_window_and_external_mtp(self):
        with self.assertRaisesRegex(ValueError, "DFlash2"):
            self.session.load("fixture", spec_mode="dflash")
        self.model["arch"] = "gemma4"
        with self.assertRaisesRegex(ValueError, "Qwen4Exp"):
            self.session.load("fixture", mtp="draft.gguf", spec_mode="dflash")
        self.model["arch"] = "qwen4exp"
        self.settings["draft-max"] = 1
        with self.assertRaisesRegex(ValueError, "draft-max"):
            self.session.load("fixture", mtp="draft.gguf", spec_mode="dflash")
        with self.assertRaisesRegex(ValueError, "MTP"):
            self.session.load("fixture", mtp="draft.gguf", spec_mode="mtp")
        self.loader.assert_not_called()
        self.popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
