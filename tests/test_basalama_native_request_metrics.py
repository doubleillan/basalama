"""The native request/API/UI boundary, without a socket or child process."""

from io import BytesIO, StringIO
import json
from pathlib import Path
import queue
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from basalama import api_server
from basalama.engine_session import BasalamaEngineSession
from basalama.native_spec_metrics import DraftPositions
from basalama.native_thinking import local_thinking_wire

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app" / "chat"))
from api_providers import ProviderManager
from runtime_metrics import generation_metrics, openai_metrics
from thinking_controls import api_metadata
import unified_inference as unified


class NativeRequestMetricsTests(TestCase):
    def setUp(self):
        self.session = BasalamaEngineSession(Mock(), Mock())
        self.session.state = SimpleNamespace(model_id="fixture", arch="qwen4exp", context=256)
        self.stdin = StringIO()
        self.session._proc = Mock(stdin=self.stdin)
        self.session._proc.poll.return_value = None
        self.session._messages = queue.Queue()
        self.session._tokenizer = Mock()
        self.session._tokenizer.encode.return_value = [8, 42]
        self.session._tokenizer.token_bytes.return_value = b"answer"
        with patch.object(api_server, "ThreadingHTTPServer", side_effect=lambda addr, cls: SimpleNamespace(handler=cls)):
            self.handler_type = api_server.make_api_server(self.session).handler

    def call(self, **kw):
        h = self.handler_type.__new__(self.handler_type)
        h._send_json = Mock()
        h.send_response, h.send_header, h.end_headers = Mock(), Mock(), Mock()
        h.wfile = BytesIO()
        h._handle_chat_completions(dict(model="fixture", messages=[{"role": "user", "content": "hello"}], **kw))
        return h

    def offer(self):
        for frame in ("XSLOT 0 0 0 0 0 0 0 -", "T 5", "XSLOT 1 2 1 0 0 0 0 2/2",
                      "XSLOT 0 2 1 0 0 0 0 2/2,0/1", "DONE 1 2 2 3 stop 2 3 0 0 0 0 0 0.0 2 0 2"):
            self.session._messages.put(frame)

    def test_http_and_chat_metrics_from_real_frame_shapes(self):
        for stream in (False, True):
            self.offer()
            handler = self.call(stream=stream)
            if stream:
                payload = next(e for line in handler.wfile.getvalue().decode().splitlines() if line.startswith("data: {")
                               for e in (json.loads(line[6:]),) if "timings" in e)
            else:
                payload = handler._send_json.call_args.args[0]
            timing = payload["timings"]
            self.assertEqual(timing["draft_n_accepted"], 2)  # native may accept more than it emitted before EOS
            self.assertEqual(timing["draft_n_rejected"], 1)
            self.assertEqual(timing["draft_decode_windows"], 2)
            self.assertEqual(timing["draft_proposed_per_window"], 1.5)
            self.assertEqual(timing["draft_acc_per_pos"], [1.0, 0.0])
            shown = generation_metrics(openai_metrics(payload), completed=True)
            self.assertEqual(shown["draft_position_counts"], [{"accepted": 2, "offered": 2}, {"accepted": 0, "offered": 1}])
            self.assertEqual(shown["draft_metric_scope"], "aggregate")
            self.assertNotIn("draft_method", shown)

    def test_stale_or_malformed_position_tallies_do_not_attach(self):
        timings = dict(draft_n=4, draft_n_accepted=2, draft_verif_steps=2, predicted_n=3)
        for frames in (("XSLOT 0 2 3 0 0 0 0 2/2,0/2",),
                       ("XSLOT 0 0 0 0 0 0 0 -", "XSLOT 0 2 2 0 0 0 0 2/2,0/2"),
                       ("XSLOT 0 0 0 0 0 0 0 -", "XSLOT 0 2 3 0 0 0 0 2/2,0/1"),
                       ("XSLOT 0 0 0 0 0 0 0 -", "XSLOT 0 2 3 0 0 0 0 2/2/1")):
            with self.subTest(frames=frames):
                tally = DraftPositions()
                for frame in frames:
                    tally.feed(frame)
                final = timings.copy()
                tally.update(final)
                self.assertEqual(final["draft_n_rejected"], 2)
                self.assertNotIn("draft_acc_per_pos", final)

    def test_native_stat_cap_explicitly_keeps_only_measured_positions(self):
        tally = DraftPositions()
        tally.feed("XSLOT 0 0 0 0 0 0 0 -")
        tally.feed("XSLOT 0 1 19 0 0 0 0 " + ",".join(["1/1"] * 16))
        final = dict(draft_n=18, draft_n_accepted=18, draft_verif_steps=1, predicted_n=19)
        tally.update(final)
        self.assertEqual(len(final["draft_position_counts"]), 16)
        self.assertTrue(final["draft_positions_truncated"])

    def test_unenforced_reasoning_controls_fail_before_gen_or_sse(self):
        for value in ({"reasoning_effort": 128}, {"reasoning_effort": "high"}, {"thinking_budget_tokens": 128},
                      {"thinking": {"budget_tokens": 128}}, {"think": False, "enable_thinking": True}):
            h = self.call(stream=True, **value)
            self.assertEqual(h._send_json.call_args.args[1], 400)
            h.send_response.assert_not_called()
        self.assertEqual(self.stdin.getvalue(), "")

    def test_qwen_and_gemma_off_use_actual_prompts(self):
        self.offer()
        h = self.call(enable_thinking=False)
        self.assertEqual(len(h._send_json.call_args.args), 1)
        self.assertTrue(self.session._tokenizer.encode.call_args.args[0].endswith("<think>\n\n</think>\n\n"))
        self.assertIs(local_thinking_wire({"reasoning_effort": "default"}), None)
        self.session.state.arch = "gemma4"
        self.offer()
        h = self.call(enable_thinking=False)
        self.assertEqual(len(h._send_json.call_args.args), 1)
        self.assertTrue(self.session._tokenizer.encode.call_args.args[0].endswith("<|channel>thought\n<channel|>"))
        self.assertEqual(len(self.stdin.getvalue().splitlines()), 2)

    def test_external_provider_numeric_when_explicitly_declared_not_inferred(self):
        provider = ProviderManager("unused.json")
        caps = api_metadata({"reasoning_effort": {"numeric_range": {"min": 32, "max": 100, "initial": 64}}})
        row = {"type": "openai", "baseUrl": "https://test.invalid/v1", "modelThinking": {"model": caps}}
        with patch.object(provider, "route", return_value=(row, "model")), patch.object(provider, "headers", return_value={}), patch("api_providers.protocol_for", return_value="chat"):
            _, _, _, wire = provider.build_request({"model": "api/v/model", "thinking_selection": "effort:52"})
            self.assertEqual(wire["reasoning_effort"], 52)
            with self.assertRaises(ValueError):
                provider.build_request({"model": "api/v/model", "thinking_selection": "effort:101"})

    def test_native_gui_advertises_only_implemented_control_and_preserves_bool_wire(self):
        local = Mock()
        local.return_value.nodes.resolve_model.side_effect = lambda _, model: model
        models = {"qwen": {"arch": "qwen35moe"}, "gemma": {"arch": "gemma4"}}
        registry = unified.UnifiedThinkingRegistry(local, Mock(), Mock())
        app = SimpleNamespace(catalog=SimpleNamespace(get=models.get))
        with patch.object(unified, "controller", return_value=app):
            for model, expected in (("qwen", ["default", "on", "off"]), ("gemma", ["default", "on", "off"]), ("unknown", ["default"])):
                info = registry._discover("illama/" + model)
                self.assertEqual([c["id"] for c in info["choices"]], expected)
                self.assertNotIn("numeric_range", info)
        wire = unified.UnifiedTransport.wire(None, {"model": "illama/qwen", "messages": [], "think": True})
        self.assertIs(wire["think"], True)
        self.assertNotIn("reasoning_effort", wire)
