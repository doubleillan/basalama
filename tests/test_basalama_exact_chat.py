"""The exact GUI boundary and direct session handoff, using no sockets or children."""

import copy
import io
import json
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import basalama_app  # installs the Chat module search path
import illama_chat as chat
import unified_inference as unified
from basalama.engine_session import BasalamaEngineSession
from chat_generation import GenerationStore
from exact_chat import TAB_HEADER


class ExactChatTests(TestCase):
    model = "illama/fixture"
    owner = "a" * 64
    other = "b" * 64
    private = "internal-native-checkpoint-never-serialized"
    prompt = {"role": "user", "content": "hello"}

    def setUp(self):
        self.engine = SimpleNamespace(
            stream_chat=Mock(), state=SimpleNamespace(arch="qwen4exp"),
            exact_capture_supported=Mock(return_value=True), exact_resume_available=Mock(return_value=True),
            literal_live_input_state=Mock(return_value={"available": False, "job": None, "last": None}),
            submit_literal_live_input=Mock())
        app = SimpleNamespace(session=self.engine)
        self.local = unified.UnifiedLocalInference.__new__(unified.UnifiedLocalInference)
        self.local._active_guard = threading.Lock()
        self.local.active = 0
        self.local.nodes = SimpleNamespace(
            ensure_model=Mock(return_value={"reused": True}), report=Mock(), resolve_model=lambda node, model: model)
        self.local.provider = unified.UnifiedTransport(Mock(side_effect=AssertionError("fallback")))
        self.local.provider.stream = Mock(side_effect=AssertionError("HTTP fallback"))
        self.records = {"left": {"id": "left", "model": self.model, "messages": [self.prompt], "settings": {}},
                        "right": {"id": "right", "model": self.model, "messages": [self.prompt], "settings": {}}}
        self.store = GenerationStore(self.records.get, self.save, chat.execute_chat_generation, legacy_live_input=False)
        for obj, name, val in ((chat, "local_inference", lambda: self.local), (chat, "CHAT_GENERATIONS", self.store),
                               (chat, "get_chat", self.records.get),
                               (chat, "create_chat", Mock(side_effect=AssertionError("fixture chat not found"))),
                               (chat, "UNIFIED_CONTROLLER", app), (unified, "controller", lambda: app),
                               (unified, "reservation", lambda *_: nullcontext())):
            p = patch.object(obj, name, val, create=True)
            p.start()
            self.addCleanup(p.stop)
        worker = patch("chat_generation.threading.Thread")
        worker.start()
        self.addCleanup(worker.stop)

    def save(self, snapshot, request):
        assert self.private not in json.dumps(snapshot)
        assert self.private not in json.dumps(request)
        self.records[snapshot["chat_id"]] = copy.deepcopy(snapshot["chat"])

    def route(self, path, body, *, owner=None, client="127.0.0.1", host="localhost:8100", origin="http://localhost:8100"):
        handler = chat.Handler.__new__(chat.Handler)
        handler.command = "POST"
        handler.path = path
        handler.server = SimpleNamespace(server_port=8100)
        handler.client_address = (client, 40101)
        payload = json.dumps(body).encode()
        handler.headers = {"Host": host, "Content-Type": "application/json", "Content-Length": str(len(payload))}
        if origin is not None:
            handler.headers["Origin"] = origin
        if owner is not None:
            handler.headers[TAB_HEADER] = owner
        handler.rfile = io.BytesIO(payload)
        handler.wfile = io.BytesIO()
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()
        handler.local_runtime_request = lambda: False
        handler.api_settings_request = lambda: False
        handler.do_POST()
        response = json.loads(handler.wfile.getvalue())
        self.assertNotIn(self.private, json.dumps(response))
        if path.startswith(("/api/chat/exact", "/api/chat/live-input")):
            handler.send_header.assert_any_call("Cache-Control", "no-store")
        return handler.send_response.call_args.args[0], response

    def native_stop(self, *, stop_owner=None, actual_checkpoint=True):
        s, view = self.route("/chat", {"chat_id": "left", "request_id": "first", "model": self.model,
            "messages": [self.prompt], "stream": True, "background": True, "math_tools": False,
            "system_prompt": "system", "output_ctx": 256, "think": None, "sampling": {"temperature": 0}}, owner=self.owner)
        self.assertEqual(s, 202, view)
        job = self.store.current("left")
        selector = {"chat_id": "left", "generation_id": job.id, "request_id": job.request_id, "model": self.model}

        def interrupted(messages, **kw):
            self.assertEqual(messages, [{"role": "system", "content": "system"}, self.prompt])
            self.assertTrue(kw["_capture_exact"])
            self.assertEqual(kw["temperature"], 0)
            yield {"reasoning": "생각 ", "content": "contin"}
            res, _ = self.route("/chat_cancel", {k:selector[k] for k in ("chat_id", "generation_id", "request_id")},
                                owner=stop_owner)
            self.assertEqual(res, 200)
            self.assertTrue(kw["cancel_event"].is_set())
            # A token already committed by the real engine can arrive after the UI clicked Stop.
            yield {"reasoning": "중…", "content": "u"}
            yield {"done": True, "finish_reason": "cancelled",
                   **({"exact_continue": self.private} if actual_checkpoint else {})}
        self.engine.stream_chat.side_effect = interrupted
        self.store._run(job)
        self.assertEqual(job.state, "cancelled", job.error)
        self.assertEqual(self.records["left"]["messages"][-1]["content"], "continu")
        self.assertNotIn(self.private, json.dumps(list(job.stream())))
        return selector

    def test_exact_browser_binding_and_ticket_consumption_append_without_separator(self):
        selector = self.native_stop(stop_owner=self.owner)
        path = "/api/chat/exact-status"
        self.assertEqual(self.route(path, selector, owner=self.other), (200, {}))
        self.assertEqual(self.route(path, {**selector, "chat_id": "right"}, owner=self.owner), (200, {}))
        self.assertEqual(self.route(path, {**selector, "request_id": "another"}, owner=self.owner), (200, {}))
        self.assertEqual(self.route(path, {**selector, "model": "illama/other"}, owner=self.owner), (200, {}))
        status, ready = self.route(path, selector, owner=self.owner)
        self.assertEqual(status, 200)
        body = {**selector, "handle": ready["handle"]}
        consume = "/api/chat/exact-continue"
        self.assertEqual(self.route(consume, body, owner=self.other)[0], 409)
        self.assertEqual(self.route(consume, {**body, "messages":[self.prompt]}, owner=self.owner)[0], 400)
        self.assertEqual(self.route(consume, body, owner=self.owner)[0], 202)
        self.assertEqual(self.route(consume, body, owner=self.owner)[0], 409)
        self.local.nodes.ensure_model.reset_mock()
        def resumed(messages, **kw):
            self.assertEqual(messages, [])
            self.assertEqual(kw["_exact_continue"], self.private)
            self.assertEqual(kw["model_id"], "fixture")
            self.assertEqual(kw["temperature"], 0)
            yield {"content": "ation", "reasoning": " 계속"}
            yield {"done": True, "finish_reason": "stop"}
        self.engine.stream_chat.side_effect = resumed
        job = self.store.current("left")
        self.store._run(job)
        self.assertEqual(job.state, "completed")
        self.assertEqual(self.records["left"]["messages"][-1]["content"], "continuation")
        self.assertEqual(self.records["left"]["messages"][-1]["thinking"], "생각 중… 계속")
        self.local.nodes.ensure_model.assert_not_called()
        self.local.provider.stream.assert_not_called()

    def test_host_origin_nonlocal_never_receive_ticket(self):
        selector = self.native_stop(stop_owner=self.owner)
        for kwargs in ({"client":"192.168.1.22"}, {"host":"site.example"}, {"origin":"http://127.0.0.1:8100"},
                       {"origin":"http://elsewhere.test"}, {"origin":None}):
            with self.subTest(**kwargs):
                self.assertEqual(self.route("/api/chat/exact-status", selector, owner=self.owner, **kwargs)[0], 403)

    def test_legacy_or_other_tab_stop_does_not_issue_ticket(self):
        selector = self.native_stop(stop_owner=self.other)
        self.assertEqual(self.route("/api/chat/exact-status", selector, owner=self.owner), (200, {}))

    def test_native_refusal_or_stale_prompt_does_not_offer_resume(self):
        selector = self.native_stop(stop_owner=self.owner)
        status = "/api/chat/exact-status"
        self.engine.exact_resume_available.return_value = False
        self.assertEqual(self.route(status, selector, owner=self.owner), (200, {}))
        self.engine.exact_resume_available.return_value = True
        self.records["left"]["messages"][0] = {"role":"user","content":"changed"}
        self.assertEqual(self.route(status, selector, owner=self.owner), (200, {}))

    def test_no_ticket_without_native_stop_frame(self):
        selector = self.native_stop(stop_owner=self.owner, actual_checkpoint=False)
        self.assertEqual(self.route("/api/chat/exact-status", selector, owner=self.owner), (200, {}))

    def test_engine_rejecting_after_admission_never_completes_or_replays(self):
        selector = self.native_stop(stop_owner=self.owner)
        _, status = self.route("/api/chat/exact-status", selector, owner=self.owner)
        self.assertEqual(self.route("/api/chat/exact-continue", {**selector, **status}, owner=self.owner)[0], 202)
        def reject(*args, **kwargs):
            raise ValueError("Exact continuation no longer matches the resident model or request.")
        self.engine.stream_chat.side_effect = reject
        self.store._run(self.store.current("left"))
        self.assertEqual(self.store.current("left").state, "failed")
        self.assertEqual(self.records["left"]["messages"][-1]["content"], "continu")
        self.local.provider.stream.assert_not_called()

    def test_real_session_readiness_requires_same_live_process_and_signature(self):
        s = BasalamaEngineSession(SimpleNamespace(default_engine_exe=None), Mock())
        process = SimpleNamespace(poll=Mock(return_value=None))
        s._proc = process
        s._native_exact_continue = True
        s.spec_mode = "off"
        s.phase = "ready"
        s.state = SimpleNamespace(model_id="fixture", execution_signature=("original",))
        s._exact_record = SimpleNamespace(handle=self.private, model_id="fixture", process=process,
                                          signature=s.state.execution_signature)
        self.assertTrue(s.exact_capture_supported("fixture"))
        self.assertTrue(s.exact_resume_available("fixture", self.private))
        self.assertFalse(s.exact_resume_available("old", self.private))
        self.assertFalse(s.exact_resume_available("fixture", "other-ticket"))
        s.state.execution_signature = ("new",)
        self.assertFalse(s.exact_resume_available("fixture", self.private))
        s.state.execution_signature = ("original",)
        s.spec_mode = "mtp"
        self.assertFalse(s.exact_capture_supported("fixture"))
        self.assertFalse(s.exact_resume_available("fixture", self.private))
        s.spec_mode = "off"
        process.poll.return_value = 0
        self.assertFalse(s.exact_resume_available("fixture", self.private))

    def start_literal_fixture(self):
        data={"chat_id": "left", "request_id": "first", "model": self.model, "messages": [self.prompt],
              "background": True, "math_tools": False, "think": None, "sampling": {"temperature": 0}}
        s, view = self.route("/chat", data, owner=self.owner)
        self.assertEqual(s, 202, view)
        job = self.store.current("left")
        self.assertFalse(view["generation"]["live_input_open"])
        return job, {"chat_id": "left", "generation_id": job.id, "request_id": job.request_id, "model": self.model}

    def test_live_input_requires_current_native_job_and_verifies_commit_before_applied(self):
        status, post = "/api/chat/live-input-status", "/api/chat/live-input"
        job, selector = self.start_literal_fixture()
        raw = " \n/강제 <think> 그대로 넣어줘  "
        request = {**selector,"input_id":"e"*32,"text":raw}
        engine_ack = {"job":77,"edit":91,"state":"submitted","tokens":8}
        self.engine.submit_literal_live_input.return_value = engine_ack
        native_ready = {"job":77,"available":True,"last":None}
        def direct(_messages, **kw):
            self.assertTrue(kw["_literal_live_input"])
            self.assertTrue(kw["_capture_exact"])
            self.engine.literal_live_input_state.return_value = native_ready
            # Merely choosing the model and getting ready is not a browser job binding.
            self.assertEqual(self.route(status, selector, owner=self.owner), (200, {"available":False, "last":None}))
            yield {"reasoning":"already running"}
            self.assertEqual(self.route(status, selector, owner=self.other), (200, {"available":False, "last":None}))
            self.assertEqual(self.route(status, selector, owner=self.owner), (200, {"available":True, "last":None}))
            self.assertEqual(self.route(post, request, owner=self.owner, origin="http://example.test")[0], 403)
            self.assertEqual(self.route(post, request, owner=self.other)[0], 409)
            self.assertEqual(self.route(post, {**request,"request_id":"wrong"}, owner=self.owner)[0], 409)
            self.engine.literal_live_input_state.return_value = {**native_ready,"job":78}
            self.assertEqual(self.route(post, request, owner=self.owner)[0], 409)
            self.engine.submit_literal_live_input.assert_not_called()
            self.engine.literal_live_input_state.return_value = native_ready
            _, queued = self.route(post, request, owner=self.owner)
            self.assertEqual(queued, {"receipt":{"id":"e"*32, "state":"queued","total":8}})
            self.engine.submit_literal_live_input.assert_called_once_with(77, raw)
            # A receipt from another native edit cannot become an application.
            wrong = {**engine_ack, "state":"applied", "committed":8, "edit":92}
            self.engine.literal_live_input_state.return_value = {**native_ready, "available":False, "last":wrong}
            _, polling = self.route(status, selector, owner=self.owner)
            self.assertEqual(polling["last"]["state"], "queued")
            self.assertEqual(self.route(post, request, owner=self.owner)[1], queued)
            self.assertEqual(self.route(post, {**request,"text":"different"}, owner=self.owner)[0], 409)
            self.engine.submit_literal_live_input.assert_called_once()
            receipt = {**engine_ack, "state":"applied", "committed":8}
            self.engine.literal_live_input_state.return_value = {"job":None,"available":False,"last":receipt}
            yield {"content":"new response"}
            yield {"done":True,"finish_reason":"stop"}
        self.engine.stream_chat.side_effect = direct
        self.store._run(job)
        self.assertEqual(job.state, "completed", job.error)
        self.engine.literal_live_input_state.return_value = native_ready  # A later request replaced the engine snapshot.
        _, confirmed = self.route(status, selector, owner=self.owner)
        self.assertEqual(confirmed, {"available":False,"last":{"id":"e"*32,"state":"applied","total":8,"committed":8}})
        self.assertNotIn("그대로 넣어줘", json.dumps(self.records, ensure_ascii=False))
        self.assertNotIn("그대로 넣어줘", json.dumps(list(job.stream()), ensure_ascii=False))

    def test_native_partial_rejected_and_missing_receipts_are_not_applied(self):
        for state, committed in (("interrupted",3),("rejected",0),("unconfirmed",None)):
            with self.subTest(state=state):
                job, selector = self.start_literal_fixture()
                post, status = "/api/chat/live-input", "/api/chat/live-input-status"
                request = {**selector,"input_id":"f"*32,"text":"literal"}
                engine_ready = {"job":77,"available":True,"last":None}
                ack = {"job":77,"edit":91,"state":"submitted","tokens":8}
                self.engine.submit_literal_live_input.return_value = ack
                def direct(_messages, **kwargs):
                    self.engine.literal_live_input_state.return_value = engine_ready
                    yield {"reasoning":"running"}
                    self.assertEqual(self.route(post, request, owner=self.owner)[0], 202)
                    last = {**ack,"state":state,"committed":committed} if committed is not None else None
                    self.engine.literal_live_input_state.return_value = {"job":None,"available":False,"last":last}
                    yield {"done":True,"finish_reason":"stop"}
                self.engine.stream_chat.side_effect = direct
                self.store._run(job)
                self.assertEqual(job.state,"completed",job.error)
                _, body = self.route(status, selector, owner=self.owner)
                self.assertEqual(body["last"]["state"],state)
                self.assertEqual(body["last"].get("committed"),committed)
                # Reinitialize in-memory generation (the fixture request ID is intentionally fixed).
                self.store.by_chat.clear()
                self.store.by_id.clear()

    def test_live_forms_decline_legacy_annotation_and_never_send_bad_text(self):
        job, selector = self.start_literal_fixture()
        post = "/api/chat/live-input"
        for text in (" ", "가"*1400, "\ud800"):
            self.assertEqual(self.route(post, {**selector,"input_id":"e"*32,"text":text}, owner=self.owner)[0], 400)
        self.assertEqual(self.route("/chat_input", {"chat_id":"left","text":"test"}, owner=self.owner)[0], 501)
        self.engine.submit_literal_live_input.assert_not_called()
