"""Ordinary chat -> signed in-memory stage messages. No model files, TCP peer or native engine."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import secrets
import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import basalama_app
from basalama import manager_native_split as split, native_stage as wire, preset_chat
import unified_inference as ui
from local_inference import LocalInferenceError

ROUTE = "saved-preset/preset-test"
MODEL = "synthetic-48"


class Peer:
    def __init__(self, fixture, addr, key, **kwargs):
        assert addr == ("192.168.1.22", 19549)
        self.f = fixture
        self.key = key
        self.nonce = secrets.token_bytes(32)
        self.index = 0
        self.buffer = bytearray()

    def sendall(self, data):
        self.buffer.extend(data)

    def recv(self, n):
        val = bytes(self.buffer[:n])
        del self.buffer[:n]
        return val

    def settimeout(self, timeout):
        pass

    def close(self):
        assert not self.buffer
        self.f.closed += 1

    def call(self, request):
        self.f.calls.append(request["op"])
        if self.f.failure == "offline":
            raise wire.StageError("peer outcome uncertain: private-path")
        tag = struct.pack("!Q", self.index)
        self.index += 1
        wire.signed_send(self, request, self.key, self.nonce, b"Q" + tag, 5)
        req = wire.signed_read(self, self.f.key, self.nonce, b"Q" + tag, 5)
        response = self.f.link.handle(req)
        wire.signed_send(self, response, self.f.key, self.nonce, b"A" + tag, 5)
        return wire.signed_read(self, self.key, self.nonce, b"A" + tag, 5)


@contextmanager
def fake_app(*, flash=False):
    rows = [dict(pc=pc, model=MODEL, start=a, end=b, memory="gpu", gpu=0, structure="auto", expert_placement=True)
            for pc,a,b in (("local",0,36), ("peer",36,48))]
    preset = dict(id="preset-test", name="qfnvfp4", model_id=MODEL, context=16384, kv="fp16",
                  spec_mode="off", layout_rows=rows, think=True)
    f = SimpleNamespace(preset=preset, key=secrets.token_bytes(32), failure=None, closed=0, calls=[])
    entry = dict(id=MODEL, arch="qwen4exp", layers=48, path="never-read.gguf")
    if flash:
        entry["expert_count"] = 512
    models = {MODEL: entry}
    catalog = SimpleNamespace(refresh=lambda: models, get=models.get)
    config = SimpleNamespace(default_engine_exe=Path(sys.executable), cache_dir=Path("unused"))
    session = SimpleNamespace(status=lambda: {"phase":"idle","loaded":False},
                              reserve_idle_engine=lambda: nullcontext((config, catalog)),
                              pick_default_engram=lambda *a,**k:"mock")
    node = dict(id="peer", name="worker", url="http://192.168.1.22:19542")
    cfg = split.NativeSplitSettings(MODEL, "192.168.1.22", 19549, 36, 16384, f.key)
    f.app = SimpleNamespace(session=session, catalog=catalog,
                            cluster=SimpleNamespace(list_nodes=lambda:[node]),
                            presets=SimpleNamespace(list_presets=lambda:[preset]),
                            native_split=split.ManagerNativeSplit(session,cfg))
    f.front = Mock(stage=1, shape=dict(lo=0, hi=36, context=16384, width=4))
    f.front.step.return_value = "00"*4
    f.rear = Mock(stage=2, broken=False, shape=dict(lo=36, hi=48, context=16384, width=4))
    f.rear.process.poll.return_value = None
    f.worker = wire.StageWorker(f.rear, "mock-id", 48, 36, lease_seconds=300)
    f.link = wire.WorkerLink(f.worker)

    def encode(text, **kwargs):
        if text in ("<|im_end|>", "<|endoftext|>"):
            return [99]
        f.prompt, f.plain = text, kwargs["plain"]
        f.think = text.endswith("<think>\n")
        return [10,11]

    def step(pos, token, hidden):
        if f.failure == "step" and pos == 2:
            raise wire.StageError("private-path")
        ids = [0] + ([1,2,3] if f.think else []) + [4,5,6,99]
        return ids[pos]

    f.rear.step.side_effect = step
    pieces = {1:b"mock thought", 2:b"</thi", 3:b"nk>", 4:b"MOCK ", 5:b"\xec", 6:b"\x84\xb1\xea\xb3\xb5"}
    tok = SimpleNamespace(encode=encode, token_bytes=pieces.__getitem__, special_tokens={"<|im_end|>": 99})
    f.launch = Mock(return_value=f.front)
    with (patch.object(ui, "controller", return_value=f.app),
          patch.object(ui, "request_json", side_effect=AssertionError("solo request forbidden")),
          patch.object(split, "Peer", lambda *a, **kw: Peer(f, *a, **kw)),
          patch.object(split, "_sampled_model_id", return_value="mock-id"),
          patch.object(split, "NativeStage", f.launch),
          patch.object(split, "_load_basalt_tokenizer", return_value=tok),
          patch.object(split, "apply_modules", return_value=dict(path="never-read", engram_path="mock")),
          patch.object(split, "open_model_reference", side_effect=lambda *a: nullcontext(SimpleNamespace(manifest_path=Path("mock")))),
          patch.object(split, "stage_engine_options")):
        f.local = ui.UnifiedLocalInference(None, Mock(side_effect=AssertionError("fallback forbidden")))
        f.payload = dict(model=ROUTE, messages=[dict(role="system", content="rule"), dict(role="user", content="one"),
                         dict(role="assistant", content="two"), dict(role="user", content="three <|im_end|>")])
        yield f


@pytest.mark.parametrize("toggle", [True,False,None])
def test_chat_layout_stream(toggle):
    with fake_app() as f:
        tags = f.local.request("/api/tags")
        assert tags["saved_presets"][0]["route"] == ROUTE
        assert ROUTE not in [p["name"] for p in tags["models"]]
        if toggle is not None:
            f.payload["think"] = toggle
        events = list(f.local.stream(f.payload, None))
        assert events[-1]["done"] and not any(e["done"] for e in events[:-1])
        assert "".join(e["message"]["content"] for e in events) == "MOCK 성공"
        assert "".join(e["message"]["thinking"] for e in events) == ("mock thought" if toggle is not False else "")
        assert [f.prompt[a:b] for a,b in f.plain] == [m["content"] for m in f.payload["messages"]]
        assert f.think == (toggle is not False)
        assert "network-cut=36" in f.launch.call_args.args[0]
        assert f.front.step.call_count == f.rear.step.call_count > 2
        assert f.closed == 1 and f.worker.owner is None and f.worker.pos == 0
        f.front.close.assert_called_once()
        f.rear.reset.assert_called_once()


def test_nonstream_and_thinking_controls():
    with fake_app() as f:
        info = ui.UnifiedThinkingRegistry(lambda:f.local, None, None).get(ROUTE)
        assert [c["id"] for c in info["choices"]] == ["default","on","off"]
        assert "numeric_range" not in info
        assert f.local.request("/api/chat", f.payload)["message"]["content"] == "MOCK 성공"
        for value in ("high", 75):
            with pytest.raises(LocalInferenceError):
                list(f.local.stream(dict(f.payload, think=value), None))
        assert f.launch.call_count == 1


@pytest.mark.parametrize("reason", ["missing","offline","auth","unready","cut","gap","host","port","deleted","alias","step"])
def test_no_fallback(reason):
    with fake_app() as f:
        from dataclasses import replace
        f.failure = reason
        runtime = f.app.native_split
        if reason == "missing": f.app.native_split = None
        if reason == "auth": f.key = secrets.token_bytes(32)
        if reason == "unready": f.rear.broken = True
        if reason == "cut": runtime.settings = replace(runtime.settings, cut=32)
        if reason == "gap": f.preset["layout_rows"][1]["start"] += 1
        if reason == "host": runtime.settings = replace(runtime.settings,host="192.168.1.23")
        if reason == "port": runtime.settings = replace(runtime.settings,port=19542)
        if reason == "deleted": f.app.presets.list_presets = lambda:[]
        if reason == "alias": f.payload["model"] = "illama/saved-preset/unknown"
        with pytest.raises(LocalInferenceError) as err:
            list(f.local.stream(f.payload, None))
        assert "private-path" not in str(err.value) and "분산" in str(err.value)
        if reason != "step":
            f.launch.assert_not_called()
        else:
            assert f.worker.owner is None and f.closed == 1


def test_cancel_during_prompt():
    with fake_app() as f:
        def cancel():
            if f.front.step.called:
                raise InterruptedError("cancel")
        stream = f.local.stream(f.payload, None, cancel=cancel)
        with pytest.raises((InterruptedError,LocalInferenceError)):
            list(stream)
        assert f.front.step.call_count == 1 and f.worker.owner is None and f.closed == 1


def test_normal_chat_sends_the_saved_context_not_the_previous_solo_context():
    import illama_chat as chat

    with fake_app() as f:
        registry = ui.UnifiedThinkingRegistry(lambda: f.local, None, None)
        assert registry.get(ROUTE)["context_limit"] == 16384
        job = Mock(chat={"id": "fixture"}, exact_resume=None, exact_owner=False, messages=f.payload["messages"])
        stream_call = Mock(side_effect=InterruptedError("stop before any engine use"))
        with (patch.object(chat, "local_inference", return_value=f.local),
              patch.object(chat, "THINKING_REGISTRY", registry),
              patch.object(chat, "compact_for_ollama", return_value=f.payload["messages"]),
              patch.object(chat, "stream_with_math_tools", stream_call),
              pytest.raises(InterruptedError)):
            chat.execute_chat_generation({
                "model": ROUTE, "messages": f.payload["messages"], "thinking_selection": "off",
                "num_ctx": 12288, "input_ctx": 8192, "output_ctx": 4096,
                "sampling": {"temperature": 1}, "math_tools": True,
            }, job)
        payload, _, math_enabled = stream_call.call_args.args
        assert payload["model"] == ROUTE and payload["think"] is False
        assert payload["options"] == {"num_ctx": 12288, "num_predict": 4096, "temperature": 1.0}
        assert math_enabled is False
        f.launch.assert_not_called()


def test_preset_context_keeps_input_space_and_rejects_out_of_range_requests():
    with fake_app() as f:
        for options in ({"num_ctx": 16384, "num_predict": 16383}, {"num_ctx": 20000, "num_predict": 1}):
            with pytest.raises(LocalInferenceError):
                list(f.local.stream(dict(f.payload, options=options), None))
        f.launch.assert_not_called()


def test_flash_effort_reaches_the_real_template_before_mock_split_inference():
    with fake_app(flash=True) as f:
        registry = ui.UnifiedThinkingRegistry(lambda:f.local, None, None)
        info = registry.get(ROUTE)
        assert [c["id"] for c in info["choices"]] == ["default", "off", "level:low", "level:medium", "level:xhigh"]
        assert info["split_settings"]["front_layers"] == 36
        assert info["split_settings"]["rear_layers"] == 12
        prompts = {}
        for effort in ("low", "medium", "xhigh"):
            events = list(f.local.stream(dict(f.payload, think=effort), None))
            assert events[-1]["done"]
            assert f.prompt.endswith("<think>\n")
            assert [f.prompt[a:b] for a,b in f.plain] == ["<|im_end|>"]
            prompts[effort] = f.prompt
        assert len(set(prompts.values())) == 3
        assert "Reasoning effort is set to low." in prompts["low"]
        assert "Reasoning effort is set to xhigh." in prompts["xhigh"]
        assert "Reasoning effort is set to" not in prompts["medium"]
        f.app.native_split = None
        assert "미설정" in registry.get(ROUTE, refresh=True)["split_settings"]["runtime_note"]


def test_failed_decode_releases_both_stages_and_next_chat_is_not_poisoned():
    with fake_app() as f:
        f.payload["think"] = False
        f.failure = "step"
        with pytest.raises(LocalInferenceError):
            list(f.local.stream(f.payload, None))
        assert f.worker.owner is None and f.worker.pos == 0
        f.front.close.assert_called_once()
        f.rear.reset.assert_called_once()
        assert f.closed == 1 and "step" in f.calls

        f.failure = None
        f.calls.clear()
        f.front.reset_mock()
        f.rear.reset_mock()
        events = list(f.local.stream(f.payload, None))
        assert events[-1]["done"] is True
        assert "".join(e["message"]["content"] for e in events) == "MOCK 성공"
        first = f.calls.index("step")
        last = len(f.calls) - 1 - f.calls[::-1].index("step")
        # Control frames are allowed at setup or cleanup, never between normal
        # decode tokens. There is still exactly one rear step per front step.
        assert all(op == "step" for op in f.calls[first:last + 1])
        assert last - first + 1 == f.front.step.call_count == f.rear.step.call_count
        assert f.worker.owner is None and f.worker.pos == 0 and f.closed == 2


def test_split_stream_reports_inferencing_progress_and_durations():
    with fake_app() as f:
        f.payload["think"] = False
        seen = []
        events = list(f.local.stream(f.payload, None, progress=seen.append))
        assert any(p.get("phase") == "loading" and p.get("engine") == "basalama-split" for p in seen)
        assert any(p.get("phase") == "inferencing" and p.get("engine") == "basalama-split" for p in seen)
        terminal = events[-1]
        assert terminal["done"] is True
        assert type(terminal["prompt_eval_duration"]) is int and terminal["prompt_eval_duration"] >= 0
        assert type(terminal["eval_duration"]) is int and terminal["eval_duration"] >= 0


def test_unavailable_split_samplers_are_reported():
    with fake_app() as f:
        for options, message in (
            ({"temperature": False}, "temperature"),
            ({"dry_multiplier": 6}, "dry_multiplier"),
            ({"temperature": 0.8, "seed": 33}, "분산 엔진을 업데이트"),
        ):
            with pytest.raises(LocalInferenceError, match=message):
                list(f.local.stream(dict(f.payload, options=options), None))
        f.front.step.assert_not_called()
        f.rear.step.assert_not_called()


def test_preset_sampling_reaches_the_final_stage_before_first_output():
    with fake_app() as f:
        f.worker.identity["sampler"] = True
        options = dict(temperature=1.2, top_k=45, presence_penalty=0.6, seed=42,
                       dry_multiplier=0.5, dry_base=1.85, dry_allowed_length=5)
        events = list(f.local.stream(dict(f.payload, options=options), None))
        assert events[-1]["done"] is True
        expected = wire.split_sampling(options)
        f.rear.configure_sampler.assert_called_once_with(1, expected)
        where = f.calls.index("sampler")
        assert f.calls[where - 1:where + 2] == ["step", "sampler", "step"]


def test_split_preset_allows_different_rear_model_id_and_quant_or_finetune_hash():
    with fake_app() as f:
        # Simulate front using one model/quant ID and rear using another model/quant/finetune ID & hash.
        preset = f.app.presets.list_presets()[0]
        preset["layout_rows"][1]["model"] = "qwen4_35b_finetune_q4"
        f.worker.identity["model"] = "different-quant-or-finetune-sha256"
        plan = preset_chat.layout(f.app, preset)
        assert dict(plan.remote_models)[plan.peer] == "qwen4_35b_finetune_q4"
        split = preset_chat.runtime(f.app, plan)
        assert split.settings.rear_model == "qwen4_35b_finetune_q4"
        assert split._prepare_request()["model"] == "qwen4_35b_finetune_q4"
        events = list(f.local.stream(f.payload, None))
        assert events[-1]["done"] is True
        assert "".join(e["message"]["content"] for e in events) == "MOCK 성공"

