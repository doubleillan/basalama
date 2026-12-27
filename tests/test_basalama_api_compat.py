"""Compatibility routes exercise native command formatting and OpenAI payloads."""
import base64
from contextlib import ExitStack
import io
import json
import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

import pytest

from basalama import api_compat, chat_vision
from serve.engine import vision
from basalama.api_server import make_api_server
from basalama.engine_session import BasalamaEngineSession


@pytest.fixture
def server():
    entry = {"id": "qwen", "arch": "qwen35", "context_length": 256}
    models = {"qwen": entry, "other": {"id": "other", "arch": "qwen35"}}
    session = BasalamaEngineSession(Mock(), SimpleNamespace(get=models.get, refresh=lambda: models))
    session.state = SimpleNamespace(model_id="qwen", arch="qwen35", context=256)
    session.status = Mock(return_value={"loaded": True, "context": 256})
    session._proc = Mock(stdin=io.StringIO())
    session._proc.poll.return_value = None
    session._messages = queue.Queue()
    session._tokenizer = Mock()
    session._tokenizer.encode.return_value = [8, 42]
    split = SimpleNamespace(presets=SimpleNamespace(list_presets=lambda: [{"id": "split", "name": "Split"}]))
    api = make_api_server(session, port=0, controller=split)
    thread = threading.Thread(target=api.serve_forever, daemon=True)
    thread.start()
    opener = build_opener(ProxyHandler({}))

    def request(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        return opener.open(Request(f"http://127.0.0.1:{api.server_port}{path}", data=data,
                                   headers={"Content-Type": "application/json"}), timeout=5)

    try:
        yield session, request
    finally:
        api.shutdown()
        api.server_close()
        thread.join()


def test_count_tokens_uses_generation_prompt_without_writing_to_engine(server):
    s, request = server
    body = {"model": "qwen", "messages": [{"role": "user", "content": "Count me"}], "think": False}
    with request("/v1/illama/count_tokens", body) as response:
        assert json.load(response) == {
            "object": "illama.input_tokens", "model": "qwen", "input_tokens": 2, "method": "tokenizer",
            "includes_template": True, "context_reserve_tokens": 1, "context_limit_tokens": 256,
            "tokenizer_source": "basalt",
        }
    assert s._proc.stdin.getvalue() == ""
    count_prompt = s._tokenizer.encode.call_args
    s._messages.put("DONE 0 2 0 0 stop")
    with request("/v1/chat/completions", body) as response:
        assert json.load(response)["usage"]["prompt_tokens"] == 2
    assert s._tokenizer.encode.call_args == count_prompt
    with s._gen_lock, pytest.raises(HTTPError) as error:
        request("/v1/illama/count_tokens", body)
    assert error.value.code == 409


def test_live_control_requires_active_model_and_job(server):
    s, request = server
    job = "1" * 32
    s._native_live_control = s._native_literal_input = s._input_ready = True
    s._chat_owner, s._control_id = job, 7
    body = {"model": "qwen", "job": job, "action": "pause", "paused": True}
    for changes in ({"model": "other"}, {"job": "2" * 32}, {"action": "rate"}):
        with pytest.raises(HTTPError) as error:
            request("/v1/illama/live-control", {**body, **changes})
        assert error.value.code == 409
    assert s._proc.stdin.getvalue() == ""
    with request("/v1/illama/live-control", body) as response:
        assert json.load(response)["ok"]
    text = {"model": "qwen", "job": job, "text": "live text"}
    with request("/v1/basalama/live-input", text) as response:
        receipt = json.load(response)
    assert receipt["accepted"] and receipt["state"] == "submitted"
    assert s._proc.stdin.getvalue().splitlines() == ["CONTROL 7 PAUSE", "CONTROL 7 INPUT 1 8,42"]


@pytest.mark.parametrize("stream", [False, True])
def test_qwen_tools_use_native_constraint_and_emit_openai_tool_calls(server, stream):
    s, request = server
    call = ("<tool_call>\n<function=lookup>\n<parameter=city>\n서울\n</parameter>\n"
            "</function>\n</tool_call>")
    wire = call.encode()
    s._tokenizer.token_bytes.side_effect = {6: wire[:25], 7: wire[25:]}.get
    for line in ("T 6", "T 7", "DONE 2 2 0 0 stop"):
        s._messages.put(line)
    tool = {"type": "function", "function": {"name": "lookup", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"],
    }}}
    body = {"model": "qwen", "messages": [{"role": "user", "content": "Look this up"}],
            "tools": [tool], "tool_choice": {"type": "function", "function": {"name": "lookup"}},
            "stream": stream}
    with request("/v1/chat/completions", body) as response:
        if stream:
            events = [json.loads(line[6:]) for line in response.read().decode().splitlines() if line.startswith("data: {")]
            calls = [call for ev in events for call in ev["choices"][0]["delta"].get("tool_calls", [])]
            assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"
            assert calls[0]["index"] == 0
        else:
            result = json.load(response)["choices"][0]
            calls = result["message"]["tool_calls"]
            assert result["finish_reason"] == "tool_calls"
            assert result["message"]["content"] is None
    assert len(calls) == 1 and calls[0]["function"]["name"] == "lookup"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "서울"}
    grammar = next(field for field in s._proc.stdin.getvalue().split() if field.startswith("grammar="))
    assert json.loads(grammar.removeprefix("grammar="))["tool_choice"] == "required"
    assert "<tools>" in s._tokenizer.encode.call_args.args[0]


def test_public_presets_use_same_stream_and_publish_usage(server, monkeypatch):
    _, request = server
    plan = api_compat.preset_chat.Layout("qwen", "qwen35", 32, 16, 256, "rear", False)
    monkeypatch.setattr(api_compat.preset_chat, "layout", lambda *_: plan)
    monkeypatch.setattr(api_compat.preset_chat, "runtime", lambda *_: object())
    stream = Mock(side_effect=lambda *_: iter_stream())

    def iter_stream():
        yield {"content": "Split result", "thinking": "Working"}
        yield {"done": True, "done_reason": "length", "load_duration": 4000000, "prompt_eval_count": 2,
               "prompt_eval_duration": 2500000, "eval_count": 1, "eval_duration": 1000000}

    monkeypatch.setattr(api_compat.preset_chat, "stream", stream)
    with request("/v1/models") as response:
        rows = {row["id"]: row for row in json.load(response)["data"]}
    assert rows["qwen"]["capabilities"]["tools"]
    assert not rows["saved-preset/split"]["capabilities"]["vision"]
    body = {"model": "saved-preset/split", "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1, "temperature": 0.4}
    with request("/v1/chat/completions", body) as response:
        result = json.load(response)
    assert result["usage"]["total_tokens"] == 3
    assert result["choices"][0]["message"]["content"] == "Split result"
    assert stream.call_args.args[1]["options"] == {"num_predict": 1, "temperature": 0.4}

def test_sequential_preencode_cache_is_reused_by_chat(server, tmp_path, monkeypatch):
    s, request = server
    workdir = tmp_path / "vision"
    workdir.mkdir()
    binary = tmp_path / "encoder"
    projector = tmp_path / "projector"
    binary.touch()
    projector.touch()
    cfg = {"vision_bin": str(binary), "model": str(projector), "resident": False, "gpu": False}
    monkeypatch.setattr(api_compat, "vision_configuration", lambda *_: cfg)
    monkeypatch.setattr(vision, "_vision_dir", lambda *_: workdir)
    monkeypatch.setattr(vision.Vision, "normalize", staticmethod(lambda data: data))
    monkeypatch.setattr(vision.Vision, "restart", Mock())
    outputs = []

    def encode(_self, _image, part):
        outputs.append(part)
        part.write_bytes(b"embedding")
        return "OK 2"

    def combine(_self, parts):
        path = workdir / "request.sve"
        path.write_bytes(b"".join(blob for blob, _ in parts))
        return path

    monkeypatch.setattr(vision.Vision, "_enc", encode)
    monkeypatch.setattr(vision.Vision, "_combine", combine)
    s.unload = Mock()
    s.load = Mock()
    with request("/v1/illama/prepare-image", {"model": "qwen"}) as response:
        assert json.load(response) == {"model": "qwen", "ready": True, "loaded": False,
                                       "sequential": True, "capabilities": {"vision": True}}
    s.load.assert_not_called()
    uri = "data:image/png;base64," + base64.b64encode(b"fixture").decode()
    with request("/v1/illama/preencode-images", {"model": "qwen", "images": [uri]}) as response:
        encoded = json.load(response)
    assert (encoded["unique_encoded"], encoded["cached"], encoded["cache_entries"]) == (1, 0, 1)
    with request("/v1/illama/preencode-images", {"model": "qwen", "images": [uri]}) as response:
        cached = json.load(response)
    assert (cached["unique_encoded"], cached["cached"]) == (0, 1)
    s._vision_config = cfg
    s._load_options = {}
    with ExitStack() as cleanup:
        _, artifact, counts, _, _ = chat_vision.encode_request(
            s, [{"role": "user", "content": "read", "images": [uri]}], cleanup,
        )
        assert artifact.read_bytes() == b"embedding" and counts == [2]
    assert len(outputs) == 1
    s.unload.assert_called_once()
    s.load.assert_not_called()
    with request("/v1/illama/vision-cache") as response:
        assert json.load(response)["basalt"]["entries"] == 1
    with request("/v1/illama/preencode-images", {"model": "qwen", "clear": True}) as response:
        cleared = json.load(response)
    assert cleared["cleared"]["basalt"]["entries"] == 1 and cleared["basalt"]["entries"] == 0
