"""Unit tests for Muse Glimmer pack inspection, KV modes, prompt formatting, and thinking streams."""
from __future__ import annotations

import codecs
import json
from pathlib import Path

import pytest

from basalama.deepseek_pack import open_native_pack
from basalama.engine_session import _MuseStreamSplitter, _DecodeTextCheckpoint, resolve_basalt_kv
from basalama.native_thinking import MUSEGLIMMER_ARCH, local_thinking_wire
from basalama.stage_model import allowed_kv_caches, kv_types_for_ui
from tools.model_file import ModelWriter


def _write_minimal_basalt_pack(path: Path, meta: dict) -> None:
    """Create a minimal valid Basalt v2 pack with a meta section."""
    w = ModelWriter(str(path))
    for name in ("chat_template.jinja", "vocab.json", "merges.txt", "token_type.json", "tokenizer.json"):
        w.add_bytes("tokenizer/" + name, b"{}")
    w.add_bytes("gguf", b"123")
    w.add_bytes("meta", json.dumps(meta).encode("utf-8"))
    w.close()


def test_museglimmer_kv_and_thinking():
    model = {"arch": MUSEGLIMMER_ARCH}
    assert allowed_kv_caches(model) == ["fp16", "fp8", "int8", "nvfp4"]
    assert kv_types_for_ui(model) == ["fp16", "fp8", "int8", "nvfp4"]
    for kv in ("fp16", "fp8", "int8", "nvfp4"):
        assert resolve_basalt_kv(MUSEGLIMMER_ARCH, kv) == kv
    with pytest.raises(ValueError):
        resolve_basalt_kv(MUSEGLIMMER_ARCH, "q4_0")

    for effort in ("low", "medium", "high", "xhigh"):
        wire = local_thinking_wire({"thoughts": None, "think": effort}, arch=MUSEGLIMMER_ARCH)
        assert wire == effort


@pytest.mark.parametrize("reply,expected", [
    (" to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>answer<|eot|>", ("plan", "answer")),
    (" to=user<|message|>hello", ("", "hello")),
    (" to=commentary<|message|>wait<|eom|><|start|>assistant to=user<|message|>done", ("", "waitdone")),
])
def test_muse_stream_resume_every_character(reply, expected):
    splitter = _MuseStreamSplitter()
    decoder = codecs.getincrementaldecoder("utf-8")()
    deltas = []
    for ch in reply:
        deltas.append(splitter.feed(ch))
        decoder, splitter = _DecodeTextCheckpoint.capture(decoder, splitter).restore()
    deltas.append(splitter.flush())
    assert tuple("".join(parts) for parts in zip(*deltas)) == expected


def test_museglimmer_pack_inspection(tmp_path: Path):
    pack_path = tmp_path / "Muse-Glimmer-1.5-30B-NVFP4.basalt"
    meta = {
        "arch": "museglimmer",
        "name": "Muse-Glimmer-1.5-30B",
        "tensors": {name: {"offset": i, "bytes": 1} for i, name in
                    enumerate(["token_embd.weight", "output.weight", "dflash.output.weight"])},
        "gguf_kv": {
            "general.architecture": "museglimmer",
            "museglimmer.dflash.block_size": 16,
            "museglimmer.block_count": 52,
            "museglimmer.embedding_length": 6656,
            "museglimmer.context_length": 131072,
            "museglimmer.dflash.block_count": 4,
        },
    }
    _write_minimal_basalt_pack(pack_path, meta)
    pack, info = open_native_pack(pack_path)
    assert info["arch"] == "museglimmer"
    assert info["format"] == "basalt-pack"
    assert info["structure"] == "dense"
    assert info["layers"] == 52
    assert info["embedding_length"] == 6656
    assert info["dflash_embedded"] is True
    assert info["dspark_embedded"] is False

    from basalama.reference_loader import open_model_reference
    with open_model_reference(dict(info, path=str(pack_path)), None, tmp_path) as ref:
        assert ref.manifest_path == pack_path.resolve()
        assert ref.dflash2_mounted
    meta["tensors"]["output.weight"]["bytes"] = 12
    broken = tmp_path / "broken.basalt"
    _write_minimal_basalt_pack(broken, meta)
    with pytest.raises(ValueError, match="tensor range"):
        open_native_pack(broken)

def test_muse_recipient_and_tool_call():
    import threading
    from basalama import api_compat, api_tools
    entry = {"arch": MUSEGLIMMER_ARCH}
    assert api_compat.reasoning_capabilities(entry)["values"] == ["low", "medium", "high", "xhigh"]
    assert api_tools.supported(entry)
    tool = {"name": "plus", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}
    req = api_tools.Request(("", False, []), None, [tool], False, False, True)

    def tokens():
        for char in (' to=self<|message|>plan<|eom|><|start|>assistant to=plus<|message|>'
                     '<atem:function_calls><atem:invoke name="plus"><atem:parameter name="n">3</atem:parameter>'
                     '</atem:invoke></atem:function_calls><|eot|>'):
            yield {"content": char}
        yield {"done": True, "finish_reason": "stop"}

    events = list(api_tools.parse(tokens(), req, threading.Event()))
    assert "".join(e.get("reasoning", "") for e in events) == "plan"
    assert not any(e.get("content") for e in events)
    call = events[-2]["tool_calls"][0]["function"]
    assert call["name"] == "plus" and json.loads(call["arguments"]) == {"n": 3}
    assert events[-1]["finish_reason"] == "tool_calls"


def test_muse_pack_rejects_missing_weights(tmp_path):
    path = tmp_path / "partial.basalt"
    _write_minimal_basalt_pack(path, {"arch": "museglimmer", "gguf_kv": {
        "museglimmer.block_count": 52, "museglimmer.embedding_length": 6656}})
    with pytest.raises(ValueError, match="weights"):
        open_native_pack(path)


def test_muse_official_chat(tmp_path):
    """Optional real pack / GPU check. Both decoding modes must produce the same greedy text."""
    import os
    from dataclasses import replace
    from basalama.config import resolve_config
    from basalama.catalog import ModelCatalog
    from basalama.engine_session import BasalamaEngineSession, tokenize_chat_prompt
    raw = os.environ.get("BASALT_MUSEGLIMMER_PACK")
    if not raw:
        pytest.skip("Set BASALT_MUSEGLIMMER_PACK to run the GPU chat test.")
    path = Path(raw).resolve(strict=True)
    cfg = replace(resolve_config(path.parent.parent, engine_arg=os.environ.get("BASALAMA_TEST_ENGINE")),
                  cache_dir=tmp_path)
    cat = ModelCatalog(cfg)
    session = BasalamaEngineSession(cfg, cat)
    messages = [{"role": "user", "content": "What is the capital of France? Answer with one word."}]
    results = []
    try:
        for mode in ("off", "dflash"):
            session.load(path.parent.name, context=4096, kv="int8", spec_mode=mode)
            assert session.spec_mode == mode
            tok = session._tokenizer
            low, _ = tokenize_chat_prompt(tok, messages, think="low", arch=MUSEGLIMMER_ARCH)
            high, _ = tokenize_chat_prompt(tok, messages, think="high", arch=MUSEGLIMMER_ARCH)
            assert low != high
            assert len(low) > 50 and tok.pre == MUSEGLIMMER_ARCH
            events = list(session.stream_chat(messages, temperature=0, think="low", max_tokens=256))
            answer = "".join(e.get("content", "") for e in events)
            assert events[-1]["done"] and "Paris" in answer and "<|" not in answer, answer
            assert events[-1]["usage"]["prompt_tokens"] == len(low)
            results.append(answer)
    finally:
        session.unload()
    assert results[0] == results[1]
