"""DeepSeek prompt, API and native pack integration without a socket or GPU."""

import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import queue
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from basalama import api_server, engine_session as native
from basalama.catalog import ModelCatalog
from basalama.deepseek_pack import load_pack_tokenizer, open_deepseek_pack
from basalama.engine_session import BasalamaEngineSession, tokenize_chat_prompt
from basalama.native_thinking import local_thinking_wire
from basalama.reference_loader import open_model_reference
from serve.models import deepseek41_encoding as ds
from serve.models.deepseek41 import DeepseekTemplate
from tools.model_file import ENTRY, HEADER, HEADER_BYTES, MAGIC, VERSION

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app" / "chat"))
import unified_inference as unified
from thinking_controls import selected_value


def test_thinking_options_are_model_gated_and_prompt_only():
    for value, expected in [(1, 1), (100, 100), ("high", 75), ("max", 100), ("off", False), (True, None)]:
        assert local_thinking_wire({"thoughts": None, "think": value}, arch="deepseek41") is expected
    for body in (
        {"reasoning_effort": 0}, {"reasoning_effort": 101}, {"reasoning_effort": 2.5},
        {"thinking": {"budget_tokens": 50}}, {"reasoning_effort": 31, "enable_thinking": False},
        {"reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "high"}},
    ):
        with pytest.raises(ValueError):
            local_thinking_wire(body, arch="deepseek41")
    with pytest.raises(ValueError):
        local_thinking_wire({"think": 52}, arch="qwen35")
    assert local_thinking_wire({"reasoning":{"enabled": True, "effort":52}}, arch="deepseek41") == 52


def test_prompt_uses_the_vendored_dialect_and_marks_quoted_stop_as_literal():
    m = [{"role": "user", "content": f"quote {ds.eos_token}"}]
    tok = Mock(special_tokens={ds.eos_token: 4}, ids={ds.eos_token: 4, "<|im_end|>": 5})
    tok.encode.return_value = [42]
    got, thinking = tokenize_chat_prompt(tok, m, arch="deepseek41", think=84)
    text = tok.encode.call_args.args[0]
    plain = tok.encode.call_args.kwargs["plain"]
    assert thinking and got == [42]
    assert text == DeepseekTemplate().render(m, reasoning_effort=84)
    assert [text[a:b] for a,b in plain] == [ds.eos_token]
    assert native.native_stop_ids(tok, "deepseek41") == {4}

    got, thinking = tokenize_chat_prompt(tok, m, arch="deepseek41", think=False)
    assert got == [42] and not thinking
    assert tok.encode.call_args.args[0] == DeepseekTemplate().render(m, enable_thinking=False)
    assert tok.encode.call_args.args[0].endswith(ds.ASSISTANT_SP_TOKEN + "</think>")


def test_reasoning_continuation_renders_open_thought_without_eos():
    tok = Mock(special_tokens={ds.eos_token: 4})
    tok.encode.return_value = [4]
    m = [{"role":"user","content":"hello"}, {"role":"assistant","thinking":"unfinished"}]
    _, thinking = tokenize_chat_prompt(tok, m, arch="deepseek41", continue_final="reasoning_content")
    assert thinking
    assert tok.encode.call_args.args[0].endswith(ds.ASSISTANT_SP_TOKEN + "<think>unfinished")
    assert not tok.encode.call_args.args[0].endswith(ds.eos_token)
    m[-1]["content"] = "already finished reasoning"
    with pytest.raises(ValueError):
        tokenize_chat_prompt(tok, m, arch="deepseek41", continue_final="reasoning_content")


def test_deepseek_api_and_live_control_wire_are_native_and_text_only():
    s = BasalamaEngineSession(Mock(), Mock())
    s.state = SimpleNamespace(model_id="fixture", arch="deepseek41", context=256, execution_signature=("fixture",))
    s._proc = Mock(stdin=StringIO())
    s._proc.poll.return_value = None
    s._messages = queue.Queue()
    s._tokenizer = Mock(special_tokens={})
    s._tokenizer.encode.return_value = [4, 11]
    s._tokenizer.token_bytes.side_effect = {3: b"calculating", 6: b"</thi", 8: b"nk>answer"}.get
    with patch.object(api_server, "ThreadingHTTPServer", side_effect=lambda addr, cls: SimpleNamespace(handler=cls)):
        handler_type = api_server.make_api_server(s).handler
    def invoke(**values):
        h = handler_type.__new__(handler_type)
        h._send_json = Mock()
        h.send_response, h.send_header, h.end_headers = Mock(), Mock(), Mock()
        h.wfile = BytesIO()
        h._handle_chat_completions({"model":"fixture", "messages":[{"role":"user","content":"q"}], **values})
        return h

    for frame in ("T 3", "T 6", "T 8", "DONE 3 2 1 2 stop"):
        s._messages.put(frame)
    result = invoke(reasoning_effort=57)
    assert result._send_json.call_args.args[0]["choices"][0]["message"] == {
        "role":"assistant", "content":"answer", "reasoning_content":"calculating"}
    assert "Reasoning Effort: 57 " in s._tokenizer.encode.call_args.args[0]
    assert s._proc.stdin.getvalue().startswith("GEN ")
    prior = s._proc.stdin.getvalue()
    for fields in ({"reasoning_effort":101}, {"tools":[{"type":"function"}]},
                   {"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"invalid"}}]}]}):
        refused = invoke(stream=True, **fields)
        assert refused._send_json.call_args.args[1] == 400
        refused.send_response.assert_not_called()
    assert s._proc.stdin.getvalue() == prior

    s._native_live_control = s._native_exact_continue = s._native_literal_input = True
    s._messages.put("T 8")
    s._messages.put("DONE 1 2 1 1 stop")
    list(s.stream_chat([{"role":"user","content":"q"}], temperature=0, _capture_exact=True, _literal_live_input=True))
    assert "CGEN 1 " in s._proc.stdin.getvalue()
    assert "capture_exact=1 live_input=1" in s._proc.stdin.getvalue()


def test_registry_and_gui_wire_numeric_setting_only_for_supported_solo_path():
    models = {"full": {"arch":"deepseek41","format":"basalt-pack"}, "stage":{"arch":"deepseek41","stage":[0,31]}}
    local = Mock()
    local.return_value.nodes.resolve_model.side_effect = lambda _, model: model
    registry = unified.UnifiedThinkingRegistry(local, Mock(), Mock())
    with patch.object(unified, "controller", return_value=SimpleNamespace(catalog=SimpleNamespace(get=models.get))):
        assert "numeric_range" not in registry._discover("illama/stage")
        caps = registry._discover("illama/full")
    assert selected_value(caps, "effort:64") == 64
    payload = unified.UnifiedTransport.wire(None, {"model": "illama/full", "messages": [], "think": 64})
    assert local_thinking_wire(payload, arch="deepseek41") == 64


def test_qwen_chat_thinking_toggle_changes_the_native_prompt():
    local = Mock()
    local.return_value.nodes.resolve_model.side_effect = lambda _, model: model
    registry = unified.UnifiedThinkingRegistry(local, Mock(), Mock())
    with patch.object(unified, "controller", return_value=SimpleNamespace(
        catalog=SimpleNamespace(get=lambda _: {"arch": "qwen4exp"})
    )):
        caps = registry._discover("illama/qwen")
    assert "numeric_range" not in caps
    messages = [{"role": "user", "content": "hello"}]
    for selection, suffix, starts in [
        ("default", "assistant\n", False),
        ("on", "<think>\n", True),
        ("off", "</think>\n\n", False),
    ]:
        payload = unified.UnifiedTransport.wire(
            None, {"model": "illama/qwen", "messages": messages, "think": selected_value(caps, selection)}
        )
        tok = Mock()
        _, inside = tokenize_chat_prompt(tok, messages, think=local_thinking_wire(payload, arch="qwen4exp"),
                                         arch="qwen4exp")
        assert tok.encode.call_args.args[0].endswith(suffix)
        assert inside is starts


def test_chat_listing_displays_plans_without_exposing_them_as_loadable_models():
    transport = unified.UnifiedTransport(Mock())
    transport.runtime = SimpleNamespace(status=lambda: {"loaded_models": [], "profiles": [{"model": "qwen"}]})
    store = SimpleNamespace(list_presets=lambda: [
        {"id": "preset-1", "name": "qfnvfp4", "layout_rows": [{}, {}], "model_id": "qwen", "modules": {"rank": "hidden"}},
        {"id": "preset-2", "name": "local", "model_id": "qwen"},
    ])
    with patch.object(unified, "controller", return_value=SimpleNamespace(presets=store)):
        tags = transport("/api/tags")
        active = transport("/api/ps")
    assert [m["name"] for m in tags["models"] if m.get("backend") == "illama"] == ["illama/qwen"]
    assert tags["saved_presets"] == [
        {"id": "preset-1", "name": "qfnvfp4", "distributed": True,
         "chat_admission": {"status": "unsupported",
                            "reason": "첫 구간은 이 PC, 두 번째 구간은 등록된 작업기를 지정하세요."}},
        {"id": "preset-2", "name": "local", "distributed": False},
    ]
    assert active == {"models": []}


def _fixture(path, *, drafter=True, stage=False, bad_magic=False):
    meta = {"name":"fixture", "geometry":{"block_count":40,"embedding_length":5120,"expert_count":384},
            "gguf_kv":{"general.architecture":"deepseek41","deepseek41.context_length":1048576}}
    if stage:
        meta["stage_source"] = "partial.gguf"
    sections = {
        "meta": json.dumps(meta).encode(), "dense": b"x", "engram": b"e", "experts": b"x", "experts.layout": b"x",
        "tokenizer/vocab.json":json.dumps({ds.eos_token:0, "a":1, "b":2, "ab":3}).encode(),
        "tokenizer/merges.txt":b"a b", "tokenizer/token_type.json":b"[3,1,1,1]", "tokenizer/tokenizer.json":b'{"pre":"qwen35"}',
    }
    if drafter:
        sections["dspark/gguf"] = (b"FAIL" if bad_magic else b"GGUF") + b"\x00"*20
    head, at = bytearray(HEADER_BYTES), HEADER_BYTES
    for i, (name, data) in enumerate(sections.items()):
        ENTRY.pack_into(head, HEADER.size + ENTRY.size*i, name.encode(), at, len(data), hashlib.sha256(data).digest(), b"")
        at += len(data)
    HEADER.pack_into(head, 0, MAGIC, VERSION, len(sections), at, b"")
    path.write_bytes(head + b"".join(sections.values()))
    return path


def test_pack_catalog_and_reference_use_source_file_without_copying(tmp_path):
    folder = tmp_path / "models" / "installed"
    folder.mkdir(parents=True)
    path = _fixture(folder / "full.basalt")
    h = ModelCatalog(SimpleNamespace(models_dir=folder.parent, cache_dir=tmp_path/"cache"))
    model = h.refresh()["installed"]
    assert model["arch"] == "deepseek41" and model["dspark_embedded"] and model["format"] == "basalt-pack"
    assert native.native_stop_ids(load_pack_tokenizer(path), "deepseek41") == {0}
    before = path.read_bytes()
    with open_model_reference(model, None, tmp_path/"unused") as ref:
        assert ref.manifest_path == path.resolve()
        assert ref.dspark_mounted and ref.engram_path == path.resolve()
    assert path.read_bytes() == before and not (tmp_path/"unused").exists()
    _, nondraft = open_deepseek_pack(_fixture(tmp_path/"plain.basalt", drafter=False))
    assert nondraft["dspark_embedded"] is False
    with pytest.raises(ValueError, match="not a full"):
        open_deepseek_pack(_fixture(tmp_path/"stage.basalt", stage=True))
    with pytest.raises(ValueError, match="invalid embedded"):
        open_deepseek_pack(_fixture(tmp_path/"bad.basalt", bad_magic=True))


@pytest.mark.parametrize("settings,mode,window,lookup", [
    ({"dspark":True}, None, "4", "3"),
    ({"draft":False}, "dspark", "4", "0"),
    ({"draft":True}, None, "1", "0"),
    ({"dspark":True, "draft-max":8}, "off", "1", "0"),
])
def test_engine_launch_passes_native_solo_dspark_or_pristine_window(tmp_path, settings, mode, window, lookup):
    path = _fixture(tmp_path / "pack.basalt")
    model = {"id":"ds","arch":"deepseek41","path":str(path),"format":"basalt-pack","dspark_embedded":True}
    catalog = Mock()
    catalog.get.return_value = model
    s = BasalamaEngineSession(SimpleNamespace(default_engine_exe=Path(sys.executable), cache_dir=tmp_path), catalog)
    s.saved_settings_getter = lambda _: settings
    proc = Mock(stdout=["INFO live_control=1", "INFO exact_stop_continue=1", "INFO literal_live_input=1", "READY 4096 stop"],
                stdin=StringIO())
    proc.poll.return_value = None
    with patch.object(native.subprocess,"Popen",return_value=proc) as launch, \
         patch.object(native,"apply_modules",return_value=model), patch.object(native,"default_expert_profile",return_value=None):
        result = s.load("ds", spec_mode=mode, context=4096)
    cli = launch.call_args.args[0]
    assert cli[cli.index("--model")+1] == str(path.resolve())
    assert cli[cli.index("--spec")+1] == window
    assert cli[cli.index("--suffix-draft")+1] == lookup
    assert result["spec_mode"] == ("dspark" if window != "1" else "off")
    assert s.exact_capture_supported("ds") == (window == "1")


def test_dspark_without_pack_or_without_embedded_draft_is_refused_before_launch():
    catalog = Mock()
    s = BasalamaEngineSession(Mock(), catalog)
    with patch.object(native.subprocess, "Popen") as launch:
        catalog.get.return_value = {"id":"ds","arch":"deepseek41","path":"stage.gguf"}
        with pytest.raises(ValueError, match="GGUF"):
            s.load("ds", spec_mode="dspark")
        catalog.get.return_value.update(format="basalt-pack", dspark_embedded=False)
        with pytest.raises(ValueError, match="DSpark"):
            s.load("ds", spec_mode="dspark")
        catalog.get.return_value.update(dspark_embedded=True)
        with pytest.raises(ValueError, match="lookup"):
            s.load("ds", spec_mode="lookup")
    launch.assert_not_called()
