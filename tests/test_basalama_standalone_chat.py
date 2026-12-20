"""Regression coverage for standalone chat and its saved settings."""
import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import controller, chat_vision, modules
from basalama.engine_session import tokenize_chat_prompt
from serve.frontend import ChatTemplate
from test_basalama_live_control import resident_fixture

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app/chat"))
import illama_chat as chat
import unified_inference


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(controller, "MODEL_SETTINGS_PATH", tmp_path / "settings.json")
    c = controller.BasalamaController(tmp_path, tmp_path)
    c.catalog.models = {"fixture": dict(id="fixture", arch="qwen4exp", path="fixture", embedding_length=32)}
    monkeypatch.setattr(controller, "view_modules", lambda *a: dict(mmproj=[], rank=[], engram=[], mtp=[]))
    monkeypatch.setattr(c.session, "pick_default_engram", lambda *a: None)
    return c


def test_legacy_model_alias_resolves_before_gui_admission(app, monkeypatch):
    app.catalog._aliases = {"old-mtp:latest": "fixture"}
    monkeypatch.setattr(chat, "UNIFIED_CONTROLLER", app, raising=False)
    assert app.catalog.get("old-MTP:latest")["id"] == "fixture"
    assert unified_inference.UnifiedNodes.resolve_model(None, "local", "llama/old-mtp:latest") == "illama/fixture"
    assert app.catalog.get("fixture:latest")["id"] == "fixture"
    assert app.catalog.get("unknown") is None


def test_gguf_prompt_and_continuation():
    t = SimpleNamespace(selected_template=ChatTemplate(
        "{{bos_token}}{% for m in messages %}{{m.content}}!{% endfor %}{% if add_generation_prompt %}A{% endif %}"),
        template_tokens={"bos_token": "B"}, encode=lambda text, **kw: text)
    rows = [{"role": "user", "content": "question"}]
    assert tokenize_chat_prompt(t, rows)[0] == "Bquestion!A"
    rows.append({"role": "assistant", "content": "hello"})
    assert tokenize_chat_prompt(t, rows, continue_final="content")[0] == "Bquestion!hello"


def test_busy_settings_and_same_save(app, monkeypatch):
    session = app.session
    monkeypatch.setattr(session, "status", lambda: dict(loaded=True, model="fixture", phase="generating"))
    session.phase = "generating"
    session.load = Mock()
    payload = dict(model="fixture", settings={"batch": 256, "threads": 3, "batch-auto": True})
    assert app.application_model_settings(payload)["reload_pending"]
    app._save_model_settings = Mock()
    assert not app.application_model_settings(payload)["reload"]
    session.load.assert_not_called()
    app._save_model_settings.assert_not_called()
    for k in ("ubatch", "prefill-mode", "prefill-async"):
        with pytest.raises(ValueError, match=k):
            app.application_model_settings(dict(model="fixture", settings={k: 1}))
    session._settings_applied("fixture", {"batch": 128})
    assert "fixture" in session.pending_settings
    session._settings_applied("fixture", payload["settings"])
    assert "fixture" not in session.pending_settings
    app.catalog.models["fixture"]["arch"] = "gemma4"
    assert not app.local_model_view("fixture")["controls"]["batch"]
    assert "threads" in app.local_model_view("fixture")["unsupported_saved"]
    with pytest.raises(ValueError, match="threads"):
        app.application_model_settings(dict(model="fixture", settings={"threads": 4}))


def test_registration_and_sidecar_settings(app, tmp_path, monkeypatch):
    body = tmp_path / "body.gguf"
    body.touch()
    app.catalog.models["fixture"]["path"] = str(body)
    proj = tmp_path / "vision.gguf"
    proj.touch()
    head = {"projector_type": "qwen3vl_merger", "projection_dim": 32}
    monkeypatch.setattr(modules, "_module_header", lambda p: {"clip": head})
    monkeypatch.setattr(modules, "view", lambda *a: dict(mmproj=[]))
    opts = {"mmproj-module": str(proj), "mmproj-device": "cpu", "mmproj-threads": 6, "mmproj-load-mode": "resident"}
    view = app.application_model_settings(dict(model="fixture", settings=opts))
    assert view["module_registration"]["file"] == str(proj)
    assert app.get_saved_model_settings("fixture") == opts
    app.application_model_settings(dict(model="fixture", settings=opts))
    fresh = controller.BasalamaController(tmp_path, tmp_path)
    assert fresh.get_saved_model_settings("fixture") == opts
    bindings = json.loads(fresh.catalog.projector_registry.read_text(encoding="utf-8"))["bindings"]
    assert len(bindings) == 1 and bindings[0]["base"] == str(body) and bindings[0]["file"] == str(proj)
    cfg = chat_vision.vision_config("qwen4exp", proj, Path("basalt.exe"), opts)
    assert cfg["resident"] and not cfg["gpu"] and cfg["threads"] == 6
    with pytest.raises(ValueError):
        chat_vision.vision_config("qwen4exp", proj, Path("basalt.exe"), {**opts, "mmproj-device": "cuda"})
    head["projection_dim"] = 64
    with pytest.raises(ValueError):
        app.application_model_settings(dict(model="fixture", settings=opts))


def test_chat_control_is_request_scoped():
    s = resident_fixture()
    body = unified_inference.UnifiedTransport(None).wire(dict(model="illama/fixture", messages=[],
                                                               illama_live_id="a", illama_tps_limit=8))
    def write(line):
        if line.startswith("CGEN "):
            assert "CONTROL 1 RATE 8" in line
            s.control_chat("a", paused=True)
            s.control_chat("a", limit=3)
            s.control_chat("a", paused=False)
            with pytest.raises(ValueError):
                s.control_chat("b", limit=7)
            s._messages.put("DONE 0 1 0 0 stop")
    s._proc.stdin.write.side_effect = write
    list(s.stream_chat([], live_id=body["illama_live_id"], tps_limit=body["illama_tps_limit"]))
    assert [c.args[0] for c in s._proc.stdin.write.call_args_list[1:]] == [
        "CONTROL 1 PAUSE\n", "CONTROL 1 RATE 3\n", "CONTROL 1 RESUME\n"]
    assert s.live_tps_limit is None
    with pytest.raises(ValueError):
        s.control_chat("a", limit=5)


@pytest.mark.parametrize("resident", [True, False])
def test_image_rows_reach_native_command(tmp_path, monkeypatch, resident):
    s = resident_fixture()
    png = b"\x89PNG\r\n\x1a\nfixture"
    b64 = base64.b64encode(png).decode()
    rows = [dict(role="user", images=[b64], content="question")]
    with pytest.raises(ValueError, match="이미지"):
        list(s.stream_chat(rows))
    with pytest.raises(ValueError, match="이미지"):
        chat_vision.image_parts(rows, "deepseek41")
    clean, images, *_ = chat_vision.image_parts([dict(role="user", content=[
        dict(type="image_url", image_url={"url": "data:image/png;base64," + b64}), dict(type="text", text="hi")])], "gemma4")
    assert images == [png] and clean[0]["content"] == "<|image><|image|><image|>hi"
    path = tmp_path / "img.sve"
    path.touch()
    encoder = Mock()
    encoder.encode.return_value = (path, [3])
    s._vision_config = {"resident": resident}
    s._vision = encoder
    s._load_options = {}
    order = Mock()
    order.attach_mock(encoder, "encoder")
    s.load, s.unload = order.load, order.unload
    monkeypatch.setattr(chat_vision, "Vision", Mock(return_value=encoder, normalize=lambda data: data))
    s._tokenizer.encode.side_effect = lambda text, **kw: {
        "<|vision_start|>": [1], "<|image_pad|>": [2]}.get(text, [1, 2, 3])
    s._proc.stdin.write.side_effect = lambda line: s._messages.put("DONE 0 5 0 0 stop")
    list(s.stream_chat(rows))
    encoder.encode.assert_called_once_with([png])
    command = s._proc.stdin.write.call_args.args[0]
    assert command.startswith("CGENI 1 ") and command.endswith(f" {path} 1,2,2,2,3\n")
    assert not path.exists()
    if resident:
        s.unload.assert_not_called()
    else:
        assert [c[0] for c in order.mock_calls][:4] == ["unload", "encoder.encode", "encoder.unload", "load"]


def test_legacy_import_preserves_original(tmp_path, monkeypatch):
    src, dst = tmp_path / "old", tmp_path / "new"
    monkeypatch.setenv("ILLAMA_CHAT_DATA", str(src))
    for key, name in dict(DATA_DIR="", CHATS_DIR="chats", CHAT_INDEX_PATH="chats_index.json",
                          BACKUP_DIR="backups", LEGACY_CHAT_STORE_PATH="chats.json", ATTACHMENTS_DIR="attachments").items():
        monkeypatch.setattr(chat, key, dst / name)
    (src / "chats").mkdir(parents=True)
    (src / "attachments/a").mkdir(parents=True)
    (src / "attachments/a/x.png").write_bytes(b"png")
    (src / "chats_index.json").write_text(json.dumps({"chats": {"a": {"title": "title"}}}))
    (src / "chats/a.json").write_text(json.dumps(dict(id="a", messages=[dict(role="user", content="hi",
        attachments=[dict(stored_name="x.png", name="x.png")])])))
    def snapshot():
        return {p: p.read_bytes() for p in src.rglob("*") if p.is_file()}
    before = snapshot()
    assert chat.import_illama_record()["chats"][0]["id"] == "a"
    copy = chat.import_illama_record("a")["id"]
    assert copy != "a" and (dst / "attachments" / copy / "x.png").read_bytes() == b"png"
    assert chat.delete_chat(copy)
    assert snapshot() == before


