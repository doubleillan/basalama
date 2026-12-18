"""Shared chat settings routes for saved split presets, without any launch."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import basalama_app  # adds the shared chat modules to sys.path
from basalama import preset_settings
from basalama.presets import PresetStore
import unified_inference
from local_inference import LocalInferenceError


@pytest.fixture
def pair(tmp_path, monkeypatch):
    store = PresetStore(tmp_path / "presets.json")
    entry = dict(id="fixture", arch="qwen4exp", layers=48, expert_count=512, ple={"layers": [1]})
    app = SimpleNamespace(catalog=SimpleNamespace(get=lambda _: entry), presets=store,
                          cluster=SimpleNamespace(list_nodes=lambda: [{"id": "rear", "name": "5070 Ti"}]),
                          session=Mock())
    ident = "asset:" + "e" * 24
    record = store.save(dict(name="fixture", model_id="fixture", layout_rows=[
        dict(pc=pc, model="fixture", start=a, end=b, memory="gpu", gpu=0)
        for pc, a, b in (("local", 0, 36), ("rear", 36, 48))]))
    route = "saved-preset/" + record["id"]
    monkeypatch.setattr(preset_settings.modules, "library", lambda _: {"engram": [
        {"id": ident, "label": "Compatible table", "path": "private/fixture.gguf", "method": "ple-gguf"},
        {"id": "asset:" + "f" * 24, "label": "Wrong table", "path": "private/wrong.gguf", "method": "ple-gguf"},
    ]})
    monkeypatch.setattr(preset_settings.modules, "check_engram_compatibility", lambda _, row:
                        ("compatible" if row["id"] == ident else "incompatible", "fixture"))
    with patch.object(unified_inference, "controller", return_value=app):
        local = unified_inference.UnifiedLocalInference(None, Mock())

        def request(extra=None):
            return local.dispatch("POST", "/api/inference-nodes/local/model-settings", {"model": route, **(extra or {})})

        yield request, app, record["id"], ident


def test_shared_split_settings_reads_saves_and_resets_engram(pair):
    request, app, pid, ident = pair
    view = request()
    assert view["route_model"].endswith(pid)
    assert view["preset_settings"] == {"distributed": True, "locked_engine": True}
    assert view["modules"]["mtp_target"]["disabled"]
    target = view["modules"]["engram_targets"][0]
    assert target["pc"] == "local" and target["current"] == "auto"
    assert target["options"] == [{"id": "auto", "label": "자동"}, {"id": ident, "label": "Compatible table"}]
    assert "private/" not in repr(view)
    for value in (ident, "auto"):
        result = request({"settings": {"distributed_modules": {"engram": {"local": value}}}})
        assert result == {"reload": False, "reload_pending": False}
        assert request()["modules"]["engram_targets"][0]["current"] == value
        front = app.presets.get(pid)["layout_rows"][0]
        assert front.get("engram") == ([ident] if value == ident else None)
    assert not app.session.mock_calls


def test_shared_split_settings_rejects_unapplied_values(pair):
    request, app, pid, ident = pair
    for bad in ({"kv-cache": "int8"}, {"distributed_modules": {"mtp": "on"}},
                {"distributed_modules": {"engram": {"rear": ident}}},
                {"distributed_modules": {"engram": {"local": "private/fixture.gguf"}}},
                {"distributed_modules": {"engram": {"local": "asset:" + "f" * 24}}}):
        with pytest.raises(LocalInferenceError):
            request({"settings": bad})
    assert "engram" not in app.presets.get(pid)["layout_rows"][0]
