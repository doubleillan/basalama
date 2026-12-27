"""Shared chat settings routes for saved split presets, without any launch."""
from types import SimpleNamespace
from unittest.mock import Mock, patch
from contextlib import ExitStack
from dataclasses import replace

import pytest

import basalama_app  # adds the shared chat modules to sys.path
from basalama import preset_settings
from basalama.manager_native_split import ManagerNativeSplit, NativeSplitSettings
from basalama.native_stage import StageError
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
    ], "rank": [
        {"id": "rank:" + "a" * 24, "label": "Compatible rank", "path": "private/expert.prof", "layers": 48},
        {"id": "rank:" + "b" * 24, "label": "Wrong rank", "path": "private/wrong.prof", "layers": 40},
    ]})
    monkeypatch.setattr(preset_settings.modules, "check_engram_compatibility", lambda _, row:
                        ("compatible" if row["id"] == ident else "incompatible", "fixture"))
    monkeypatch.setattr(preset_settings.modules, "check_rank_compatibility", lambda _, row:
                        ("compatible" if row["layers"] == 48 else "incompatible", "fixture"))
    with patch.object(unified_inference, "controller", return_value=app):
        local = unified_inference.UnifiedLocalInference(None, Mock())

        def request(extra=None):
            return local.dispatch("POST", "/api/inference-nodes/local/model-settings", {"model": route, **(extra or {})})

        yield request, app, record["id"], ident


def test_shared_split_settings_reads_saves_and_resets_engram(pair):
    request, app, pid, ident = pair
    view = request()
    assert view["route_model"].endswith(pid)
    assert view["preset_settings"]["distributed"] is True
    assert view["preset_settings"]["locked_engine"] is False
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
    for bad in ({"kv-cache": "bogus_kv"}, {"distributed_modules": {"mtp": "on"}},
                {"distributed_modules": {"engram": {"rear": ident}}},
                {"distributed_modules": {"engram": {"local": "private/fixture.gguf"}}},
                {"distributed_modules": {"engram": {"local": "asset:" + "f" * 24}}}):
        with pytest.raises(LocalInferenceError):
            request({"settings": bad})
    assert "engram" not in app.presets.get(pid)["layout_rows"][0]


def test_saved_mtp_follows_output_pc_availability_and_compatibility(pair):
    request, app, pid, _ = pair
    app.local_model_view = lambda _: {"modules": {}}
    app.remote_module_assets = lambda pc: {"mtp": [
        {"method": "mtp", "arch": "qwen4exp-mtp", "filename": "compatible.gguf"},
        {"method": "mtp", "arch": "other", "filename": "wrong.gguf"},
    ]} if pc == "rear" else {}
    for invalid in ("on", "missing.gguf", "wrong.gguf"):
        with pytest.raises(LocalInferenceError):
            request({"settings": {"mtp-module": invalid}})
    assert not (app.presets.get(pid).get("engine_settings") or {}).get("mtp-module")
    request({"settings": {"distributed_modules": {"mtp": "compatible.gguf"}}})
    app.remote_module_assets = lambda _: None
    request({"settings": {"mtp-module": "compatible.gguf"}})
    with pytest.raises(LocalInferenceError):
        request({"settings": {"distributed_modules": {"mtp": "new.gguf"}}})
    assert app.presets.get(pid)["engine_settings"]["mtp-module"] == "compatible.gguf"
    request({"settings": {"mtp-module": "none"}})
    assert app.presets.get(pid)["engine_settings"]["mtp-module"] == "none"


def test_shared_rank_and_engram_are_saved_to_the_selected_front_only(pair):
    request, app, pid, engram_id = pair
    rank = "rank:" + "a" * 24
    assert request()["modules"]["rank_targets"][0]["options"] == [
        {"id": "auto", "label": "자동"}, {"id": rank, "label": "Compatible rank"},
    ]
    request({"settings": {"distributed_modules": {"engram": {"local": engram_id}, "rank": {"local": rank}}}})
    record = app.presets.get(pid)
    assert record["layout_rows"][0]["expert_rank"] == rank
    assert record["layout_rows"][0]["engram"] == [engram_id]
    assert "expert_rank" not in record["layout_rows"][1] and "engram" not in record["layout_rows"][1]
    assert "private/" not in repr(request())
    request({"settings": {"distributed_modules": {"rank": {"local": "auto"}}}})
    assert app.presets.get(pid)["layout_rows"][0].get("expert_rank") is None
    assert app.presets.get(pid)["layout_rows"][0]["engram"] == [engram_id]


def test_busy_rear_requires_a_new_request_and_not_an_automatic_retry():
    cfg = NativeSplitSettings("fixture", "192.168.1.22", 19549, 36, 16384, b"x" * 32)
    split = ManagerNativeSplit(None, replace(cfg, allow_prepare=True))
    peer = Mock()
    peer.call.side_effect = [{"error": "model not ready"}, {"status": "worker_busy"}]
    split._peer = Mock(return_value=peer)
    with ExitStack() as resources, pytest.raises(StageError, match="다른 모델"):
        split._preflight(resources, prepare_worker=True)
    assert peer.call.call_count == 2
