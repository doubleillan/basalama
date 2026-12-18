"""Engram routing checks using only synthetic metadata and in-memory stages."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import manager_native_split, preset_chat, split_engram
from test_basalama_preset_chat import MODEL, ROUTE, fake_app


ASSET = "asset:" + "1" * 24
ROW = {"id": ASSET, "label": "synthetic-ple.gguf", "path": "mock-ple", "method": "ple-gguf"}


def select(f):
    f.app.catalog.get(MODEL)["ple"] = {"layers": [1]}
    f.preset["layout_rows"][0]["engram"] = [ASSET]


def test_selected_engram_reaches_front_manifest_not_default_or_rear(monkeypatch):
    with fake_app() as f:
        select(f)
        manifest = Mock(side_effect=lambda *args: nullcontext(SimpleNamespace(manifest_path=Path("mock"))))
        monkeypatch.setattr(split_engram.modules, "library", lambda catalog: {"engram": [ROW]})
        monkeypatch.setattr(split_engram.modules, "check_engram_compatibility", lambda model, row: ("compatible", "mock"))
        monkeypatch.setattr(manager_native_split, "open_model_reference", manifest)
        assert preset_chat.resolve(f.app, ROUTE).engram_id == ASSET
        events = list(preset_chat.stream(f.app, f.payload))
        assert events[-1]["done"]
        manifest.assert_called_once()
        model, table, _ = manifest.call_args.args
        assert not manifest.call_args.kwargs
        assert table == ROW["path"]
        assert model["applied_modules"]["engram"]["id"] == ASSET
        manager_native_split.apply_modules.assert_not_called()
        assert f.rear.step.called


@pytest.mark.parametrize("engram", [None, []])
def test_empty_engram_keeps_existing_auto_selection(engram):
    with fake_app() as f:
        f.preset["layout_rows"][0]["engram"] = engram
        assert preset_chat.resolve(f.app, ROUTE).engram_id is None
        assert list(preset_chat.stream(f.app, f.payload))[-1]["done"]
        manager_native_split.apply_modules.assert_called_once()


@pytest.mark.parametrize("where, value, layers", [
    (1, [ASSET], [1]),
    (0, ["C:/outside.gguf"], [1]),
    (0, [ASSET, ASSET], [1]),
    (0, ["none"], [1]),
    (0, [ASSET], [36]),
    (0, [ASSET], [True]),
    (0, [ASSET], []),
])
def test_bad_placement_or_selector_is_rejected(where, value, layers):
    with fake_app() as f:
        f.app.catalog.get(MODEL)["ple"] = {"layers": layers}
        f.preset["layout_rows"][where]["engram"] = value
        with pytest.raises(preset_chat.PresetError, match="Engram"):
            preset_chat.resolve(f.app, ROUTE)
        f.launch.assert_not_called()


@pytest.mark.parametrize("rows, compatibility", [([], "compatible"), ([ROW], "incompatible"), ([ROW], "unchecked")])
def test_unavailable_asset_rejected_before_worker_connection(monkeypatch, rows, compatibility):
    with fake_app() as f:
        select(f)
        monkeypatch.setattr(split_engram.modules, "library", lambda catalog: {"engram": rows})
        monkeypatch.setattr(split_engram.modules, "check_engram_compatibility", lambda model, row: (compatibility, "avoid path"))
        connect = Mock(side_effect=AssertionError("worker connection not allowed for invalid Engram"))
        monkeypatch.setattr(f.app.native_split, "_peer", connect)
        with pytest.raises(preset_chat.PresetError, match="Engram") as err:
            list(preset_chat.stream(f.app, f.payload))
        assert "avoid path" not in str(err.value)
        connect.assert_not_called()
        f.launch.assert_not_called()
