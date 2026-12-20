"""Distributed rank tests with synthetic rank files and in-memory workers."""

import struct
from pathlib import Path
from unittest.mock import Mock

import pytest

from basalama import manager_native_split, preset_chat, split_rank
from test_basalama_preset_chat import MODEL, ROUTE, fake_app


def rank_file(tmp_path, layers=48, experts=2):
    source = tmp_path / "synthetic-rank.bin"
    source.write_bytes(b"".join(struct.pack("<ii", layer, expert)
                                for layer in range(layers) for expert in range(experts)))
    return split_rank.modules.inspect_rank_file(source)


def test_rank_reaches_only_front_engine(tmp_path, monkeypatch):
    real_options = manager_native_split.stage_engine_options
    row = rank_file(tmp_path)
    with fake_app() as f, monkeypatch.context() as scoped:
        f.app.catalog.get(MODEL)["expert_count"] = 2
        f.preset["layout_rows"][0]["expert_rank"] = row["id"]
        scoped.setattr(split_rank.modules, "library", lambda catalog: {"rank": [row]})
        wrap = Mock(wraps=real_options)
        scoped.setattr(manager_native_split, "stage_engine_options", wrap)
        with f.app.session.reserve_idle_engine() as (config, _):
            config.cache_dir = tmp_path
        assert preset_chat.resolve(f.app, ROUTE).rank_id == row["id"]
        assert list(preset_chat.stream(f.app, f.payload))[-1]["done"]
        wrap.assert_called_once()
        assert wrap.call_args.kwargs["rear"] is False
        cmd = f.launch.call_args.args[0]
        artifact = Path(cmd[cmd.index("--expert-profile") + 1])
        assert artifact.parent == tmp_path / "native-manager" / "expert-profiles"
        assert artifact.is_file() and f.rear.step.called
        assert f.app.native_split.settings.expert_profile is None


@pytest.mark.parametrize("where,value,experts", [
    (1, ["rank:" + "a"*24], 2),
    (0, "C:/outside.bin", 2),
    (0, ["rank:" + "a"*24], 2),
    (0, False, 2),
    (0, "rank:" + "a"*24, 0),
])
def test_bad_selector_rejected(where, value, experts):
    with fake_app() as f:
        f.app.catalog.get(MODEL)["expert_count"] = experts
        f.preset["layout_rows"][where]["expert_rank"] = value
        with pytest.raises(preset_chat.PresetError, match="전문가 순위"):
            preset_chat.resolve(f.app, ROUTE)


@pytest.mark.parametrize("layers,experts,listed", [(48, 2, False), (48, 3, True), (49, 2, True), (47, 2, True)])
def test_invalid_rank_rejected_before_contacting_worker(tmp_path, monkeypatch, layers, experts, listed):
    row = rank_file(tmp_path, layers, experts)
    with fake_app() as f:
        f.app.catalog.get(MODEL)["expert_count"] = 2
        f.preset["layout_rows"][0]["expert_rank"] = row["id"]
        monkeypatch.setattr(split_rank.modules, "library", lambda catalog: {"rank": [row] if listed else []})
        connect = Mock(side_effect=AssertionError("must not contact worker"))
        monkeypatch.setattr(f.app.native_split, "_peer", connect)
        with pytest.raises(preset_chat.PresetError, match="전문가 순위"):
            list(preset_chat.stream(f.app, f.payload))
        connect.assert_not_called()
        f.launch.assert_not_called()


def test_classic_rear_rank_is_sent_to_worker_preparation():
    with fake_app() as f:
        asset = "rank:" + "a" * 24
        f.preset["layout_rows"][1]["expert_rank"] = asset
        plan = preset_chat.resolve(f.app, ROUTE)
        assert plan.rank_id is None
        assert plan.remote_ranks == (("peer", asset),)
        manager = preset_chat.runtime(f.app, plan)
        assert manager.settings.rear_rank == asset
        assert manager._prepare_request()["expert_rank"] == asset
