from pathlib import Path
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import residency
from basalama.expert_activity import ExpertActivity, merge_activity, stage_activity
from basalama_app import _local_residency, _save_pc_exec


def _stage(pid, spans, frame):
    activity = ExpertActivity()
    assert activity.feed(frame)
    return SimpleNamespace(process=SimpleNamespace(pid=pid, poll=lambda: None),
                           expert_activity_supported=True, expert_activity=activity, segments=spans)


def test_rear_reports_global_owned_layers_and_merge_does_not_duplicate():
    front = _stage(11, [(0, 2)], "EXPERT_ACTIVITY 2 012301 0:4,2:6")
    rear = _stage(22, [(1, 3)], "EXPERT_ACTIVITY 2 012301 2:9,4:3")
    extra = _stage(23, [(2, 3)], "EXPERT_ACTIVITY 2 012301 4:99")
    local = stage_activity(front, "model")
    remote = stage_activity(rear, "model")
    assert remote["pid"] == 22
    assert [row["layer"] for row in remote["layers"]] == [1, 2]
    combined = merge_activity([("local", local), ("rear", remote), ("other", stage_activity(extra, "other"))])
    assert combined["scope"] == "all"
    assert combined["layer_pcs"] == {0: "local", 1: "local", 2: "rear"}
    assert [row["freq"] for row in combined["layers"]] == [[4, 0], [6, 0], [3, 0]]
    assert merge_activity([("rear", remote)])["session_id"] != combined["session_id"]


def test_managed_rear_is_visible_in_local_monitor_and_placement_is_read_only():
    stage = _stage(22, [(1, 2)], "EXPERT_ACTIVITY 2 0001 3:3")
    worker = SimpleNamespace(
        residency_snapshot=lambda: {"processes": [{"pid": 22, "gpu_bytes": 20, "ram_bytes": 30}]},
        expert_activity=lambda: stage_activity(stage, "model"),
    )
    session = SimpleNamespace(residency_snapshot=lambda: {"processes": []},
                              expert_activity=lambda: {"supported": False})
    result = _local_residency(SimpleNamespace(session=session, native_worker=worker), placement=True)
    process = result["processes"][0]
    assert process["pid"] == 22
    assert process["placement"]["read_only"]
    assert process["placement"]["reconciliation"] == {"os_ram_bytes": 30, "os_gpu_bytes": 20}
    assert process["placement"]["rows"][0]["peer_experts"] == [1]


def test_allocator_bytes_are_reconciled_against_separate_process_metrics():
    stage = _stage(22, [(0, 1)], "EXPERT_ACTIVITY 2 00 -")
    stage.expert_activity.feed_cards("0000:03:00.0/2/-/100/250")
    activity = stage_activity(stage, "model")
    result = residency.placement_view({"processes": [{"pid": 22, "gpu_bytes": 600 << 20}]}, activity)
    placement = result["processes"][0]["placement"]
    assert [(row["kind"], row["gpu_bytes"]) for row in placement["rows"]] == [
        ("layers", 100 << 20), ("kv", 250 << 20), ("common", 250 << 20),
    ]
    assert placement["reconciliation"]["os_gpu_bytes"] == 600 << 20
    assert placement["sampled_at"] == activity["sampled_at"]


def test_register_capture_and_read_back_rank(tmp_path):
    config = SimpleNamespace(models_dir=tmp_path / "models", modules_dir=tmp_path / "attachments")
    catalog = SimpleNamespace(config=config)
    original = tmp_path / "ranks.bin"
    original.write_bytes(struct.pack("<8i", 0, 1, 0, 0, 1, 0, 1, 1))
    registered = residency.register_rank(catalog, str(original))
    assert Path(registered["path"]).parent == config.modules_dir / "rank"
    sliced = residency.rank_view(Path(registered["path"]), [(0, 1)])
    assert sliced["orders"] == {"0": [1, 0]}
    original.write_bytes(b"invalid!")
    with pytest.raises(ValueError):
        residency.register_rank(catalog, str(original))
    sample = stage_activity(_stage(22, [(0, 2)], "EXPERT_ACTIVITY 2 3230 0:9"), "model")
    model = {"id": "model", "arch": "qwen4exp", "layers": 2, "expert_count": 2}
    captured = residency.capture_rank(catalog, model, sample)
    assert residency.rank_view(Path(captured["path"]), ())["orders"] == {"0": [1, 0], "1": [1, 0]}
    assert residency.capture_rank(catalog, {**model, "layers": 3}, sample) is None


def test_manager_settings_validate_active_model_and_defer_reload():
    model = {"id": "model", "arch": "qwen4exp"}
    controller = SimpleNamespace(
        session=SimpleNamespace(status=lambda: {"loaded": True, "model": "model"}),
        catalog=SimpleNamespace(get=lambda _: model),
        get_saved_model_settings=lambda _: {},
        application_model_settings=Mock(),
    )
    for body in ({"pc": "peer", "model": "model", "values": {}},
                 {"pc": "local", "model": "previous", "values": {}},
                 {"pc": "local", "model": "model", "values": {"ram-margin-gib": float("inf")}}):
        with pytest.raises(ValueError):
            _save_pc_exec(controller, body)
    controller.application_model_settings.assert_not_called()
    result = _save_pc_exec(controller, {"pc": "local", "model": "model", "values": {"ram-margin-gib": 4.5}})
    assert result["live_applied"] is False
    controller.application_model_settings.assert_called_once_with({
        "model": "model", "defer_reload": True,
        "settings": {"threads": None, "ram-margin-gib": 4.5, "vram-margin-gib": None,
                     "ram-margin": True, "vram-margin": None},
    })


def test_expert_pool_accounted_once_including_rounding_and_unused_slots():
    stage = _stage(22, [(0, 2)], "EXPERT_ACTIVITY 2 0002 -")
    stage.expert_activity.feed_cards("0000:03:00.0/7/-/100/5")
    view = residency.placement_view({"processes": [{"pid": 22, "gpu_bytes": 125 << 20}]},
                                    stage_activity(stage, "model"))
    rows = view["processes"][0]["placement"]["rows"]
    assert sum(row["gpu_bytes"] for row in rows) == 125 << 20
    assert sum(row["gpu_bytes"] for row in rows if row["kind"] == "layers") == 100 << 20
    free = next(row for row in rows if row["part"] == "expert_cache_free")
    assert free["expert_slots"] == 4
    assert free["gpu_bytes"] == round((100 << 20) * 4 / 7)

def test_peer_cards_do_not_duplicate_allocator_or_module_bytes():
    stage = _stage(22, [(0, 1)], "EXPERT_ACTIVITY 2 01 -")
    stage.expert_activity.feed_cards("0000:03:00.0/1/-/50/5;0000:04:00.0/1/-/50/-")
    process = {"pid": 22, "gpu_bytes": 120 << 20, "components": [
        {"kind": "layers"}, {"kind": "mtp", "gpu_bytes": 10 << 20},
    ]}
    view = residency.placement_view({"processes": [process]}, stage_activity(stage, "model"))
    rows = view["processes"][0]["placement"]["rows"]
    assert sum(row.get("gpu_bytes") or 0 for row in rows) == 120 << 20
    assert rows[0]["peer_experts"] == [1]
    assert next(row for row in rows if row["kind"] == "common")["gpu_bytes"] == 5 << 20


def test_missing_allocator_does_not_invent_expert_sizes():
    stage = _stage(22, [(0, 1)], "EXPERT_ACTIVITY 2 02 -")
    view = residency.placement_view({"processes": [{"pid": 22, "gpu_bytes": 500, "ram_bytes": 600}]},
                                    stage_activity(stage, "model"))
    expert, common = view["processes"][0]["placement"]["rows"]
    assert expert["gpu_bytes"] is None and expert["ram_allocated_bytes"] is None
    assert (common["gpu_bytes"], common["ram_bytes"]) == (500, 600)
