"""Model-free Chat preset admission: no probe, model check, or worker startup."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import basalama_app  # adds app/chat to the import path
import unified_inference as unified
from basalama import manager_native_split as split


ROUTE = "saved-preset/example"


@pytest.fixture
def fake_chat():
    model = "synthetic-48"
    preset = dict(id="example", name="Split test", model_id=model, context=16384, kv="fp16", spec_mode="off",
                  layout_rows=[dict(pc=pc, model=model, start=lo, end=hi, memory="gpu", gpu=0)
                               for pc, lo, hi in (("local", 0, 36), ("peer", 36, 48))])
    node = dict(id="peer", url="http://192.168.1.22:19542")
    forbidden = Mock(side_effect=AssertionError("listing cannot touch the worker or model"))
    session = SimpleNamespace(reserve_idle_engine=forbidden)
    catalog = SimpleNamespace(get={model: {"id": model, "arch": "qwen4exp", "layers": 48}}.get,
                              refresh=forbidden)
    settings = split.NativeSplitSettings(model, "192.168.1.22", 19549, 36, 16384, b"k" * 32)
    app = SimpleNamespace(session=session, catalog=catalog, cluster=SimpleNamespace(list_nodes=lambda: [node]),
                          presets=SimpleNamespace(list_presets=lambda: [preset]),
                          native_split=split.ManagerNativeSplit(session, settings))
    transport = unified.UnifiedTransport(forbidden)
    transport.runtime = SimpleNamespace(status=lambda: {"loaded_models": [], "profiles": [{"model": model}]})
    with (patch.object(unified, "controller", return_value=app),
          patch.object(split.ManagerNativeSplit, "_model", forbidden),
          patch.object(split.ManagerNativeSplit, "connect", forbidden),
          patch.object(split.ManagerNativeSplit, "check", forbidden),
          patch.object(split.ManagerNativeSplit, "stream_chat", forbidden),
          patch.object(split, "Peer", forbidden),
          patch.object(split, "open_model_reference", forbidden),
          patch.object(split, "NativeStage", forbidden)):
        yield SimpleNamespace(app=app, preset=preset, node=node, transport=transport, forbidden=forbidden)
    forbidden.assert_not_called()


@pytest.mark.parametrize("case,expected", [
    ("pinned", None),
    ("saved-plan", None),
    ("connect-only", "앞단이 연결 확인 전용"),
    ("missing-front", "분산 추론 작업기 미설정"),
    ("missing-peer", "저장된 후단 PC의 등록이 없습니다"),
    ("wrong-cut", "추론 설정과 프리셋이 다릅니다"),
    ("invalid-address", "등록된 후단 PC 주소를 확인하세요"),
])
def test_preset_admission_keeps_valid_layouts_selectable(fake_chat, case, expected):
    f = fake_chat
    settings = f.app.native_split.settings
    if case == "saved-plan":
        f.app.native_split.settings = replace(settings, model=None, cut=0, context=0, allow_prepare=True)
    elif case == "connect-only":
        f.app.native_split.settings = replace(settings, model=None, cut=0, context=0, allow_prepare=False)
    elif case == "missing-front":
        f.app.native_split = None
    elif case == "missing-peer":
        f.node["id"] = "another"
    elif case == "wrong-cut":
        f.app.native_split.settings = replace(settings, cut=32)
    elif case == "invalid-address":
        f.node["url"] = "not a configured address"

    tags = f.transport("/api/tags")
    entry, = tags["saved_presets"]
    assert entry["route"] == ROUTE and entry["cut"] == 36 and entry["layers"] == 48
    assert ROUTE not in [m["name"] for m in tags["models"]]
    if expected is None:
        # A matching front config does not claim readiness or completed inference.
        assert entry["chat_admission"] == {"status": "configured"}
    else:
        assert entry["chat_admission"]["status"] == "blocked"
        assert expected in entry["chat_admission"]["reason"]


def test_bad_layout_remains_listed_with_reason_without_an_execution_route(fake_chat):
    fake_chat.preset["layout_rows"][1]["start"] = 37
    entry, = fake_chat.transport("/api/tags")["saved_presets"]
    assert "route" not in entry
    assert entry["chat_admission"]["status"] == "unsupported"
    assert "레이어 구간" in entry["chat_admission"]["reason"]

