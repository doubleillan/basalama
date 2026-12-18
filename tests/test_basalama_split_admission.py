"""Synthetic request admission tests; no socket, weight file or GPU process."""
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import manager_native_split as split, preset_chat
from basalama.native_stage import StageError


def setup_front(*, allow=True, local_error=None, engine_present=True):
    events = []
    engine = SimpleNamespace(is_file=lambda: engine_present)

    @contextmanager
    def reserve_idle_engine():
        events.append("reserve")
        if local_error:
            raise local_error
        try:
            yield SimpleNamespace(default_engine_exe=engine), Mock()
        finally:
            events.append("release")

    prepared = False

    def call(request):
        nonlocal prepared
        events.append(request["op"])
        if request["op"] == "describe":
            return {"protocol": 1} if prepared else {"error": "model not ready"}
        assert request == {"op": "prepare", "model": "fixture", "cut": 2, "context": 128}
        prepared = True
        return {"status": "ready"}

    peer = Mock()
    peer.call.side_effect = call
    peer.close.side_effect = lambda: events.append("close peer")
    cfg = split.NativeSplitSettings("fixture", "192.168.1.2", 19549, 2, 128, b"k" * 32, allow_prepare=allow)
    manager = split.ManagerNativeSplit(SimpleNamespace(reserve_idle_engine=reserve_idle_engine), cfg)
    manager._peer = Mock(return_value=peer)
    manager._model = Mock(side_effect=ValueError("fixture stops before any model read"))
    return manager, peer, events


@pytest.mark.parametrize("route", ["manager", "chat"])
def test_local_reservation_precedes_first_prepare(route):
    manager, _, events = setup_front()
    with pytest.raises(ValueError, match="fixture stops before any model read"):
        if route == "manager":
            manager.generate("hello", 1)
        else:
            list(manager.stream_chat([{"role": "user", "content": "hello"}], 1, think=False, plan=object()))
    assert events == ["describe", "reserve", "prepare", "describe", "release", "close peer"]
    manager._model.assert_called_once()


@pytest.mark.parametrize("missing_engine", [False, True])
def test_front_failure_never_prepares_rear(missing_engine):
    manager, _, events = setup_front(
        engine_present=not missing_engine, local_error=None if missing_engine else RuntimeError("local engine busy"),
    )
    with pytest.raises((RuntimeError, ValueError), match="local engine busy|실행 파일"):
        manager.generate("hello", 1)
    assert events == ["describe", "reserve", *(["release"] if missing_engine else []), "close peer"]
    manager._model.assert_not_called()


@pytest.mark.parametrize("route,allow", [("check", True), ("generate", False)])
def test_check_or_disabled_prepare_never_reserves_an_unready_stage(route, allow):
    manager, _, events = setup_front(allow=allow)
    with pytest.raises(StageError, match="모델 미준비"):
        manager.check() if route == "check" else manager.generate("hello", 1)
    assert events == ["describe", "close peer"]
    manager._model.assert_not_called()


def test_cancel_before_prepare_preserved_when_peer_close_fails():
    manager, peer, events = setup_front()
    peer.close.side_effect = OSError("private close failure")

    def cancel():
        if "describe" in events:
            raise InterruptedError("cancel")

    with pytest.raises(InterruptedError, match="^cancel$"):
        list(manager.stream_chat([{"role": "user", "content": "hello"}], 1, think=False, plan=object(), cancel=cancel))
    assert events == ["describe"]
    peer.close.assert_called_once()
    manager._model.assert_not_called()


def test_close_failure_without_another_error_must_not_report_success():
    resource = Mock()
    resource.close.side_effect = OSError("private close failure")
    with pytest.raises(StageError, match="종료를 확인하지 못했습니다") as err:
        with split._close_stage_resource(resource, "fake_close"):
            pass
    assert "private" not in str(err.value)


@pytest.mark.parametrize("override,message", [
    ({"messages": [{"role": "user", "content": " "}]}, "비어 있지 않은"),
    ({"messages": [{"role": "user", "content": "hello", "thinking": []}]}, "텍스트 대화"),
    ({"options": ["bad"]}, "JSON 객체"),
    ({"options": {"temperature": 0.8}}, "출력 길이만"),
    ({"tools": [{"type": "function"}]}, "도구 호출"),
    ({"response_format": {"type": "json_object"}}, "일반 텍스트"),
    ({"continue_final_message": "content"}, "이어쓰기"),
])
def test_invalid_input_does_not_dispatch(monkeypatch, override, message):
    resolve = Mock(return_value=SimpleNamespace(arch="qwen4exp", flash_effort=False, think=False))
    monkeypatch.setattr(preset_chat, "resolve", resolve)
    runtime = Mock(side_effect=AssertionError("invalid input reached runtime"))
    monkeypatch.setattr(preset_chat, "runtime", runtime)
    payload = {"model": "saved-preset/fixture", "messages": [{"role": "user", "content": "hello"}], **override}
    with pytest.raises(preset_chat.PresetError, match=message):
        list(preset_chat.stream(None, payload))
    runtime.assert_not_called()


def test_malformed_saved_peer_address_is_a_preset_error():
    manager, _, _ = setup_front()
    plan = preset_chat.Layout("fixture", "qwen4exp", 4, 2, 128, "peer", None)
    app = SimpleNamespace(native_split=manager, cluster=SimpleNamespace(
        list_nodes=lambda: [{"id": "peer", "url": "http://192.168.1.2:bad"}],
    ))
    with pytest.raises(preset_chat.PresetError, match="등록된 후단 PC 주소를 확인하세요"):
        preset_chat.runtime(app, plan)


def test_connection_only_preset_still_refuses_dispatch():
    manager, _, events = setup_front(allow=False)
    manager.settings = replace(manager.settings, model=None)
    plan = preset_chat.Layout("fixture", "qwen4exp", 4, 2, 128, "peer", None)
    app = SimpleNamespace(native_split=manager, cluster=SimpleNamespace(
        list_nodes=lambda: [{"id": "peer", "url": "http://192.168.1.2:19542"}],
    ))
    with pytest.raises(preset_chat.PresetError, match="연결 확인 전용"):
        preset_chat.runtime(app, plan)
    assert events == []
