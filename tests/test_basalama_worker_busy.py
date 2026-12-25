"""Exercise the local reservation lifecycle without launching an engine."""
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import managed_worker as managed
from basalama.native_stage import StageError


def test_busy_reservation_can_retry_only_after_cooldown_and_explicit_request(monkeypatch):
    now = Mock(return_value=100.0)
    monkeypatch.setattr(managed, "time", SimpleNamespace(monotonic=now))
    reserve = Mock(side_effect=[RuntimeError("reserved locally"), nullcontext((0, 1))])
    prepare = Mock(return_value=nullcontext(SimpleNamespace(model_ready=lambda: True)))
    monkeypatch.setattr(managed, "prepare", prepare)
    settings = SimpleNamespace(model="fixture", cut=4, context=256, kv_cache="fp16")
    worker = managed.ManagedWorker(SimpleNamespace(reserve_idle_engine=reserve), settings,
                                   "127.0.0.1", preload=False, allow_prepare=True)
    worker.phase = "listening"
    msg = {"op": "prepare", "model": "fixture", "cut": 4, "context": 256}
    try:
        worker._prepare_request(msg)
        worker.loader.join(timeout=2)
        assert worker.status() == {"phase": "worker_busy", "model_ready": False}
        assert worker._prepare_request(msg) == {"status": "worker_busy"}
        now.return_value += managed._BUSY_RETRY_SECONDS
        reserve.assert_called_once()
        prepare.assert_not_called()
        worker._prepare_request(msg)
        assert worker.prepared.wait(timeout=2)
        assert worker.status() == {"phase": "ready", "model_ready": True}
        assert reserve.call_count == 2
        prepare.assert_called_once()
    finally:
        worker.stop.set()
        if worker.loader is not None:
            worker.loader.join(timeout=2)


def test_runtime_error_after_reservation_does_not_allow_native_prepare_retry(monkeypatch):
    @contextmanager
    def bad_prepare(*_args):
        raise RuntimeError("synthetic engine error")
        yield  # pragma: no cover

    prepare = Mock(side_effect=bad_prepare)
    reserve = Mock(return_value=nullcontext((0, 1)))
    monkeypatch.setattr(managed, "prepare", prepare)
    settings = SimpleNamespace(model="fixture", cut=4, context=256, kv_cache="fp16")
    worker = managed.ManagedWorker(SimpleNamespace(reserve_idle_engine=reserve), settings,
                                   "127.0.0.1", preload=False, allow_prepare=True)
    worker.phase = "listening"
    msg = {"op": "prepare", "model": "fixture", "cut": 4, "context": 256}
    worker._prepare_request(msg)
    worker.loader.join(timeout=2)
    assert worker._prepare_request(msg) == {"status": "model_failed"}
    reserve.assert_called_once()
    prepare.assert_called_once()


@pytest.mark.parametrize("cache", ["fp16", "fp8"])
def test_prepare_accepts_only_the_locally_pinned_kv_format(cache):
    settings = SimpleNamespace(model="fixture", cut=4, context=256, kv_cache=cache)
    worker = managed.ManagedWorker(None, settings, "127.0.0.1", preload=False, allow_prepare=True)
    worker._schedule = Mock()
    msg = {"op": "prepare", "model": "fixture", "cut": 4, "context": 256}
    valid = msg if cache == "fp16" else dict(msg, kv_cache=cache)
    invalid = (dict(msg, kv_cache="fp16"), dict(msg, kv_cache="fp8")) if cache == "fp16" else (
        msg, dict(msg, kv_cache="fp16"))
    for request in invalid:
        with pytest.raises(StageError, match="model or topology mismatch"):
            worker._prepare_request(request)
    worker._schedule.assert_not_called()
    worker._prepare_request(valid)
    worker._schedule.assert_called_once()


def test_prepare_unloads_idle_solo_model_before_reserving_rear_engine(monkeypatch):
    solo_loaded = {"value": True}

    def unload_solo_if_idle():
        solo_loaded["value"] = False
        return True

    @contextmanager
    def reserve_idle_engine():
        if solo_loaded["value"]:
            raise RuntimeError("solo still loaded")
        yield (0, 1)

    prepare = Mock(return_value=nullcontext(SimpleNamespace(model_ready=lambda: True)))
    monkeypatch.setattr(managed, "prepare", prepare)
    settings = SimpleNamespace(model="fixture", cut=4, context=256, kv_cache="fp16")
    session = SimpleNamespace(unload_solo_if_idle=unload_solo_if_idle,
                              reserve_idle_engine=reserve_idle_engine)
    worker = managed.ManagedWorker(session, settings, "127.0.0.1", preload=False, allow_prepare=True)
    worker.phase = "listening"
    msg = {"op": "prepare", "model": "fixture", "cut": 4, "context": 256}
    try:
        worker._prepare_request(msg)
        assert worker.prepared.wait(timeout=2)
        assert worker.status() == {"phase": "ready", "model_ready": True}
        assert solo_loaded["value"] is False
        prepare.assert_called_once()
    finally:
        worker.stop.set()
        if worker.loader is not None:
            worker.loader.join(timeout=2)
