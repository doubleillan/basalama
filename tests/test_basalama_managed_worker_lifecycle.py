"""App-owned rear resources release safely on terminal failure and shutdown."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import managed_worker as managed


REQUEST = {"op": "prepare", "model": "fixture", "cut": 4, "context": 256}


def worker_for(reserve, *, preload=False):
    settings = SimpleNamespace(model="fixture", cut=4, context=256, kv_cache="fp16",
                               host="192.168.100.2", port=19549, key=b"x" * 32)
    return managed.ManagedWorker(SimpleNamespace(reserve_idle_engine=reserve), settings,
                                 "192.168.100.1", preload, allow_prepare=True)


class FakeServer:
    """The listener lifecycle only; no real sockets or model files."""
    def __init__(self, *args, **kwargs):
        self.closed = Event()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def serve_forever(self, **kwargs):
        self.closed.wait()

    def shutdown(self):
        self.closed.set()


@pytest.mark.parametrize("cause", ["exit", "broken", "reset"])
def test_terminal_adapter_failure_releases_engine_without_remote_retry(monkeypatch, cause):
    proc = Mock()
    proc.poll.return_value = None
    native = SimpleNamespace(broken=False, process=proc)
    live = SimpleNamespace(native=native, recovery_failed=False, model_ready=lambda: True)
    events = []

    @contextmanager
    def reservation():
        events.append("reserve")
        try:
            yield None, None
        finally:
            events.append("released")

    @contextmanager
    def prepare(*_args):
        events.append("prepare")
        try:
            yield live
        finally:
            events.append("unloaded")

    monkeypatch.setattr(managed, "_REAR_HEALTH_POLL_SECONDS", 0.01)
    monkeypatch.setattr(managed, "WorkerServer", FakeServer)
    prepared = Mock(side_effect=prepare)
    monkeypatch.setattr(managed, "prepare", prepared)
    worker = worker_for(reservation)
    with worker.run():
        worker._prepare_request(REQUEST)
        assert worker.prepared.wait(2)
        assert worker.status() == {"phase": "ready", "model_ready": True}
        if cause == "exit":
            proc.poll.return_value = 1
        elif cause == "broken":
            native.broken = True
        else:
            live.recovery_failed = True
        assert worker._prepare_request(REQUEST) == {"status": "model_failed"}
        worker.loader.join(2)
        assert not worker.loader.is_alive()
        assert worker.status() == {"phase": "model_failed", "model_ready": False}
        assert worker._prepare_request(REQUEST) == {"status": "model_failed"}
        assert events == ["reserve", "prepare", "unloaded", "released"]
        prepared.assert_called_once()


def test_cleanup_waits_for_inflight_frame(monkeypatch):
    in_frame, finish_frame, terminal_poll, unloaded = Event(), Event(), Event(), Event()
    native = SimpleNamespace(broken=False)

    def poll():
        if terminal_poll.is_set():
            return 1
        return None

    native.process = SimpleNamespace(poll=poll)

    def handle(_):
        in_frame.set()
        assert finish_frame.wait(5)
        return {"token": 1}

    live = SimpleNamespace(native=native, recovery_failed=False, model_ready=lambda: True, handle=handle)

    @contextmanager
    def prepare(*_args):
        try:
            yield live
        finally:
            unloaded.set()

    monkeypatch.setattr(managed, "_REAR_HEALTH_POLL_SECONDS", 0.01)
    monkeypatch.setattr(managed, "WorkerServer", FakeServer)
    monkeypatch.setattr(managed, "prepare", prepare)
    worker = worker_for(lambda: nullcontext((None, None)))
    real_replace = worker.link.replace
    trying_detach = Event()

    def detect_detach(value):
        if value is None:
            trying_detach.set()
        real_replace(value)

    monkeypatch.setattr(worker.link, "replace", detect_detach)
    with worker.run(), ThreadPoolExecutor(max_workers=1) as pool:
        worker._prepare_request(REQUEST)
        assert worker.prepared.wait(2)
        result = pool.submit(worker.link.handle, {"op": "step"})
        try:
            assert in_frame.wait(2)
            terminal_poll.set()
            assert trying_detach.wait(2)
            assert not unloaded.is_set()
        finally:
            finish_frame.set()
        assert result.result(2) == {"token": 1}
        assert unloaded.wait(2)
        worker.loader.join(2)
        assert worker.status() == {"phase": "model_failed", "model_ready": False}


def test_duplicate_prepare_and_shutdown_do_not_publish_a_late_model(monkeypatch):
    preparing, finish_prepare, unloaded = Event(), Event(), Event()
    live = SimpleNamespace(model_ready=lambda: True)

    @contextmanager
    def prepare(*_args):
        preparing.set()
        assert finish_prepare.wait(5)
        try:
            yield live
        finally:
            unloaded.set()

    monkeypatch.setattr(managed, "WorkerServer", FakeServer)
    prepared = Mock(side_effect=prepare)
    monkeypatch.setattr(managed, "prepare", prepared)
    worker = worker_for(lambda: nullcontext((None, None)))
    publish = Mock(wraps=worker.link.replace)
    monkeypatch.setattr(worker.link, "replace", publish)

    def finish_after_stop():
        assert worker.stop.wait(5)
        finish_prepare.set()

    finisher = Thread(target=finish_after_stop, daemon=True)
    finisher.start()
    with ThreadPoolExecutor(max_workers=8) as pool:
        with worker.run():
            assert worker._prepare_request(REQUEST) == {"status": "loading"}
            assert preparing.wait(2)
            assert all(reply == {"status": "loading"}
                       for reply in pool.map(worker._prepare_request, [REQUEST] * 24))
            prepared.assert_called_once()
    finisher.join(2)
    assert unloaded.is_set()
    publish.assert_not_called()
    assert not worker.loader.is_alive()
    assert worker.status() == {"phase": "stopped", "model_ready": False}


def test_cannot_enter_a_second_run_or_reactivate_stopped_listener(monkeypatch):
    monkeypatch.setattr(managed, "WorkerServer", FakeServer)
    prepared = Mock(return_value=nullcontext(SimpleNamespace(model_ready=lambda: True)))
    monkeypatch.setattr(managed, "prepare", prepared)
    worker = worker_for(lambda: nullcontext((None, None)), preload=True)
    with worker.run():
        assert worker.status() == {"phase": "ready", "model_ready": True}
        with pytest.raises(RuntimeError, match="already running"), worker.run():
            pytest.fail("nested runner started")
        assert worker.status() == {"phase": "ready", "model_ready": True}
    assert worker.status() == {"phase": "stopped", "model_ready": False}
    with pytest.raises(RuntimeError, match="new listener"), worker.run():
        pytest.fail("closed listener reused")
    assert worker._prepare_request(REQUEST) == {"status": "stopped"}
    prepared.assert_called_once()


def test_failed_thread_start_marks_model_failed_and_releases_waiters(monkeypatch):
    thread = Mock()
    thread.start.side_effect = RuntimeError("synthetic thread failure")
    factory = Mock(return_value=thread)
    monkeypatch.setattr(managed, "Thread", factory)
    reserve = Mock(side_effect=AssertionError("loader did not start"))
    worker = worker_for(reserve)
    worker.phase = "listening"
    assert worker._prepare_request(REQUEST) == {"status": "model_failed"}
    assert worker.prepared.is_set()
    assert worker.loader is None
    assert worker._prepare_request(REQUEST) == {"status": "model_failed"}
    factory.assert_called_once()
    reserve.assert_not_called()

