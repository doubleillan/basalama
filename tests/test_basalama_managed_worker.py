"""Verify app-owned rear lifecycle without launching an engine or reading weights."""
from contextlib import closing, contextmanager
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import managed_worker as managed
from basalama.native_stage import LINK_PROTOCOL, Peer, WorkerServer


KEY = "t" * 48
FRONT = "192.168.100.1"
REAR = "192.168.100.2"


def settings(tmp_path, **fields):
    path = tmp_path / "rear.json"
    path.write_text(json.dumps({"host": REAR, "front_host": FRONT, "port": 19549, **fields}))
    return path


def loopback_listener(monkeypatch):
    addresses = []

    def create(address, adapter, key, *, allowed_host):
        assert address == (REAR, 19549) and allowed_host == FRONT
        server = WorkerServer(("127.0.0.1", 0), adapter, key, allowed_host="127.0.0.1")
        addresses.append(server.server_address)
        return server

    monkeypatch.setattr(managed, "WorkerServer", create)
    return addresses


def test_app_owns_model_free_worker_and_never_prepares_on_peer_request(tmp_path, monkeypatch):
    addresses = loopback_listener(monkeypatch)
    launcher = Mock(side_effect=AssertionError("model preparation is forbidden"))
    monkeypatch.setattr(managed, "prepare", launcher)
    session = SimpleNamespace(reserve_idle_engine=launcher)
    # Even a pinned model must not preload unless explicitly enabled locally.
    cfg = managed.rear_config(settings(tmp_path, model="fixture", cut=36, context=16384), KEY)
    worker = managed.ManagedWorker(session, *cfg)
    with worker.run():
        assert worker.status() == {"phase": "listening", "model_ready": False}
        with closing(Peer(addresses[0], KEY.encode(), timeout=1)) as peer:
            challenge = "a" * 64
            assert peer.call({"op": "hello", "protocol": LINK_PROTOCOL, "challenge": challenge}) == {
                "protocol": LINK_PROTOCOL, "challenge": challenge, "model_ready": False}
            assert peer.call({"op": "describe"}) == {"error": "model not ready"}
            assert "error" in peer.call({"op": "start", "model": "other"})
    assert worker.status() == {"phase": "stopped", "model_ready": False}
    launcher.assert_not_called()


@pytest.mark.parametrize("fail", [False, True])
def test_enabled_local_adapter_preload_is_pinned_and_tears_down_in_order(tmp_path, monkeypatch, fail):
    addresses = loopback_listener(monkeypatch)
    events = []

    @contextmanager
    def reserve():
        events.append("reserve")
        try:
            yield "config", "catalog"
        finally:
            events.append("release")

    @contextmanager
    def prepare(config, options, catalog):
        assert (config, options.model, options.cut, catalog) == ("config", "fixture", 36, "catalog")
        events.append("prepare")
        if fail:
            raise ValueError("synthetic failure")
        yield SimpleNamespace(model_ready=lambda: True, handle=lambda _: {"ready": True})
        events.append("unload")

    monkeypatch.setattr(managed, "prepare", prepare)
    cfg = managed.rear_config(settings(tmp_path, model="fixture", cut=36, context=16384, load_model_on_start=True), KEY)
    worker = managed.ManagedWorker(SimpleNamespace(reserve_idle_engine=reserve), *cfg)
    with worker.run():
        assert worker.status()["phase"] == ("model_failed" if fail else "ready")
        with closing(Peer(addresses[0], KEY.encode(), timeout=1)) as peer:
            msg = peer.call({"op": "describe"})
            assert msg == ({"error": "model not ready"} if fail else {"ready": True})
    assert events == (["reserve", "prepare", "release"] if fail else ["reserve", "prepare", "unload", "release"])


@pytest.mark.parametrize("overrides", [
    {"load_model_on_start": True}, {"load_model_on_start": "true"},
    {"front_host": "8.8.8.8"}, {"front_host": REAR}, {"host": "0.0.0.0"},
])
def test_rear_configuration_rejects_unsafe_bindings_and_unpinned_preload(tmp_path, overrides):
    # Write a dictionary so a duplicate host can actually be tested.
    path = tmp_path / "test.json"
    path.write_text(json.dumps({**{"host": REAR, "front_host": FRONT, "port": 19549}, **overrides}))
    with pytest.raises(ValueError):
        managed.rear_config(path, KEY)
