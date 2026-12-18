"""Verify app-owned rear lifecycle without launching an engine or reading weights."""
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import replace
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import managed_worker as managed
from basalama.native_stage import LINK_PROTOCOL, Peer, WorkerServer
from basalama.manager_native_split import ManagerNativeSplit
from basalama import preset_chat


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


def test_saved_preset_prepares_only_the_pinned_worker_without_model_files(tmp_path, monkeypatch):
    addresses = loopback_listener(monkeypatch)
    settings_row = settings(tmp_path, model="fixture", cut=36, context=16384, allow_prepare=True)
    cfg = managed.rear_config(settings_row, KEY)
    prepared = Mock(return_value=nullcontext(SimpleNamespace(
        model_ready=lambda: True, handle=lambda _: {"protocol": 1, "model": "fake-pin", "layers": 48,
                                                    "cut": 36, "context": 16384, "lo": 36, "hi": 48, "width": 4})))
    monkeypatch.setattr(managed, "prepare", prepared)
    worker = managed.ManagedWorker(SimpleNamespace(reserve_idle_engine=lambda: nullcontext((0, 1))), *cfg)
    from basalama.manager_stage_config import save_config
    from basalama.manager_native_split import NativeSplitSettings
    front_dir = tmp_path / "front"
    monkeypatch.setenv("BASALAMA_STAGE_KEY", KEY)
    front_row = save_config(front_dir, "front", dict(
        host=REAR, port=19549, model="", cut=0, context=0, kv_cache="fp16", allow_prepare=True), {})
    assert front_row == {"host": REAR, "port": 19549, "allow_prepare": True}
    front = ManagerNativeSplit(None, NativeSplitSettings.from_file(front_dir / "native_front.json"))
    plan = preset_chat.Layout("fixture", "qwen4exp", 48, 36, 16384, "peer", None)
    app = SimpleNamespace(native_split=front, cluster=SimpleNamespace(list_nodes=lambda: [
        {"id": "peer", "url": "http://192.168.100.2:19542"},
    ]))
    split = preset_chat.runtime(app, plan)
    assert (split.settings.model, split.settings.cut, split.settings.context) == ("fixture", 36, 16384)
    monkeypatch.setattr(split, "_peer", lambda: Peer(addresses[0], KEY.encode(), timeout=2))
    with worker.run(), closing(Peer(addresses[0], KEY.encode(), timeout=2)) as peer:
        msg = {"op": "prepare", "model": "fixture", "cut": 36, "context": 16384}
        for invalid in (dict(msg, model="other"), dict(msg, cut=True), dict(msg, context=8192), dict(msg, path="fake")):
            assert "error" in peer.call(invalid)
        with ExitStack() as resources, pytest.raises(Exception, match="모델 미준비"):
            split._preflight(resources)
        prepared.assert_not_called()
        with ExitStack() as resources:
            _, described = split._preflight(resources, prepare_worker=True)
        assert described["model"] == "fake-pin"
        assert peer.call(msg) == {"status": "ready"}
        prepared.assert_called_once()


def test_unpinned_rear_prepares_and_switches_models_on_front_preset_request(tmp_path, monkeypatch):
    addresses = loopback_listener(monkeypatch)
    cfg = managed.rear_config(settings(tmp_path, allow_prepare=True), KEY)
    loaded = []

    @contextmanager
    def fake_prepare(_config, options, _catalog):
        loaded.append((options.model, options.cut, options.context, options.kv_cache))
        desc = {"protocol": 1, "model": f"id:{options.model}", "layers": 48,
                "cut": options.cut, "context": options.context, "lo": options.cut, "hi": 48, "width": 4}
        yield SimpleNamespace(owner=None, model_ready=lambda: True, handle=lambda _: desc)

    monkeypatch.setattr(managed, "prepare", fake_prepare)
    worker = managed.ManagedWorker(SimpleNamespace(reserve_idle_engine=lambda: nullcontext((0, 1))), *cfg)
    with worker.run(), closing(Peer(addresses[0], KEY.encode(), timeout=2)) as peer:
        assert "error" in peer.call({"op": "prepare", "model": "m1", "cut": 36, "context": 16384, "path": "bad"})
        assert peer.call({"op": "prepare", "model": "m1", "cut": 36, "context": 16384})["status"] in ("loading", "ready")
        assert worker.prepared.wait(2)
        assert peer.call({"op": "describe"})["model"] == "id:m1"
        # Switch to a different preset without restarting the rear worker.
        assert peer.call({"op": "prepare", "model": "m2", "cut": 30, "context": 8192})["status"] in ("loading", "ready")
        assert worker.prepared.wait(2)
        assert peer.call({"op": "describe"})["model"] == "id:m2"
    assert loaded == [("m1", 36, 16384, "fp16"), ("m2", 30, 8192, "fp16")]
