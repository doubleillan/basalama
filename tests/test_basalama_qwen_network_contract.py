"""Recorded Qwen native-stage geometries over a synthetic signed wire."""

import hmac
import json
import struct
from types import SimpleNamespace

import pytest

from basalama import native_stage as stage
from basalama.manager_native_split import ManagerNativeSplit, NativeSplitSettings


_KEY = b"synthetic-stage-contract-test-key"
_CHALLENGE = b"n" * 32
_ADDR = ("192.168.0.10", 19549)


def packet(body):
    return struct.pack("!I", len(body)) + body


def reply(value, index):
    body = json.dumps(value, separators=(",", ":")).encode()
    tag = b"A" + struct.pack("!Q", index)
    return packet(hmac.digest(_KEY, _CHALLENGE + tag + body, "sha256") + body)


class MemoryPeer:
    def __init__(self, data):
        self.data = data
        self.sent = []

    def close(self):
        pass

    def settimeout(self, _timeout):
        pass

    def setsockopt(self, *_args):
        pass

    def recv(self, size):
        size = min(size, 7)
        data, self.data = self.data[:size], self.data[size:]
        return data

    def sendall(self, data):
        self.sent.append(data)


def request_bytes(value, index):
    body = json.dumps(value, separators=(",", ":")).encode()
    tag = b"Q" + struct.pack("!Q", index)
    return packet(hmac.digest(_KEY, _CHALLENGE + tag + body, "sha256") + body)


def describe(*, model="synthetic-qfn", layers=48, cut=32, width=51216):
    return dict(protocol=1, model=model, layers=layers, cut=cut, lo=cut, hi=layers, width=width, context=512)


@pytest.fixture(autouse=True)
def no_network_or_subprocess(monkeypatch):
    def unexpected(*_args, **_kwargs):
        raise AssertionError("test must not open a socket or run a subprocess")

    monkeypatch.setattr(stage.socket, "socket", unexpected)
    monkeypatch.setattr(stage.socket, "create_connection", unexpected)
    monkeypatch.setattr(stage.subprocess, "Popen", unexpected)


@pytest.mark.parametrize(("model", "layers", "cut", "width"), [
    ("synthetic-qwen4", 40, 20, 40976),
    ("synthetic-qfn", 48, 32, 51216),
])
def test_signed_describe_and_open_match_qwen_v1(monkeypatch, model, layers, cut, width):
    topology = describe(model=model, layers=layers, cut=cut, width=width)
    wire = MemoryPeer(packet(_CHALLENGE) + reply(topology, 0) + reply({"opened": True}, 1))
    monkeypatch.setattr(stage.socket, "create_connection", lambda *_args, **_kwargs: wire)
    front = SimpleNamespace(stage=1, shape=dict(lo=0, hi=cut, width=width, context=512))
    session = stage.Coordinator(front, stage.Peer(_ADDR, _KEY), model, layers, cut)
    assert wire.sent == [
        request_bytes({"op": "describe"}, 0),
        request_bytes(dict(op="open", session=session.session, id=0, identity=topology), 1),
    ]


@pytest.mark.parametrize("overrides", [
    {"model": "different-base-model"},
    {"protocol": True},
    {"lo": 32.0},
    {"hi": 40},
    {"width": True},
    {"width": 0},
    {"width": stage.MAX_ROW + 1},
    {"extra": "unknown-v1-property"},
])
def test_bad_signed_description_does_not_open_in_manager_or_coordinator(monkeypatch, overrides):
    topology = {**describe(), **overrides}
    wires = [MemoryPeer(packet(_CHALLENGE) + reply(topology, 0)) for _ in range(2)]
    pending = iter(wires)
    monkeypatch.setattr(stage.socket, "create_connection", lambda *_args, **_kwargs: next(pending))
    manager = ManagerNativeSplit(None, NativeSplitSettings("qfn", _ADDR[0], _ADDR[1], 32, 512, _KEY))
    with pytest.raises(stage.StageError, match="일치하지"):
        manager._describe(stage.Peer(_ADDR, _KEY), 48, "synthetic-qfn")
    front = SimpleNamespace(stage=1, shape=dict(lo=0, hi=32, width=51216, context=512))
    with pytest.raises(stage.StageError, match="model or topology mismatch"):
        stage.Coordinator(front, stage.Peer(_ADDR, _KEY), "synthetic-qfn", 48, 32)
    assert [wire.sent for wire in wires] == [[request_bytes({"op": "describe"}, 0)]] * 2


def test_well_formed_width_is_checked_against_native_front(monkeypatch):
    topology = describe(width=40976)
    wire = MemoryPeer(packet(_CHALLENGE) + reply(topology, 0))
    monkeypatch.setattr(stage.socket, "create_connection", lambda *_args, **_kwargs: wire)
    front = SimpleNamespace(stage=1, shape=dict(lo=0, hi=32, width=51216, context=512))
    with pytest.raises(stage.StageError, match="model or topology mismatch"):
        stage.Coordinator(front, stage.Peer(_ADDR, _KEY), "synthetic-qfn", 48, 32)
    assert wire.sent == [request_bytes({"op": "describe"}, 0)]
