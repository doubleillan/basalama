"""Exercise both sides of the signed link entirely in memory."""
import json
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import native_stage as wire, stage_link as link
from basalama.manager_native_split import ManagerNativeSplit, NativeSplitSettings

KEY = b"private-fixture-key-for-signed-stage"
HOST = "192.168.1.21"
PORT = 19549
ENDPOINT = link.Endpoint(HOST, PORT, KEY)
NONCE = b"x" * 32


class MemorySocket:
    def __init__(self, data=b""):
        self.data = data
        self.sent = []
        self.closed = False

    def settimeout(self, seconds):
        pass

    def setsockopt(self, *args):
        pass

    def recv(self, size):
        size = min(size, 7)
        data, self.data = self.data[:size], self.data[size:]
        return data

    def sendall(self, data):
        self.sent.append(data)

    def close(self):
        self.closed = True


class Loop(MemorySocket):
    """Simulate a single connection with an actual handler and fragmented reads."""
    def __init__(self, worker, key=KEY, corrupt=False):
        super().__init__(struct.pack("!I", 32) + NONCE)
        self.server = SimpleNamespace(worker=worker, key=key, timeout=1,
                                      _peer_diagnostics=wire._WorkerPeerDiagnostics())
        self.corrupt = corrupt

    def sendall(self, data):
        super().sendall(data)
        sock = MemorySocket(data)
        wire._Handler(sock, ("192.168.1.12", 12345), self.server)
        assert sock.sent[0][4:] == NONCE
        self.data = b"".join(sock.sent[1:])
        if self.corrupt:
            self.data = self.data[:4] + bytes([self.data[4] ^ 1]) + self.data[5:]


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    def deny(*args, **kwargs):
        raise AssertionError("unexpected socket or subprocess")

    monkeypatch.setattr(wire.socket, "socket", deny)
    monkeypatch.setattr(wire.socket, "create_connection", deny)
    monkeypatch.setattr(wire.subprocess, "Popen", deny)
    monkeypatch.setattr(wire.secrets, "token_bytes", lambda size: NONCE)
    monkeypatch.setattr(wire.secrets, "token_hex", lambda size: "b" * (size * 2))


def connect(monkeypatch, sock):
    create = Mock(return_value=sock)
    monkeypatch.setattr(wire.socket, "create_connection", create)
    return create


def test_no_model_or_session(monkeypatch):
    sock = Loop(wire.WorkerLink())
    create = connect(monkeypatch, sock)
    settings = NativeSplitSettings.parse({"host": HOST, "port": PORT}, KEY.decode())
    manager = ManagerNativeSplit(None, settings)
    assert manager.connect() == dict(status="model_not_ready", connected=True, authenticated=True,
                                     compatible=True, model_ready=False, executed_layers=False)
    assert set(json.loads(sock.sent[0][36:])) == {"op", "protocol", "challenge"}
    assert KEY not in sock.sent[0] and sock.closed
    with pytest.raises(ValueError):
        manager.generate("private", 1)
    create.assert_called_once_with((HOST, PORT), timeout=5)


@pytest.mark.parametrize("operation", ["describe", "open", "step", "reset", "release", "heartbeat"])
def test_empty_worker_cannot_run_model(operation):
    with pytest.raises(wire.StageError, match="model not ready"):
        wire.WorkerLink().handle({"op": operation})


@pytest.mark.parametrize("method", ["check", "generate"])
def test_preflight_precedes_catalog(monkeypatch, method):
    sock = Loop(wire.WorkerLink())
    connect(monkeypatch, sock)
    settings = NativeSplitSettings("private", HOST, PORT, 32, 512, KEY, allow_prepare=False)
    session = Mock()
    manager = ManagerNativeSplit(session, settings)
    with pytest.raises(wire.StageError, match="모델 미준비"):
        manager.check() if method == "check" else manager.generate("private", 1)
    assert sock.closed and not session.mock_calls


def test_loaded_qwen_with_active_lease(monkeypatch):
    native = Mock(stage=2, shape=dict(lo=32, hi=48, width=51216, context=512), broken=False)
    native.process.poll.return_value = None
    worker = wire.StageWorker(native, "fixture", 48, 32, lease_seconds=300)
    adapter = wire.WorkerLink(worker)
    identity = adapter.handle({"op": "describe"})
    assert identity == worker.identity
    assert adapter.handle(dict(op="open", session="c"*32, id=0, identity=identity)) == {"opened": True}
    before = worker.owner, worker.pos, worker.last_request, worker.lease_until
    connect(monkeypatch, Loop(adapter))
    state = link.probe(ENDPOINT)
    assert state["status"] == "connected" and state["model_ready"] and not state["executed_layers"]
    assert before == (worker.owner, worker.pos, worker.last_request, worker.lease_until)
    native.step.assert_not_called()
    native.reset.assert_not_called()
    native.process.poll.return_value = 1
    with pytest.raises(wire.StageError, match="model not ready"):
        adapter.handle({"op": "describe"})
    connect(monkeypatch, Loop(adapter))
    assert link.probe(ENDPOINT)["status"] == "model_not_ready"


@pytest.mark.parametrize(("fields", "status"), [
    ({"protocol": 2}, "version_mismatch"), ({"protocol": True}, "invalid_reply"),
    ({"model_ready": 1}, "invalid_reply"), ({"challenge": "a"*64}, "invalid_reply"),
    ({"extra": "private"}, "invalid_reply"),
])
def test_bad_signed_reply(monkeypatch, fields, status):
    worker = Mock()
    worker.handle.side_effect = lambda req: {**wire.WorkerLink().handle(req), **fields}
    sock = Loop(worker)
    connect(monkeypatch, sock)
    result = link.probe(ENDPOINT)
    assert result["status"] == status and result["connected"] and not result["compatible"]
    assert result["model_ready"] is None and "private" not in str(result)
    assert sock.closed


def test_bad_reply_mac(monkeypatch):
    connect(monkeypatch, Loop(wire.WorkerLink(), corrupt=True))
    result = link.probe(ENDPOINT)
    assert result["status"] == "authentication_failed" and not result["authenticated"]


def test_bad_request_mac_is_silent(monkeypatch):
    worker = Mock()
    sock = Loop(worker, key=b"other-private-secret"*2)
    connect(monkeypatch, sock)
    result = link.probe(ENDPOINT)
    assert result["status"] == "authentication_unconfirmed" and not result["authenticated"]
    assert sock.closed
    worker.handle.assert_not_called()


def test_connection_refused(monkeypatch):
    create = connect(monkeypatch, None)
    create.side_effect = ConnectionRefusedError()
    result = link.probe(ENDPOINT)
    assert not result["connected"] and result["status"] == "connection_failed"
    create.assert_called_once_with((HOST, PORT), timeout=5)


def test_worker_address_filter():
    server = SimpleNamespace(allowed_host=HOST)
    assert wire.WorkerServer.verify_request(server, None, (HOST, 4321))
    assert not wire.WorkerServer.verify_request(server, None, ("192.168.1.2", 4321))


def test_cli_rejects_extra_targets_and_commands(monkeypatch):
    monkeypatch.setattr(link, "read_settings", lambda _: dict(host=HOST, port=PORT, command=["x"]))
    with pytest.raises(SystemExit):
        link.main(["probe", "fixture"])


def test_cli_probe_without_model(monkeypatch, capsys):
    monkeypatch.setenv("BASALAMA_STAGE_KEY", KEY.decode())
    monkeypatch.setattr(link, "read_settings", lambda _: dict(host=HOST, port=PORT))
    connect(monkeypatch, Loop(wire.WorkerLink()))
    assert link.main(["probe", "fixture"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "model_not_ready"


def test_cli_worker_without_model(monkeypatch):
    monkeypatch.setenv("BASALAMA_STAGE_KEY", KEY.decode())
    monkeypatch.setattr(link, "read_settings", lambda _: dict(host=HOST, port=PORT, front_host="10.0.0.8"))
    monkeypatch.setattr(wire.WorkerServer, "server_bind", lambda self: None)
    monkeypatch.setattr(wire.WorkerServer, "server_activate", lambda self: None)
    monkeypatch.setattr(wire.socket, "socket", Mock())
    called = []
    def serve(server):
        called.append(server.allowed_host)
        assert server.worker.adapter is None
    monkeypatch.setattr(wire.WorkerServer, "serve_forever", serve)
    assert link.main(["worker", "fixture"]) == 0
    assert called == ["10.0.0.8"]


@pytest.mark.parametrize(("layers", "cut", "width"), [(40, 20, 40976), (48, 32, 51216)])
def test_qwen_generation_through_signed_handler(monkeypatch, layers, cut, width):
    import queue
    import threading

    class Pipe(MemorySocket):
        def __init__(self):
            super().__init__()
            self.inbox = queue.Queue()

        def sendall(self, data):
            self.other.inbox.put(data)

        def recv(self, size):
            if not self.data:
                self.data = self.inbox.get(timeout=2)
            data, self.data = self.data[:size], self.data[size:]
            return data

        def close(self):
            self.other.inbox.put(b"")

    front, rear = Pipe(), Pipe()
    front.other, rear.other = rear, front
    native = Mock(stage=2, shape=dict(lo=cut, hi=layers, width=width, context=512), broken=False)
    native.process.poll.return_value = None
    native.step.side_effect = [7, 8]
    worker = wire.StageWorker(native, "fixture", layers, cut, lease_seconds=300)
    server = SimpleNamespace(worker=wire.WorkerLink(worker), key=KEY, timeout=2,
                             _peer_diagnostics=wire._WorkerPeerDiagnostics())
    thread = threading.Thread(target=wire._Handler, args=(rear, ("192.168.1.12", 12345), server), daemon=True)
    thread.start()
    connect(monkeypatch, front)
    peer = wire.Peer(ENDPOINT.address, KEY, timeout=2)
    local = Mock(stage=1, shape=dict(lo=0, hi=cut, width=width, context=512))
    local.step.return_value = "01" * width
    try:
        session = wire.Coordinator(local, peer, "fixture", layers, cut)
        assert list(session.generate([3], 2)) == [7, 8]
        session.reset(release=True)
        assert worker.owner is None and worker.pos == 0
        assert native.step.call_count == local.step.call_count == 2
        native.reset.assert_called_once()
    finally:
        peer.close()
        thread.join(3)
    assert not thread.is_alive()


def test_legacy_worker_does_not_claim_handshake(monkeypatch):
    worker = Mock()
    worker.handle.side_effect = wire.StageError("invalid session")
    connect(monkeypatch, Loop(worker))
    state = link.probe(ENDPOINT)
    assert state["status"] == "unsupported_probe" and not state["compatible"]


@pytest.mark.parametrize("host", ["0.0.0.0", "localhost", "127.0.0.1", "10.1.2.3/24", "192.168.1.5\n"])
def test_no_lookup_or_fallback(host):
    with pytest.raises(ValueError):
        link.Endpoint(host, PORT, KEY)
