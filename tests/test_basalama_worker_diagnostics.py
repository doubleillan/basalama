"""Test worker diagnostics over memory only: no sockets, subprocesses or models."""
import errno
import hmac
import json
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import native_stage as stage


KEY = b"PRIVATE-TEST-SIGNING-KEY"
NONCE = b"PRIVATE-NONCE".ljust(32, b"!")
ADDRESS = ("203.0.113.77", 54809)
BODY = b'{"op":"describe","probe":"PRIVATE-PROMPT"}'
REPLY = {"ok": True, "marker": "PRIVATE-REPLY"}


class MemoryWire:
    def __init__(self, incoming, *, setup_error=None, read_error=None, write_error_at=None):
        self.incoming = incoming
        self.setup_error = setup_error
        self.read_error = read_error
        self.write_error_at = write_error_at
        self.sent = []

    def setsockopt(self, *args):
        if self.setup_error is not None:
            raise self.setup_error

    def settimeout(self, _seconds):
        pass

    def recv(self, size):
        if self.read_error is not None:
            raise self.read_error
        # Split reads deliberately, so partial read accounting matters.
        size = min(size, 7)
        out, self.incoming = self.incoming[:size], self.incoming[size:]
        return out

    def sendall(self, data):
        if len(self.sent) == self.write_error_at:
            raise OSError(errno.ECONNRESET, "PRIVATE-OS-MESSAGE")
        self.sent.append(data)


def packet(payload):
    return struct.pack("!I", len(payload)) + payload


def signed_packet(body, direction=b"Q", key=KEY, index=0):
    mac = hmac.digest(key, NONCE + direction + struct.pack("!Q", index) + body, "sha256")
    return packet(mac + body)


@pytest.fixture(autouse=True)
def memory_only(monkeypatch):
    def unexpected(*_args, **_kwargs):
        raise AssertionError("external execution or socket creation attempted")

    monkeypatch.setattr(stage.socket, "socket", unexpected)
    monkeypatch.setattr(stage.socket, "create_connection", unexpected)
    monkeypatch.setattr(stage.subprocess, "Popen", unexpected)
    monkeypatch.setattr(stage.secrets, "token_bytes", lambda _n: NONCE)
    monkeypatch.setenv("BASALAMA_STAGE_TRACE", "1")


def exercise(wire, *, diagnostics=None, worker_error=None):
    worker = Mock()
    worker.handle.return_value = REPLY
    worker.handle.side_effect = worker_error
    server = SimpleNamespace(key=KEY, timeout=1, worker=worker,
                             _peer_diagnostics=diagnostics or stage._WorkerPeerDiagnostics())
    stage._Handler(wire, ADDRESS, server)
    return worker


def read_events(capsys):
    capture = capsys.readouterr()
    assert capture.out == ""
    raw = capture.err
    for value in ("PRIVATE", ADDRESS[0], "Traceback"):
        assert value not in raw
    events = [json.loads(line) for line in raw.splitlines()]
    for event in events:
        assert event.keys() == {"phase", "state", "pid", "monotonic_ns"}
        assert ADDRESS[1] not in event.values()
    return events


def diagnostic_events(events):
    return [(event["phase"].removeprefix("worker_peer_"), event["state"]) for event in events]


def test_signed_reply_and_quiet_normal_disconnect(capsys):
    second = b'{"op":"describe","probe":"PRIVATE-SECOND"}'
    wire = MemoryWire(signed_packet(BODY) + signed_packet(second, index=1))
    worker = exercise(wire)
    assert [call.args for call in worker.handle.call_args_list] == [
        (json.loads(BODY),), (json.loads(second),)
    ]
    reply_body = json.dumps(REPLY, separators=(",", ":")).encode()
    assert wire.sent == [packet(NONCE), signed_packet(reply_body, b"A"),
                         signed_packet(reply_body, b"A", index=1)]
    assert read_events(capsys) == []


def test_authenticated_domain_error_remains_a_signed_reply(capsys):
    wire = MemoryWire(signed_packet(BODY))
    exercise(wire, worker_error=stage.StageError("PRIVATE-DOMAIN-ERROR"))
    assert wire.sent == [packet(NONCE), signed_packet(b'{"error":"PRIVATE-DOMAIN-ERROR"}', b"A")]
    assert read_events(capsys) == []


@pytest.mark.parametrize(("wire_factory", "phase", "reason"), [
    (lambda: MemoryWire(signed_packet(BODY, key=b"PRIVATE-WRONG-KEY")),
     "request_read", "authentication"),
    (lambda: MemoryWire(struct.pack("!I", 0)), "request_read", "framing"),
    (lambda: MemoryWire(struct.pack("!I", stage.MAX_FRAME + 1)), "request_read", "framing"),
    (lambda: MemoryWire(packet(b"x" * 32)), "request_read", "framing"),
    (lambda: MemoryWire(signed_packet(b"PRIVATE-MALFORMED-JSON")),
     "request_read", "framing"),
    (lambda: MemoryWire(signed_packet(b"\xffPRIVATE-MALFORMED-UNICODE")),
     "request_read", "framing"),
    (lambda: MemoryWire(signed_packet(b'["PRIVATE-NON-OBJECT"]')), "request_read", "framing"),
    (lambda: MemoryWire(b""), "request_read", "eof"),
    (lambda: MemoryWire(b"\x00\x00"), "request_read", "eof"),
    (lambda: MemoryWire(b"", read_error=TimeoutError("PRIVATE-TIMEOUT")),
     "request_read", "timeout"),
    (lambda: MemoryWire(b"", setup_error=OSError(errno.EINVAL, "PRIVATE-SETUP-FAILURE")),
     "socket_setup", "socket"),
    (lambda: MemoryWire(b"", write_error_at=0), "challenge_send", "socket"),
    (lambda: MemoryWire(signed_packet(BODY), write_error_at=1),
     "response_send", "socket"),
])
def test_transport_failures_are_classified_without_payload(wire_factory, phase, reason, capsys):
    wire = wire_factory()
    worker = exercise(wire)
    if phase != "response_send":
        worker.handle.assert_not_called()
    assert wire.sent == ([] if phase in {"socket_setup", "challenge_send"} else [packet(NONCE)])
    assert diagnostic_events(read_events(capsys)) == [(phase, reason)]


@pytest.mark.parametrize("partial", [b"\x00\x00", struct.pack("!I", 48) + b"x"])
def test_partial_frame_is_not_suppressed_after_a_successful_reply(partial, capsys):
    wire = MemoryWire(signed_packet(BODY) + partial)
    worker = exercise(wire)
    worker.handle.assert_called_once_with(json.loads(BODY))
    assert len(wire.sent) == 2
    assert diagnostic_events(read_events(capsys)) == [("request_read", "eof")]


@pytest.mark.parametrize("error", [ValueError("PRIVATE-HANDLER-DETAIL"),
                                  OSError(errno.EIO, "PRIVATE-PIPE-ERROR"),
                                  TimeoutError("PRIVATE-LOCAL-TIMEOUT")])
def test_internal_handler_exception_gets_a_safe_category(error, capsys):
    wire = MemoryWire(signed_packet(BODY))
    exercise(wire, worker_error=error)
    assert wire.sent == [packet(NONCE)]
    assert diagnostic_events(read_events(capsys)) == [("request_handle", "handler")]


def test_failed_log_sink_does_not_change_the_disconnect(monkeypatch, capsys):
    sink = Mock(side_effect=RuntimeError("PRIVATE-SINK-ERROR"))
    monkeypatch.setattr(stage, "mark", sink)
    wire = MemoryWire(signed_packet(BODY, key=b"PRIVATE-WRONG-KEY"))
    worker = exercise(wire)
    worker.handle.assert_not_called()
    assert wire.sent == [packet(NONCE)]
    sink.assert_called_once_with("worker_peer_request_read", "authentication")
    assert read_events(capsys) == []


def test_repeated_failures_are_capped_without_suppressing_other_reasons(capsys):
    diag = stage._WorkerPeerDiagnostics()
    for _ in range(16):
        exercise(MemoryWire(signed_packet(BODY, key=b"PRIVATE-WRONG-KEY")), diagnostics=diag)
    exercise(MemoryWire(b"\x00\x00"), diagnostics=diag)
    assert diagnostic_events(read_events(capsys)) == [
        ("request_read", "authentication"),
    ] * 4 + [("request_read", "eof")]


def test_transport_failure_is_quiet_without_opt_in(monkeypatch, capsys):
    monkeypatch.delenv("BASALAMA_STAGE_TRACE")
    exercise(MemoryWire(signed_packet(BODY, key=b"PRIVATE-WRONG-KEY")))
    assert read_events(capsys) == []
