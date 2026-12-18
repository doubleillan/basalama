import socket
import sys
import threading
import time
from contextlib import contextmanager

import pytest

from basalama.native_stage import (
    Coordinator, NativeStage, Peer, StageError, StageWorker, WorkerServer,
    frame_read, frame_write,
)

FAKE = """
import sys, time
stage = int(sys.argv[1])
mode = sys.argv[2]
print("loading", flush=True)
print(f"STAGE_READY 1 {0 if stage == 1 else 2} {2 if stage == 1 else 4} 2 8", flush=True)
position = 0
for request in sys.stdin:
    op, *args = request.split()
    if op == "RESET":
        position = 0
        print("STAGE_RESET", flush=True)
    elif op == "STEP":
        pos, token = map(int, args[:2])
        if pos != position:
            print("STAGE_ERROR duplicate execution", flush=True)
            continue
        position += 1
        if mode == "stall":
            time.sleep(10)
        elif stage == 1:
            print(f"STAGE_HAND {pos} {token:04x}", flush=True)
        elif int(args[2], 16) == token:
            print(f"STAGE_TOKEN {pos} {token + 1}", flush=True)
        else:
            print("STAGE_ERROR bad hidden state", flush=True)
"""


@contextmanager
def stage(number, mode="normal", timeout=2):
    native = NativeStage([sys.executable, "-u", "-c", FAKE, str(number), mode], number, timeout)
    try:
        yield native
    finally:
        native.close()


@contextmanager
def connected(remote):
    worker = StageWorker(remote, "fixture-sha256", 4, 2)
    with WorkerServer(("127.0.0.1", 0), worker, b"fixture-key", timeout=2) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        peer = Peer(server.server_address, b"fixture-key", timeout=2)
        try:
            yield worker, peer
        finally:
            peer.close()
            server.shutdown()
            thread.join(timeout=2)


def test_round_trip_reset_release_and_reopen():
    with stage(1) as local, stage(2) as remote, connected(remote) as (worker, peer):
        runner = Coordinator(local, peer, "fixture-sha256", 4, 2)
        assert list(runner.generate([1, 5], 3)) == [6, 7, 8]
        assert runner.pos == worker.pos == 4
        runner.reset()
        assert list(runner.generate([2], 3, stop=[3])) == [3]
        runner.reset(release=True)
        assert worker.owner is None
        other = Coordinator(local, peer, "fixture-sha256", 4, 2)
        assert other.step(4) == 5
        other.reset(release=True)


def test_worker_replay_and_rejection():
    with stage(2) as remote, connected(remote) as (worker, peer):
        identity = peer.call({"op": "describe"})
        owner = "a" * 32
        other = "b" * 32
        assert peer.call(dict(op="open", session=owner, id=0, identity=identity)) == {"opened": True}
        assert "error" in peer.call(dict(op="open", session=other, id=0, identity=identity))
        req = dict(op="step", session=owner, id=1, pos=0, token=2, hidden="0002")
        assert "error" in peer.call(dict(req, hidden="zzzz"))
        assert "error" in peer.call(dict(req, pos=1))
        assert peer.call(req) == {"token": 3}
        peer.close()
        assert peer.call(req) == {"token": 3}
        assert "error" in peer.call(dict(req, token=3, hidden="0003"))
        assert worker.pos == 1
        assert peer.call(dict(req, id=2, pos=1)) == {"token": 3}


def test_wrong_model_auth_and_frame_limit():
    with stage(1) as local, stage(2) as remote, connected(remote) as (worker, peer):
        with pytest.raises(StageError, match="topology mismatch"):
            Coordinator(local, peer, "wrong-model", 4, 2)
        wrong = Peer(peer.address, b"wrong", timeout=0.5)
        with pytest.raises(StageError, match="outcome uncertain"):
            wrong.call({"op": "describe"})
        with pytest.raises(StageError, match="requires authentication"):
            WorkerServer(("0.0.0.0", 0), worker, b"")
        one, two = socket.socketpair()
        with one, two:
            frame_write(one, b"abc", 1)
            with pytest.raises(StageError, match="bounds"):
                frame_read(two, 2, 1)


def test_remote_mutation_failure_poisoned_until_reset():
    with stage(1) as local, stage(2, mode="stall", timeout=0.3) as remote:
        with connected(remote) as (worker, peer):
            runner = Coordinator(local, peer, "fixture-sha256", 4, 2)
            with pytest.raises(StageError, match="native step failed"):
                runner.step(1)
            assert runner.poisoned and worker.poisoned
            assert runner.sequence == 2
            with pytest.raises(StageError, match="poisoned"):
                runner.step(2)
            with pytest.raises(StageError, match="restart required"):
                runner.reset()
            assert runner.poisoned and worker.poisoned


class LeaseClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class LeaseNative:
    stage = 2
    shape = {"lo": 2, "hi": 4, "width": 2, "context": 8}

    def __init__(self):
        self.steps = []
        self.reset_calls = 0
        self.fail_reset = False
        self.step_gate = None

    def step(self, pos, token, hidden):
        self.steps.append((pos, token, hidden))
        if self.step_gate is not None:
            self.step_gate()
        return token + 1

    def reset(self):
        self.reset_calls += 1
        if self.fail_reset:
            raise StageError("fixture reset failure")
        self.steps.clear()


def lease_fixture():
    clock = LeaseClock()
    native = LeaseNative()
    worker = StageWorker(native, "fixture-sha256", 4, 2, lease_seconds=10, clock=clock)
    return worker, native, clock


def open_request(worker, name):
    return dict(op="open", session=name * 32, id=0, identity=worker.identity)


def step_request(name, step=1, token=2):
    return dict(op="step", session=name * 32, id=step, pos=step - 1, token=token, hidden=f"{token:04x}")


def test_idle_lease_recovers_lost_open_and_rejects_retired_owner():
    worker, native, clock = lease_fixture()
    first = open_request(worker, "a")
    second = open_request(worker, "b")
    worker.handle(first)  # Pretend the open response never got to the coordinator.
    clock.advance(8)
    assert worker.handle(first) == {"opened": True}  # Exact retry is safe and renews.
    clock.advance(9)
    with pytest.raises(StageError, match="already owned"):
        worker.handle(second)
    clock.advance(1)
    with pytest.raises(StageError, match="already owned"):
        worker.handle(first)
    with pytest.raises(StageError, match="topology mismatch"):
        worker.handle(dict(second, identity={}))
    assert native.reset_calls == 0
    assert worker.handle(second) == {"opened": True}
    assert native.reset_calls == 1
    assert worker.handle(step_request("b", token=4)) == {"token": 5}
    for request in (
        first,
        step_request("a"),
        dict(op="reset", session="a" * 32, id=2),
        dict(op="release", session="a" * 32, id=2),
        dict(op="heartbeat", session="a" * 32),
    ):
        with pytest.raises(StageError):
            worker.handle(request)
    assert worker.owner == "b" * 32 and worker.pos == 1 and worker.last_id == 1
    assert native.steps == [(0, 4, "0004")] and native.reset_calls == 1


def test_inflight_step_outlives_lease_and_lost_reply_is_deduplicated():
    worker, native, clock = lease_fixture()
    worker.handle(open_request(worker, "a"))
    entered = threading.Event()
    unblock = threading.Event()
    contender_started = threading.Event()
    contender_finished = threading.Event()
    replies = []
    takeover_errors = []

    def stall():
        entered.set()
        assert unblock.wait(timeout=3)

    def contender():
        contender_started.set()
        try:
            worker.handle(open_request(worker, "b"))
        except StageError as exc:
            takeover_errors.append(str(exc))
        finally:
            contender_finished.set()

    native.step_gate = stall
    request = step_request("a")
    first = threading.Thread(target=lambda: replies.append(worker.handle(request)), daemon=True)
    other = threading.Thread(target=contender, daemon=True)
    first.start()
    try:
        assert entered.wait(timeout=1)
        clock.advance(11)  # Lease would expire if a native mutation weren't in flight.
        other.start()
        assert contender_started.wait(timeout=1)
        assert not contender_finished.wait(timeout=0.05)
    finally:
        unblock.set()
        first.join(timeout=2)
        if other.ident is not None:
            other.join(timeout=2)
    assert not first.is_alive() and not other.is_alive()
    assert replies == [{"token": 3}]  # Discard it, as if the wire reply were lost.
    assert takeover_errors == ["worker already owned or invalid open"]
    assert native.reset_calls == 0
    assert worker.handle(request) == {"token": 3}
    assert len(native.steps) == 1 and worker.pos == 1
    clock.advance(10)
    assert worker.handle(open_request(worker, "b")) == {"opened": True}
    assert native.reset_calls == 1 and native.steps == []
    with pytest.raises(StageError, match="does not own"):
        worker.handle(request)


def test_valid_progress_and_heartbeat_renew_without_changing_sequence():
    worker, native, clock = lease_fixture()
    worker.handle(open_request(worker, "a"))
    clock.advance(9)
    first = step_request("a")
    worker.handle(first)
    clock.advance(9)
    with pytest.raises(StageError, match="live worker lease"):
        worker.handle(dict(op="heartbeat", session="b" * 32))
    assert worker.handle(dict(op="heartbeat", session="a" * 32)) == {"alive": True}
    assert worker.last_request == first and worker.last_id == 1 and worker.pos == 1
    clock.advance(9)
    assert worker.handle(step_request("a", step=2)) == {"token": 3}
    clock.advance(10)
    with pytest.raises(StageError, match="live worker lease"):
        worker.handle(dict(op="heartbeat", session="a" * 32))
    assert worker.handle(open_request(worker, "b")) == {"opened": True}
    assert native.reset_calls == 1


def test_failed_takeover_reset_keeps_worker_closed_until_restart():
    worker, native, clock = lease_fixture()
    worker.handle(open_request(worker, "a"))
    worker.handle(step_request("a"))
    native.fail_reset = True
    clock.advance(10)
    with pytest.raises(StageError, match="takeover reset failed"):
        worker.handle(open_request(worker, "b"))
    assert worker.owner == "a" * 32 and worker.pos == 1 and worker.poisoned
    assert native.steps == [(0, 2, "0002")]
    native.fail_reset = False
    with pytest.raises(StageError, match="restart required"):
        worker.handle(open_request(worker, "c"))
    assert native.reset_calls == 1


def test_release_retry_stays_idempotent_after_owner_clears():
    worker, native, clock = lease_fixture()
    worker.handle(open_request(worker, "a"))
    release = dict(op="release", session="a" * 32, id=1)
    assert worker.handle(release) == {"reset": True}
    clock.advance(20)
    assert worker.handle(release) == {"reset": True}
    assert native.reset_calls == 1
    assert worker.handle(open_request(worker, "b")) == {"opened": True}
    with pytest.raises(StageError, match="does not own"):
        worker.handle(release)
    assert native.reset_calls == 1


class CleanupFront:
    stage = 1
    shape = {"lo": 0, "hi": 2, "width": 2, "context": 8}

    def __init__(self):
        self.reset_error = None

    def step(self, pos, token):
        return f"{token:04x}"

    def reset(self):
        if self.reset_error:
            raise self.reset_error


class CleanupPeer:
    """An authenticated worker exchange stub with a reply lost after mutation."""

    def __init__(self, worker):
        self.worker = worker
        self.calls = []
        self.drop = None

    def call(self, req):
        self.calls.append(dict(req))
        try:
            value = self.worker.handle(req)
        except StageError as exc:
            return {"error": str(exc)}
        if self.drop is not None and req["op"] == self.drop[0]:
            _, exc = self.drop
            self.drop = None
            raise exc
        return value


def test_recover_lost_release_ack_without_a_new_release():
    worker, native, _ = lease_fixture()
    peer = CleanupPeer(worker)
    runner = Coordinator(CleanupFront(), peer, "fixture-sha256", 4, 2)
    assert runner.step(2) == 3
    peer.drop = ("release", StageError("test lost release reply"))
    with pytest.raises(StageError, match="lost release"):
        runner.reset(release=True)
    assert worker.owner is None and native.reset_calls == 1
    runner.reset(release=True)
    releases = [call for call in peer.calls if call["op"] == "release"]
    assert len(releases) == 2 and releases[0] == releases[1]
    assert runner.closed and runner.pos == 0 and native.reset_calls == 1


def test_recover_lost_reset_ack_without_resetting_again():
    worker, native, _ = lease_fixture()
    peer = CleanupPeer(worker)
    runner = Coordinator(CleanupFront(), peer, "fixture-sha256", 4, 2)
    assert runner.step(2) == 3
    peer.drop = ("reset", StageError("test lost reset reply"))
    with pytest.raises(StageError, match="lost reset"):
        runner.reset()
    runner.reset()
    resets = [call for call in peer.calls if call["op"] == "reset"]
    assert len(resets) == 2 and resets[0] == resets[1]
    assert worker.owner == runner.session and native.reset_calls == 1
    assert runner.step(4) == 5


def test_local_reset_io_failure_does_not_skip_rear_release():
    worker, native, _ = lease_fixture()
    local = CleanupFront()
    runner = Coordinator(local, CleanupPeer(worker), "fixture-sha256", 4, 2)
    local.reset_error = OSError("test front reset I/O failure")
    with pytest.raises(StageError, match="front reset I/O failure"):
        runner.reset(release=True)
    assert worker.owner is None and native.reset_calls == 1
    assert runner.closed and runner.poisoned


def test_open_interrupted_after_rear_acquires_releases_exact_owner():
    worker, native, _ = lease_fixture()
    peer = CleanupPeer(worker)
    peer.drop = ("open", KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        Coordinator(CleanupFront(), peer, "fixture-sha256", 4, 2)
    assert worker.owner is None and native.reset_calls == 1
    _, first, replay, release = peer.calls
    assert replay == first and release == {"op": "release", "id": 1, "session": first["session"]}


def test_expired_owner_can_only_release_until_a_new_owner_takes_over():
    worker, native, clock = lease_fixture()
    worker.handle(open_request(worker, "a"))
    assert worker.handle(step_request("a")) == {"token": 3}
    clock.advance(10)
    with pytest.raises(StageError, match="lease expired"):
        worker.handle(step_request("a", step=2))
    with pytest.raises(StageError, match="does not own"):
        worker.handle(dict(op="release", session="b" * 32, id=2))
    with pytest.raises(StageError, match="out-of-order"):
        worker.handle(dict(op="release", session="a" * 32, id=1))
    release = dict(op="release", session="a" * 32, id=2)
    assert worker.handle(release) == {"reset": True}
    assert worker.owner is None and not native.steps and native.reset_calls == 1
    assert worker.handle(open_request(worker, "b")) == {"opened": True}
    assert worker.handle(step_request("b", token=4)) == {"token": 5}
    with pytest.raises(StageError, match="does not own"):
        worker.handle(release)
    assert worker.owner == "b" * 32 and native.steps == [(0, 4, "0004")]


def test_aborted_step_with_lost_reply_can_be_released_after_lease_expires():
    worker, native, clock = lease_fixture()
    peer = CleanupPeer(worker)
    runner = Coordinator(CleanupFront(), peer, "fixture-sha256", 4, 2)
    peer.drop = ("step", KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        runner.step(2)
    assert runner.poisoned and worker.pos == 1
    clock.advance(10)
    runner.reset(release=True)
    steps = [call for call in peer.calls if call["op"] == "step"]
    assert len(steps) == 2 and steps[0] == steps[1]
    assert worker.owner is None and native.reset_calls == 1 and runner.closed


def test_release_ack_recovery_cannot_reopen_the_retired_session():
    worker, native, _ = lease_fixture()
    peer = CleanupPeer(worker)
    runner = Coordinator(CleanupFront(), peer, "fixture-sha256", 4, 2)
    peer.drop = ("release", StageError("test lost release reply"))
    with pytest.raises(StageError, match="lost release"):
        runner.reset(release=True)
    with pytest.raises(StageError, match="already released"):
        runner.reset()
    assert runner.closed and runner.poisoned and worker.owner is None
    assert native.reset_calls == 1
    assert [call["op"] for call in peer.calls] == ["describe", "open", "release", "release"]


def test_interrupted_exchange_discards_socket_without_another_send(monkeypatch):
    import basalama.native_stage as wire

    class TrackedSocket:
        closed = False

        def close(self):
            self.closed = True

    conn = TrackedSocket()
    peer = Peer(("127.0.0.1", 0), b"test-key")
    peer.sock = conn
    peer.nonce = b"0" * 32
    sends = []
    monkeypatch.setattr(wire, "signed_send", lambda *args: sends.append(args))

    def interrupt(*_):
        raise KeyboardInterrupt()

    monkeypatch.setattr(wire, "signed_read", interrupt)
    with pytest.raises(KeyboardInterrupt):
        peer.call({"op": "step"})
    assert conn.closed and peer.sock is None and len(sends) == 1
