import socket
import sys
import threading
import time
from contextlib import contextmanager

import pytest

from basalama import native_stage
from basalama.native_stage import (
    Coordinator, NativeStage, Peer, PipelineCoordinator, PipelinePeer, StageError, StageWorker, WorkerServer,
    frame_read, frame_write, split_sampling,
)

FAKE = """
import base64, sys, time
stage = int(sys.argv[1])
mode = sys.argv[2]
preview = mode == "preview" and stage == 1
if mode == "preview":
    mode = "raw"
print("loading", flush=True)
if preview:
    print("INFO prefill_next=1", flush=True)
caps = f" caps={int(stage == 2)},3" if mode == "batch" else ""
context = 262144 if mode in ("old", "wide", "raw") else 8
if mode == "wide":
    caps = f" caps={int(stage == 2)},32,0,256"
if mode == "raw":
    caps = f" caps={int(stage == 2)},32,0,1024,0,0,0,1"
print(f"STAGE_READY 1 {0 if stage == 1 else 2} {2 if stage == 1 else 4} 2 {context}{caps}", flush=True)
position = 0
increment = 1
for request in sys.stdin.buffer:
    op, *args = request.decode("ascii").split()
    if op == "RESET":
        position = 0
        increment = 1
        print("STAGE_RESET", flush=True)
    elif op in ("BATCH_PREFILL", "BATCH_PREFILL_NEXT") and mode in ("wide", "raw"):
        seg, pos, count, *data = args
        pos, count = int(pos), int(count)
        if op == "BATCH_PREFILL_NEXT":
            hint = int(data[count])
            assert preview and 1 <= hint <= 1024 and len(data) == count + hint + 2
            assert list(map(int, data[count + 1:-1])) == list(range(pos + count, pos + count + hint))
            data = data[:count] + data[-1:]
        assert seg == "0" and position == pos and len(data) == count + 1
        rows = b"".join(int(tok).to_bytes(2, "little") for tok in data[:-1])
        encoded = "raw" if mode == "raw" else "b:" + base64.b64encode(rows).decode()
        if mode == "raw" and stage == 2:
            assert sys.stdin.buffer.read(len(rows)) == rows
        assert data[-1] == ("-" if stage == 1 else encoded)
        position += count
        print(f"STAGE_BATCH_PREFILL {pos} {count} {encoded if stage == 1 else '-'}", flush=True)
        if mode == "raw" and stage == 1:
            sys.stdout.buffer.write(rows)
            sys.stdout.buffer.flush()
    elif op == "PREFILL" and mode == "batch":
        _, pos, count, *data = args
        pos, count = int(pos), int(count)
        assert position == pos
        rows = "".join(f"{int(tok):04x}" for tok in data[:-1])
        assert len(rows) == count * 4 and data[-1] == ("-" if stage == 1 else rows)
        position += count
        print(f"STAGE_PREFILL {pos} {count} {rows if stage == 1 else '-'}", flush=True)
    elif op == "SAMPLE_RUN" and mode == "batch" and stage == 2:
        assert args == ["0.8", "55", "0.9", "0.1", "1.2", "64", "123", "0", "0.3", "-0.4", "0.5", "1.75", "3"]
        increment = 2
        print(f"STAGE_SAMPLER {position}", flush=True)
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
            print(f"STAGE_TOKEN {pos} {token + increment}", flush=True)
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
def connected(remote, *, segments=None):
    worker = StageWorker(remote, "fixture-sha256", 4, 2, segments=segments)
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


@pytest.mark.parametrize("pipeline", [False, True])
def test_batched_prefill_and_sampling_over_signed_transport(monkeypatch, pipeline):
    segments = [(2, 4)] if pipeline else None
    with stage(1, "batch") as local, stage(2, "batch") as remote, connected(remote, segments=segments) as (worker, peer):
        trace = []
        call = peer.call

        def traced(req):
            trace.append(req)
            return call(req)

        monkeypatch.setattr(peer, "call", traced)
        if pipeline:
            stage_peer = PipelinePeer(peer, "fixture-sha256", 4, segments, 8, width=2)
            runner = PipelineCoordinator([(local, 0, 0, 2), (stage_peer, 0, 2, 4)], 4, 8, 2)
        else:
            runner = Coordinator(local, peer, "fixture-sha256", 4, 2)
        step_op = "step_seg" if pipeline else "step"
        settings = split_sampling(dict(temperature=0.8, top_k=55, top_p=0.9, min_p=0.1,
                                       repeat_penalty=1.2, presence_penalty=0.3, frequency_penalty=-0.4,
                                       dry_multiplier=0.5, dry_allowed_length=3, seed=123))
        assert list(runner.generate([1, 2, 3, 4, 5, 6], 3, sampling=settings)) == [8, 10, 12]
        assert [(r["op"], r["pos"]) for r in trace if "pos" in r] == [
            ("prefill", 0), ("prefill", 3), ("sampler", 5), (step_op, 5), (step_op, 6), (step_op, 7),
        ]
        assert trace[2]["tokens"] == [1, 2, 3]
        assert trace[3]["tokens"] == [4, 5]
        assert trace[4]["settings"] == settings
        assert runner.pos == worker.pos == 8
        runner.reset()
        assert list(runner.generate([5], 1)) == [6]
        runner.reset(release=True)


@pytest.mark.parametrize("end, cap", [
    (33, 32), (1025, 32), (65537, 256), (8191, 1024), (8192, 1024), (262143, 1024),
    (1023 * 1024 + 1, 1024),
])
def test_long_prefill_balances_even_the_last_batch(end, cap):
    # A range keeps the geometry check independent of the native fixture's two-byte token IDs.
    prompt = range(end + 1)
    sizes = []
    pos = 0
    for chunk in native_stage._prefill_chunks(prompt, end, cap):
        assert chunk == range(pos, pos + len(chunk))
        sizes.append(len(chunk))
        pos += len(chunk)
    assert len(sizes) == (end + cap - 1) // cap
    assert 1 < min(sizes) <= max(sizes) <= cap and max(sizes) - min(sizes) <= 1
    assert pos == end  # leave the prompt's final token to STEP
    if end == 8191:
        assert sizes == [1024] * 7 + [1023]


@pytest.mark.parametrize("mode, cap", [("wide", 256), ("raw", 1024), ("preview", 1024)])
def test_overlapped_prefill_keeps_signed_frames_in_order(monkeypatch, mode, cap):
    with stage(1, mode) as local, stage(2, mode) as remote, connected(remote) as (worker, peer):
        runner = Coordinator(local, peer, "fixture-sha256", 4, 2)
        runner.overlap_prefill = True
        assert runner.batch_prefill_limit == cap
        call, front = peer.call, local.batch_prefill_segment
        second = threading.Event()
        trace = []
        caller = threading.get_ident()
        hints = []
        assert local.prefill_next == (mode == "preview") and not remote.prefill_next

        def local_batch(seg, pos, tokens, **kwargs):
            if pos > 0:
                second.set()
            hints.append(kwargs.get("next_tokens"))
            return front(seg, pos, tokens, **kwargs)

        def traced(req):
            assert threading.get_ident() == caller
            if req["op"] == "batch_prefill" and req["pos"] == 0:
                assert second.wait(2)
            trace.append(req)
            return call(req)

        monkeypatch.setattr(local, "batch_prefill_segment", local_batch)
        monkeypatch.setattr(peer, "call", traced)
        for length in (cap + 2, 2048, 8192):
            trace.clear()
            hints.clear()
            second.clear()
            prompt = list(range(length))
            assert list(runner.generate(prompt, 2)) == [length, length + 1]
            frames = [r for r in trace if r["op"] == "batch_prefill"]
            assert len(frames) == (length - 2) // cap + 1
            sizes = [len(r["tokens"]) for r in frames]
            assert 1 < min(sizes) <= max(sizes) <= cap and max(sizes) - min(sizes) <= 1
            assert [t for r in frames for t in r["tokens"]] == prompt[:-1]
            assert all("next_tokens" not in r and "preview" not in r for r in frames)
            expected = [r["tokens"] for r in frames[1:]] + [None] if mode == "preview" else [None] * len(frames)
            assert hints == expected
            assert [(r["op"], r["pos"]) for r in trace[len(frames):]] == [
                ("step", length - 1), ("step", length)]
            assert runner.pos == worker.pos == length + 1
            runner.reset()
        runner.reset(release=True)


def test_prefill_preview_is_front_only_and_bounded():
    with stage(1, "preview") as front, stage(1, "raw") as legacy, stage(2, "raw") as rear:
        for native in (legacy, rear):
            with pytest.raises(StageError, match="preview"):
                native.batch_prefill_segment(0, 0, [1], next_tokens=[2])
        for pos, hint in [(0, []), (0, [1] * 1025), (0, [-1]), (front.shape["context"] - 1, [2])]:
            with pytest.raises(StageError):
                front.batch_prefill_segment(0, pos, [1], next_tokens=hint)
        assert front.batch_prefill_segment(0, 0, [1, 2]) == b"\x01\0\x02\0"


@pytest.mark.parametrize("failure", ["lost_reply", "cancel", "front"])
@pytest.mark.parametrize("mode", ["raw", "preview"])
def test_overlapped_prefill_reset_after_interruption(monkeypatch, failure, mode):
    with stage(1, mode) as local, stage(2, "raw") as remote, connected(remote) as (worker, peer):
        runner = Coordinator(local, peer, "fixture-sha256", 4, 2)
        runner.overlap_prefill = True
        call, front = peer.call, local.batch_prefill_segment
        requests = []
        finished = threading.Event()

        def local_batch(seg, pos, tokens, **kwargs):
            if not pos:
                return front(seg, pos, tokens, **kwargs)
            try:
                if failure == "front":
                    raise StageError("front")
                return front(seg, pos, tokens, **kwargs)
            finally:
                finished.set()

        def traced(req):
            result = call(req)
            if req["op"] == "batch_prefill":
                requests.append(req.copy())
                if failure == "lost_reply" and len(requests) == 1:
                    raise StageError("lost_reply")
            return result

        def cancel():
            if failure == "cancel" and requests:
                raise StageError("cancel")

        monkeypatch.setattr(local, "batch_prefill_segment", local_batch)
        monkeypatch.setattr(peer, "call", traced)
        with pytest.raises(StageError, match=failure):
            # The second front task may still have an outstanding preview when the first reply fails.
            list(runner.generate(list(range(3073)), 2, check_cancel=cancel))
        assert finished.is_set() and runner.poisoned and worker.pos == 1024
        assert runner.pos == (0 if failure == "lost_reply" else 1024)
        runner.reset()
        if failure == "lost_reply":
            assert len(requests) == 2 and requests[0] == requests[1]
        assert runner.pos == worker.pos == 0 and not runner.poisoned
        assert list(runner.generate([2, 3], 1)) == [4]
        runner.reset(release=True)
        assert worker.owner is None


def test_overlapped_prefill_falls_back_with_old_worker():
    with stage(1, "raw") as local, stage(2, "old") as remote, connected(remote) as (worker, peer):
        runner = Coordinator(local, peer, "fixture-sha256", 4, 2)
        runner.overlap_prefill = True
        assert runner.batch_prefill_limit == 0 and runner.prefill_limit == 1
        assert list(runner.generate(list(range(45)), 1)) == [45]
        assert runner.pos == worker.pos == 45
        runner.reset(release=True)


def test_binary_prefill_frames_are_bounded_and_authenticated(monkeypatch):
    # Force several fragments, including embedded line endings and zero bytes.
    monkeypatch.setattr(native_stage, "MAX_FRAME", 512)
    msg = dict(op="batch_prefill", id=7, hidden=bytes(range(256)) * 7)
    args = (b"fixture-key", b"n" * 32, b"Q" + bytes(8), 2)

    class Capture:
        def __init__(self):
            self.chunks = []

        def settimeout(self, _):
            pass

        def sendall(self, chunk):
            self.chunks.append(bytes(chunk))

    capture = Capture()
    native_stage.signed_send(capture, msg, *args)
    head, *blocks = capture.chunks
    frames = [b"".join(blocks[i:i+2]) for i in range(0, len(blocks), 2)]
    assert len(frames) == 4 and max(map(len, frames)) == native_stage.MAX_FRAME + 4

    def receive(wire):
        a, b = socket.socketpair()
        with a, b:
            a.sendall(wire)
            a.shutdown(socket.SHUT_WR)
            return native_stage.signed_read(b, *args)

    wire = head + b"".join(frames)
    decoded = receive(wire)
    assert decoded == msg and type(decoded["hidden"]) is bytes
    # Short reads may split a fragment header or its body at any byte. The
    # previous immutable body must remain available for a lost-reply replay.
    class ShortReads:
        def __init__(self, data):
            self.data = memoryview(data)

        def settimeout(self, _):
            pass

        def recv(self, count):
            part = bytes(self.data[:min(count, 7)])
            self.data = self.data[len(part):]
            return part

        def recv_into(self, view):
            part = self.recv(len(view))
            view[:len(part)] = part
            return len(part)

    other = dict(msg, hidden=b"\x00\n\xff" * 321)
    second = Capture()
    native_stage.signed_send(second, other, *args)
    received = native_stage.signed_read(ShortReads(b"".join(second.chunks)), *args)
    assert type(received["hidden"]) is bytes and received == other
    assert decoded == msg
    with pytest.raises(StageError, match="authentication"):
        receive(wire[:-1] + bytes([wire[-1] ^ 1]))
    with pytest.raises(StageError, match="authentication"):
        receive(head + frames[1] + frames[0] + b"".join(frames[2:]))
    with pytest.raises(EOFError):
        receive(wire[:-1])
    monkeypatch.setattr(native_stage, "MAX_BATCH_BYTES", 256)
    with pytest.raises(StageError, match="size out of bounds"):
        receive(wire)


def test_binary_prefill_wrong_size_rejected_before_native_execution():
    with stage(2, "raw") as remote, connected(remote) as (worker, peer):
        assert peer.call(open_request(worker, "a")) == {"opened": True}
        req = dict(op="batch_prefill", session="a" * 32, id=1, seg=0, pos=0, tokens=[1, 2], hidden=b"123")
        assert "error" in peer.call(req)
        assert worker.pos == 0 and not worker.poisoned
        req["hidden"] = b"\x01\0\x02\0"
        assert peer.call(req) == {"hidden": "-"}
        # Reconnecting with the same sequence and size only replays identical bytes.
        peer.close()
        assert "error" in peer.call(dict(req, hidden=b"\x01\0\x03\0"))
        assert peer.call(req) == {"hidden": "-"} and worker.pos == 2


def test_worker_prefill_replay_checks_positions_and_does_not_commit_twice():
    with stage(2, "batch") as remote, connected(remote) as (worker, peer):
        sid = "a" * 32
        assert peer.call(open_request(worker, "a")) == {"opened": True}
        req = dict(op="prefill", session=sid, id=1, seg=0, pos=0, tokens=[2, 3], hidden="00020003")
        assert "error" in peer.call(dict(req, pos=1))
        assert "error" in peer.call(dict(req, tokens=[True, 3]))
        assert peer.call(req) == {"hidden": "-"}
        peer.close()
        assert peer.call(req) == {"hidden": "-"}
        assert worker.pos == 2
        assert peer.call(dict(op="step", session=sid, id=2, pos=2, token=4, hidden="0004")) == {"token": 5}


def test_stage_worker_advertises_wide_batch_prefill_up_to_2048():
    class WidePrefillNative(LeaseNative):
        batch_prefill = 1024

    worker = StageWorker(WidePrefillNative(), "fixture-sha256", 4, 2, lease_seconds=10)
    assert worker.identity["batch_prefill"] == 1024


def test_commit_piggyback_and_mtp_lookup_hybrid_drafts():
    fake_piggy = """
import sys
stage = int(sys.argv[1])
if stage == 1:
    print("STAGE_READY 1 0 2 2 32 caps=0,8,1,512,0,0,1", flush=True)
else:
    print("STAGE_READY 1 2 4 2 32 caps=1,8,1,512,4,1,1", flush=True)
pos = 0
pending = 0
log = []
for raw in sys.stdin:
    parts = raw.split()
    op = parts[0]
    if op == "RESET":
        pos = 0
        pending = 0
        print("STAGE_RESET", flush=True)
    elif op == "BATCH_PREFILL":
        seg, p, n = int(parts[1]), int(parts[2]), int(parts[3])
        assert p == pos
        pos += n
        out = "b:AAAA" * n if stage == 1 else "-"
        if stage == 1:
            import base64
            out = "b:" + base64.b64encode(b"\\x00" * (n * 2)).decode("ascii")
        print(f"STAGE_BATCH_PREFILL {p} {n} {out}", flush=True)
    elif op == "PREFILL":
        seg, p, n = int(parts[1]), int(parts[2]), int(parts[3])
        assert p == pos
        pos += n
        out = ("0001" * n) if stage == 1 else "-"
        print(f"STAGE_PREFILL {p} {n} {out}", flush=True)
    elif op in ("STEP", "COMMIT_STEP"):
        idx = 1
        if op == "COMMIT_STEP":
            seg, keep = int(parts[1]), int(parts[2])
            assert pending > 0 and 1 <= keep <= pending
            pos += keep
            pending = 0
            idx = 3
        p, tok = int(parts[idx]), int(parts[idx + 1])
        assert p == pos and pending == 0
        pos += 1
        if stage == 1:
            print(f"STAGE_HAND {p} {tok:04x}", flush=True)
        else:
            # Emit 1 short MTP draft (11) after predicting 10 so lookup extends 10,11 -> 12,13 from prompt!
            print(f"STAGE_TOKEN {p} 10 DRAFT 1 11", flush=True)
    elif op in ("VERIFY", "COMMIT_VERIFY"):
        idx = 1
        if op == "COMMIT_VERIFY":
            seg, keep = int(parts[1]), int(parts[2])
            assert pending > 0 and 1 <= keep <= pending
            pos += keep
            pending = 0
            idx = 3
        else:
            seg = int(parts[1])
            idx = 2
        p, n = int(parts[idx]), int(parts[idx + 1])
        toks = [int(x) for x in parts[idx + 2: idx + 2 + n]]
        assert p == pos and pending == 0
        pending = n
        if stage == 1:
            # Encode op marker into first byte (1 for COMMIT_VERIFY, 0 for VERIFY) so rear/test can verify piggyback.
            tag = 1 if op == "COMMIT_VERIFY" else 0
            hand = f"{tag:04x}" + "".join(f"{t:04x}" for t in toks[1:])
            print(f"STAGE_VERIFY {p} {n} {hand}", flush=True)
    elif op == "VERIFY_COMMIT":
        seg, p, n = int(parts[1]), int(parts[2]), int(parts[3])
        toks = [int(x) for x in parts[4: 4 + n]]
        hand = parts[4 + n]
        assert p == pos
        # Accept all drafts and emit next token 14, with 1 short MTP draft 15
        picks = toks[1:] + [14]
        keep = n
        pos += keep
        # Encode whether front used COMMIT_VERIFY into draft token if tag==1
        tag = int(hand[:4], 16)
        nxt_draft = 99 if tag == 1 else 15
        picks_s = " ".join(map(str, picks))
        print(f"STAGE_VERIFY_COMMIT {p} {n} {keep} {picks_s} DRAFT 1 {nxt_draft}", flush=True)
    elif op == "COMMIT":
        seg, keep = int(parts[1]), int(parts[2])
        assert pending > 0 and 1 <= keep <= pending
        pos += keep
        pending = 0
        print(f"STAGE_COMMIT {pos}", flush=True)
"""
    front = NativeStage([sys.executable, "-u", "-c", fake_piggy, "1"], 1, 2)
    rear = NativeStage([sys.executable, "-u", "-c", fake_piggy, "2"], 2, 2)
    try:
        with connected(rear, segments=[(2, 4)]) as (_worker, peer):
            stage_peer = PipelinePeer(peer, "fixture-sha256", 4, [(2, 4)], 32, width=2)
            runner = PipelineCoordinator([(front, 0, 0, 2), (stage_peer, 0, 2, 4)], 4, 32, 2)
            stats = {}
            # Prompt contains pattern [10, 11, 12, 13, 9]; after prefill, step predicts 10 + MTP draft [11].
            # With spec_lookup=True and draft_target=3, lookup extends [11] with [12, 13] -> window [10, 11, 12, 13] (n=4)!
            # Window 1 accepts all 3 drafts + emits 14 (total emitted = 1 + 4 = 5).
            # Window 2 runs COMMIT_VERIFY on front (tag == 1 -> rear returns draft 99) and flushes final commit on exit.
            out = list(runner.generate([10, 11, 12, 13, 9], 7, spec_lookup=True, draft_target=3, draft_stats=stats))
            assert out[:5] == [10, 11, 12, 13, 14]
            assert len(out) == 7
            # Window 1 offered 3 drafts (1 MTP + 2 lookup continuation), proving hybrid MTP+lookup worked!
            assert stats["draft_position_counts"][0]["offered"] >= 1
            assert len(stats["draft_position_counts"]) == 3
            # Window 2 used COMMIT_VERIFY on front (so rear saw tag == 1 and drafted 99, which Window 3 or last_mtp_drafts observed)
            assert runner.last_mtp_drafts == [99]
            # Deferred commit was flushed at end of generate(), so front._deferred_commits is empty!
            assert front._deferred_commits == {}
            runner.reset(release=True)
    finally:
        front.close()
        rear.close()

