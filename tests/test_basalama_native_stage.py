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
