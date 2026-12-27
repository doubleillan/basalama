"""Stage framing and cache coherency with synthetic rows and no network/GPU."""
from io import BytesIO
from types import SimpleNamespace

import pytest

from basalama.deepseek_handoff import DeepseekHandoff
from basalama import native_stage as wire


class MemoryFrame(BytesIO):
    def settimeout(self, seconds):
        pass

    sendall = BytesIO.write
    recv = BytesIO.read


class SignedPeer:
    def __init__(self, link):
        self.link = link
        self.requests = []
        self.drop_step = False
        self.extra_step = False

    @staticmethod
    def frame(value, tag):
        frame = MemoryFrame()
        key, nonce = bytes(range(32)), bytes(reversed(range(32)))
        wire.signed_send(frame, value, key, nonce, tag, 5)
        frame.seek(0)
        return wire.signed_read(frame, key, nonce, tag, 5)

    def call(self, req):
        index = len(self.requests).to_bytes(8, "big")
        req = self.frame(req, b"Q" + index)
        self.requests.append(req)
        try:
            reply = self.link.handle(req)
        except wire.StageError as exc:
            reply = {"error": str(exc)}
        if req["op"] == "step":
            if self.drop_step:
                self.drop_step = False
                raise wire.StageError("peer outcome uncertain")
            if self.extra_step:
                reply = dict(reply, extra=True)
        return self.frame(reply, b"A" + index)


class Endpoint:
    def __init__(self, role, layout, *, width=None):
        self.stage = role
        self.shape = {"lo": 0 if role == 1 else layout.cut, "hi": layout.cut if role == 1 else 40,
                      "width": layout.payload_bytes if width is None else width, "context": layout.context}
        self.broken = False
        self.process = SimpleNamespace(poll=lambda: None)
        self.layout = layout
        self.calls = []
        self.pos = 0
        self.return_bad_token = False

    def payload(self, pos, token):
        layout = self.layout
        tail = bytes([pos + 0xb0]) * layout.cache_bytes
        return layout.encode(bytes([token]) * layout.residual_bytes, bytes([pos]) * layout.previous_mix_bytes, cache=tail)

    def step(self, pos, token, hidden="-"):
        assert pos == self.pos
        expected = self.payload(pos, token).hex()
        self.calls.append((pos, token, hidden))
        self.pos += 1
        if self.stage == 1:
            assert hidden == "-"
            return expected
        assert hidden == expected
        return False if self.return_bad_token else token + 1

    def reset(self):
        self.pos = 0


def rig(cut, *, rear_width=None):
    layout = DeepseekHandoff(0, 1, 1024, cut)
    front, rear = Endpoint(1, layout), Endpoint(2, layout, width=rear_width)
    worker = wire.StageWorker(rear, layout.wire_layout, 40, cut)
    peer = SignedPeer(wire.WorkerLink(worker))
    return layout, front, rear, worker, peer


@pytest.mark.parametrize("cut", range(1, 40))
def test_mutated_rear_with_lost_reply_is_deduplicated_before_reset(cut):
    layout, front, rear, worker, peer = rig(cut)
    run = wire.Coordinator(front, peer, layout.wire_layout, 40, cut)
    peer.drop_step = True
    with pytest.raises(wire.StageError, match="outcome uncertain"):
        run.step(1)
    lost = peer.requests[-1]
    assert len(lost["hidden"]) == 2 * layout.payload_bytes
    assert run.poisoned and run.pos == 0 and front.pos == rear.pos == worker.pos == 1
    with pytest.raises(wire.StageError, match="closed or poisoned"):
        run.step(2)
    run.reset()
    assert peer.requests[-2] == lost and peer.requests[-1]["op"] == "reset"
    assert len(front.calls) == len(rear.calls) == 1
    assert run.pos == front.pos == rear.pos == worker.pos == 0
    assert run.step(6) == 7
    run.reset(release=True)
    assert worker.owner is None and run.closed and front.pos == rear.pos == 0


def test_cut31_does_not_open_a_wrong_width_worker():
    layout, front, rear, worker, peer = rig(31, rear_width=82016)
    with pytest.raises(wire.StageError, match="topology mismatch"):
        wire.Coordinator(front, peer, layout.wire_layout, 40, 31)
    assert [request["op"] for request in peer.requests] == ["describe"]
    assert worker.owner is None and not (front.calls or rear.calls)


def test_replay_requires_typed_fields_and_exact_signed_row():
    layout, front, rear, worker, peer = rig(31)
    run = wire.Coordinator(front, peer, layout.wire_layout, 40, 31)
    assert run.step(1) == 2
    req = peer.requests[-1]
    before = worker.lease_until
    for altered in (dict(req, id=1.0), dict(req, pos=False), dict(req, token=True),
                    dict(req, hidden=req["hidden"][:2 * 82016]), dict(req, hidden="!!" + req["hidden"][2:]),
                    dict(req, hidden="ff" + req["hidden"][2:]), dict(req, unknown=0)):
        assert "error" in peer.call(altered)
    assert worker.lease_until == before and worker.pos == rear.pos == 1
    assert peer.call(req) == {"token": 2}
    assert len(rear.calls) == 1
    run.reset(release=True)


def test_missing_or_invalid_step_reply_never_commits_front_position():
    layout, front, rear, worker, peer = rig(31)
    run = wire.Coordinator(front, peer, layout.wire_layout, 40, 31)
    peer.extra_step = True
    with pytest.raises(wire.StageError, match="invalid worker step reply"):
        run.step(1)
    assert run.pos == 0 and run.poisoned and rear.pos == 1
    run.reset()
    assert front.pos == rear.pos == worker.pos == 0
    peer.extra_step = False
    rear.return_bad_token = True
    with pytest.raises(wire.StageError, match="native step failed"):
        run.step(1)
    assert run.pos == worker.pos == 0 and run.poisoned and worker.poisoned
    assert front.pos == rear.pos == 1
    run.reset(release=True)
    assert run.closed and worker.owner is None and rear.pos == 0
