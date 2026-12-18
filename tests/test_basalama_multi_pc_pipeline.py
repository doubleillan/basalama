"""Verify N-PC multi-segment pipelines including grouped same-PC layouts (1-2-3-1, 1-2-1-3) and remote-first (2-1)."""
from contextlib import closing, contextmanager, nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import managed_worker as managed, preset_chat
from basalama.native_stage import (
    Peer, PipelineCoordinator, PipelinePeer, StageWorker, WorkerServer,
)

KEY = b"k" * 48


class FakeMultiNative:
    """In-memory stand-in for a multi-segment basalt.exe process."""
    def __init__(self, segments, layers, width=4, context=256, trace=None, name="pc"):
        self.stage = 3
        self.segments = list(segments)
        self.layers = layers
        self.broken = False
        self.process = SimpleNamespace(poll=lambda: None)
        self.shape = dict(lo=segments[0][0], hi=segments[-1][1], width=width, context=context,
                          segments=[[a, b] for a, b in segments])
        self.trace = trace if trace is not None else []
        self.name = name
        self.resets = 0

    def step_segment(self, seg_idx, pos, token, hidden="-", *, emits_token=False):
        lo, hi = self.segments[seg_idx]
        self.trace.append((self.name, seg_idx, lo, hi, pos, token, hidden))
        if emits_token:
            return (token + lo + hi + pos) % 1000
        tag = (lo + hi + pos) & 0xFF
        return f"{tag:02x}" * self.shape["width"]

    def reset(self):
        self.resets += 1


def _make_app(rows, *, nodes=None):
    preset = dict(
        id="preset-multi", name="multi", model_id="qwen-48", context=16384, kv="fp16",
        spec_mode="off", layout_rows=rows, think=False,
    )
    entry = dict(id="qwen-48", arch="qwen4exp", layers=48, path="unused.gguf")
    models = {"qwen-48": entry}
    catalog = SimpleNamespace(refresh=lambda: models, get=models.get)
    node_list = nodes if nodes is not None else [
        {"id": "pc2", "name": "PC2", "url": "http://192.168.137.177:19542"},
        {"id": "pc3", "name": "PC3", "url": "http://192.168.137.178:19542"},
    ]
    from basalama.manager_native_split import ManagerNativeSplit, NativeSplitSettings
    front = ManagerNativeSplit(None, NativeSplitSettings(None, "192.168.137.177", 19549, 0, 0, KEY, allow_prepare=True))
    return SimpleNamespace(
        catalog=catalog,
        cluster=SimpleNamespace(list_nodes=lambda: node_list),
        presets=SimpleNamespace(list_presets=lambda: [preset]),
        native_split=front,
    ), preset


def _row(pc, start, end):
    return dict(pc=pc, model="qwen-48", start=start, end=end,
                memory="gpu", gpu=0, structure="auto", expert_placement=True)


def test_layout_groups_1_2_3_1_and_1_2_1_3_and_remote_first():
    # 1-2-3-1: local owns [0,12) and [36,48) grouped into ONE worker.
    app, preset = _make_app([_row("local", 0, 12), _row("pc2", 12, 24), _row("pc3", 24, 36), _row("local", 36, 48)])
    plan = preset_chat.layout(app, preset)
    assert plan.is_pipeline is True
    assert plan.segments_by_pc() == {"local": ((0, 12), (36, 48)), "pc2": ((12, 24),), "pc3": ((24, 36),)}
    assert plan.steps == (("local", 0, 0, 12), ("pc2", 0, 12, 24), ("pc3", 0, 24, 36), ("local", 1, 36, 48))
    preset_chat.runtime(app, plan)

    # 1-2-1-3: local owns [0,12) and [24,36) grouped into ONE worker.
    app2, preset2 = _make_app([_row("local", 0, 12), _row("pc2", 12, 24), _row("local", 24, 36), _row("pc3", 36, 48)])
    plan2 = preset_chat.layout(app2, preset2)
    assert plan2.is_pipeline is True
    assert plan2.segments_by_pc() == {"local": ((0, 12), (24, 36)), "pc2": ((12, 24),), "pc3": ((36, 48),)}
    assert plan2.steps == (("local", 0, 0, 12), ("pc2", 0, 12, 24), ("local", 1, 24, 36), ("pc3", 0, 36, 48))

    # 2-1: remote PC owns [0,36), local PC owns [36,48).
    app3, preset3 = _make_app([_row("pc2", 0, 36), _row("local", 36, 48)])
    plan3 = preset_chat.layout(app3, preset3)
    assert plan3.is_pipeline is True
    assert plan3.segments_by_pc() == {"pc2": ((0, 36),), "local": ((36, 48),)}
    assert plan3.steps == (("pc2", 0, 0, 36), ("local", 0, 36, 48))


def test_pipeline_coordinator_executes_1_2_3_1_grouped_over_tcp():
    trace = []
    local_native = FakeMultiNative([(0, 12), (36, 48)], 48, trace=trace, name="pc1")
    pc2_native = FakeMultiNative([(12, 24)], 48, trace=trace, name="pc2")
    pc3_native = FakeMultiNative([(24, 36)], 48, trace=trace, name="pc3")
    w2 = StageWorker(pc2_native, "mid", 48, 12, segments=[(12, 24)])
    w3 = StageWorker(pc3_native, "mid", 48, 24, segments=[(24, 36)])

    with WorkerServer(("127.0.0.1", 0), w2, KEY, allowed_host="127.0.0.1") as s2, \
         WorkerServer(("127.0.0.1", 0), w3, KEY, allowed_host="127.0.0.1") as s3:
        import threading
        t2 = threading.Thread(target=s2.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t3 = threading.Thread(target=s3.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t2.start()
        t3.start()
        try:
            with closing(Peer(s2.server_address, KEY, timeout=5)) as p2, \
                 closing(Peer(s3.server_address, KEY, timeout=5)) as p3:
                ep2 = PipelinePeer(p2, "mid", 48, [(12, 24)], 256, width=4)
                ep3 = PipelinePeer(p3, "mid", 48, [(24, 36)], 256, width=4)
                steps = [
                    (local_native, 0, 0, 12),
                    (ep2, 0, 12, 24),
                    (ep3, 0, 24, 36),
                    (local_native, 1, 36, 48),
                ]
                coord = PipelineCoordinator(steps, 48, 256, 4)
                out = list(coord.generate([10, 20], 2))
                coord.reset(release=True)
        finally:
            s2.shutdown()
            s3.shutdown()
            t2.join(2)
            t3.join(2)

    assert len(out) == 2
    # Each token walks pc1(seg0) -> pc2 -> pc3 -> pc1(seg1) in exact order.
    order_pos0 = [(name, seg, lo, hi) for name, seg, lo, hi, pos, *_ in trace if pos == 0]
    assert order_pos0 == [("pc1", 0, 0, 12), ("pc2", 0, 12, 24), ("pc3", 0, 24, 36), ("pc1", 1, 36, 48)]
    # Grouped pc1 native process is reset exactly ONCE.
    assert local_native.resets == 1
    assert pc2_native.resets == 1 and pc3_native.resets == 1
    assert w2.owner is None and w3.owner is None


def test_pipeline_coordinator_executes_1_2_1_3_grouped():
    trace = []
    pc1 = FakeMultiNative([(0, 12), (24, 36)], 48, trace=trace, name="pc1")
    pc2 = FakeMultiNative([(12, 24)], 48, trace=trace, name="pc2")
    pc3 = FakeMultiNative([(36, 48)], 48, trace=trace, name="pc3")
    steps = [(pc1, 0, 0, 12), (pc2, 0, 12, 24), (pc1, 1, 24, 36), (pc3, 0, 36, 48)]
    coord = PipelineCoordinator(steps, 48, 256, 4)
    out = list(coord.generate([5], 2))
    coord.reset(release=True)
    assert len(out) == 2
    order_pos0 = [(name, seg, lo, hi) for name, seg, lo, hi, pos, *_ in trace if pos == 0]
    assert order_pos0 == [("pc1", 0, 0, 12), ("pc2", 0, 12, 24), ("pc1", 1, 24, 36), ("pc3", 0, 36, 48)]
    assert pc1.resets == 1 and pc2.resets == 1 and pc3.resets == 1


def test_multi_front_host_allowlist(tmp_path):
    path = tmp_path / "rear.json"
    path.write_text(json.dumps({
        "host": "192.168.137.177",
        "front_host": "192.168.137.1, 192.168.137.178",
        "port": 19549,
        "allow_prepare": True,
    }))
    _settings, allowed, preload, allow_prepare = managed.rear_config(path, KEY.decode())
    assert allowed == ("192.168.137.1", "192.168.137.178")
    assert preload is False and allow_prepare is True
