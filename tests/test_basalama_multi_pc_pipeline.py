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


def test_split_kv_and_vram_guard():
    from basalama import stage_model

    qwen4 = {"arch": "qwen4exp"}
    qwen35 = {"arch": "qwen35"}
    ds = {"arch": "deepseek41"}
    gemma = {"arch": "gemma4"}

    assert stage_model.supports_split_kv(qwen4) is True
    assert stage_model.supports_split_kv(qwen35) is True
    assert stage_model.supports_split_kv(ds) is False
    assert stage_model.supports_split_kv(gemma) is False

    assert stage_model.split_kv_cache("k8v4") == ("int8", "q4_0")
    assert stage_model.split_kv_cache("k8v5") == ("int8", "q5_1")
    assert stage_model.split_kv_cache("fp16") == ("fp16", "")

    assert stage_model.resolve_kv_cache(qwen4, "int8", "q4_0") == "k8v4"
    assert stage_model.resolve_kv_cache(qwen4, "int8", "q5_1") == "k8v5"
    assert stage_model.resolve_kv_cache(qwen4, "nvfp4", None) == "nvfp4"
    assert stage_model.resolve_kv_cache(qwen35, "int8", "q5_1") == "k8v5"
    assert stage_model.resolve_kv_cache(ds, "fp8", None) == "fp8"
    with pytest.raises(ValueError):
        stage_model.resolve_kv_cache(qwen35, "int8", "q4_0")
    with pytest.raises(ValueError):
        stage_model.resolve_kv_cache(qwen4, "fp16", "q4_0")

    # VRAM overflow guard: ample VRAM -> None; tight VRAM -> streams excess cells >= 20480
    assert stage_model.auto_kv_resident_cells("qwen4exp", "fp16", 16384, free_vram_mib=8000) is None
    assert stage_model.auto_kv_resident_cells("qwen4exp", "fp16", 131072, free_vram_mib=30000) is None
    guarded = stage_model.auto_kv_resident_cells("qwen4exp", "fp16", 131072, free_vram_mib=9500)
    assert guarded is not None and 20480 <= guarded < 131072
    assert stage_model.auto_kv_resident_cells("qwen4exp", "k8v4", 131072, free_vram_mib=9500) is None
    assert stage_model.auto_kv_resident_cells("qwen35", "nvfp4", 131072, free_vram_mib=9500) is None


def test_front_and_rear_load_concurrently():
    import threading
    from unittest.mock import MagicMock, patch
    from basalama.manager_native_split import ManagerNativeSplit, NativeSplitSettings

    events = []
    front_started = threading.Event()

    class FakePeer:
        def __init__(self):
            self.timeout = 5
            self.sock = None
            self.calls = 0

        def call(self, req):
            op = req.get("op")
            if op == "describe":
                if not front_started.is_set():
                    return {"error": "model not ready"}
                return {"protocol": 1, "model": "mid", "layers": 4, "lo": 2, "hi": 4, "cut": 2, "width": 4, "context": 128}
            if op == "prepare":
                events.append("rear_prepare_kicked")
                if not front_started.is_set():
                    return {"status": "loading"}
                return {"status": "ready"}
            return {}

        def close(self):
            pass

    settings = NativeSplitSettings(model="m", host="192.168.1.2", port=19549, cut=2, context=128, key=b"k" * 32)
    split = ManagerNativeSplit(MagicMock(), settings)
    fake_peer = FakePeer()
    fake_tok = MagicMock()
    fake_tok.encode.return_value = [1, 2]

    def fake_native_stage(cmd, stage, timeout=900):
        events.append("front_native_started")
        front_started.set()
        ns = MagicMock()
        ns.shape = {"lo": 0, "hi": 2, "width": 4, "context": 128}
        return ns

    fake_cfg = MagicMock()
    fake_cfg.default_engine_exe = MagicMock()
    fake_cfg.default_engine_exe.is_file.return_value = True
    fake_cfg.cache_dir = Path(".")
    fake_cat = MagicMock()

    from contextlib import nullcontext
    split.session.reserve_idle_engine.return_value = nullcontext((fake_cfg, fake_cat))

    with (
        patch.object(split, "_peer", return_value=fake_peer),
        patch.object(split, "_model", return_value=({"arch": "qwen4exp", "path": "m.gguf", "layers": 4}, 4, "mid", None)),
        patch("basalama.manager_native_split.apply_modules", return_value={"path": "m.gguf", "engram_path": "e.gguf"}),
        patch("basalama.manager_native_split._load_basalt_tokenizer", return_value=fake_tok),
        patch("basalama.manager_native_split.stage_engine_options"),
        patch("basalama.manager_native_split.open_model_reference", return_value=nullcontext(MagicMock(manifest_path=Path("x.basalt")))),
        patch("basalama.manager_native_split.stage_model.command", return_value=["basalt"]),
        patch("basalama.manager_native_split.NativeStage", side_effect=fake_native_stage),
        patch("basalama.manager_native_split._split_session", return_value=nullcontext(MagicMock())),
    ):
        with split._running([{"role": "user", "content": "hi"}], 4, False):
            pass

    assert events == ["rear_prepare_kicked", "front_native_started"]


def test_preset_store_persists_engine_settings_and_resident_split(tmp_path):
    from contextlib import ExitStack
    from unittest.mock import MagicMock
    from basalama.presets import PresetStore
    from basalama.engine_session import BasalamaEngineSession

    store = PresetStore(tmp_path / "presets.json")
    saved = store.save({
        "id": "preset-test1",
        "name": "qfnvfp4",
        "model_id": "qwen3.8-flash-next-nvfp4",
        "kv": "k8v5",
        "context": 16384,
        "engine_settings": {"mtp-module": "asset:abc123", "batch": 512},
    })
    assert saved["engine_settings"]["mtp-module"] == "asset:abc123"
    reloaded = store.get("preset-test1")
    assert reloaded["engine_settings"] == {"mtp-module": "asset:abc123", "batch": 512}

    # Resident distributed front stage stays alive across turns and unloads cleanly.
    cfg = MagicMock()
    cfg.default_engine_exe = None
    sess = BasalamaEngineSession(cfg, MagicMock())
    fake_native = MagicMock()
    fake_native.broken = False
    fake_native.process.poll.return_value = None
    closed = []
    stack = ExitStack()
    stack.callback(closed.append, "closed")
    key = ("v1", "mid", 36, 16384, "fp16", "", "", "")
    sess.set_resident_split(key, fake_native, stack, model_id="qwen3.8-flash-next-nvfp4", arch="qwen4exp", context=16384, kv="fp16")
    assert sess.get_resident_split(key) is fake_native
    st = sess.status()
    assert st["loaded"] is True and st["model"] == "qwen3.8-flash-next-nvfp4"
    sess.unload()
    assert closed == ["closed"]
    assert sess.get_resident_split(key) is None
    assert sess.status()["loaded"] is False
