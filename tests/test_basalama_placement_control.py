"""Manager-to-child placement protocol tests. No user models or GPU required."""

import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from basalama import placement_control as ctl, placement_manager as manager
from basalama.expert_activity import ExpertActivity
from basalama.native_stage import StageError, StageWorker
from basalama.presets import PresetStore


class Child:
    pid = 713

    def __init__(self):
        self.activity = ExpertActivity()
        self.control = self.activity.control
        self.control.ready.set()
        self.stdin = self
        self.tiers = ["0012", "0112"]
        self.fail = {}
        self.commands = []
        self.report()

    def report(self):
        raw = "".join(self.tiers).translate(str.maketrans("0123", "0231"))
        assert self.activity.feed(f"EXPERT_ACTIVITY 4 {raw} -")

    def poll(self):
        return None

    def flush(self):
        pass

    def write(self, data):
        action, serial, command = (data.decode() if isinstance(data, bytes) else data).strip().split(" ", 2)
        assert action == "PLACEMENT"
        self.commands.append(command)
        status = "OK"
        if command.startswith("SET "):
            _, layer, gpu, ram, file, pattern, pins = command.split()
            assert len(pins) == len(pattern) == 4
            status = self.fail.pop(int(layer), "OK")
            if status == "OK":
                self.tiers[int(layer)] = pattern
        self.report()
        self.control.reply(f"PLACEMENT_REPLY {serial} {status}")

    def call(self, action, **kw):
        return self.control.execute(self, dict(action=action, pid=self.pid, **kw), binary=False)


class PlacementTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(ctl, "POLICY", tmp / "policy.json"))
        self.child = Child()
        self.call = self.child.call
        self.session = SimpleNamespace(
            _lock=threading.RLock(), placement_lock=threading.RLock(), _gen_lock=threading.RLock(),
            _proc=self.child, _expert_activity=self.child.activity, _split_resident=None,
            state=SimpleNamespace(module_ids={"engram-module": "asset:example"}),
            status=lambda: dict(loaded=True, model="model", context=4096, kv="fp16"),
        )
        self.app = SimpleNamespace(
            session=self.session, presets=PresetStore(tmp / "presets.json"),
            catalog=SimpleNamespace(get=lambda mid: dict(expert_count=4, layers=2)),
        )

    def test_reject_stale_pid_unknown_peer_invalid_experts_and_jobs_before_writing(self):
        for pc, pid in [("remote", 713), ("local", 14), ("local", True)]:
            with self.assertRaises(ValueError):
                manager.dispatch(self.app, "move", dict(pc=pc, pid=pid, layer=0, experts=[1], target="ram"))
        for invalid in [[True], [4], [-1], [], "12"]:
            jobs = [dict(layer=0, experts=[0], target="file"), dict(layer=1, experts=invalid, target="gpu")]
            with self.assertRaises(ValueError):
                self.call("move", jobs=jobs)
        self.assertFalse(any(c.startswith("SET") for c in self.child.commands))
        self.child.tiers[1] = "0132"
        with self.assertRaises(ValueError):
            self.call("move", layer=1, experts=[2], target="gpu")

    def test_snapshot_can_be_edited_before_restore_without_changing_live_limits(self):
        state = self.call("snapshot")
        layers = state["layers"]
        cap = layers["0"]["tiers"].count("0")
        layers["0"]["limits"]["gpu"] = cap
        original_win = state["policy"]["win"]
        state["policy"]["win"] += 1
        untouched = self.call("snapshot")
        self.assertIsNone(untouched["layers"]["0"]["limits"]["gpu"])
        self.assertIsNone(layers["1"]["limits"]["gpu"])
        self.assertEqual(untouched["policy"]["win"], original_win)
        self.assertEqual(self.call("restore", layers=layers)["completed"], [0])
        saved = self.call("snapshot")
        saved["layers"]["0"]["limits"]["gpu"] = None
        self.assertEqual(self.call("snapshot")["layers"]["0"]["limits"]["gpu"], cap)

    def test_limits_demotion_manual_override_and_reset(self):
        defaults = self.call("limits", layer=0)
        self.assertEqual(defaults["defaults"], dict(gpu=2, ram=1, file=1))
        self.assertTrue(defaults["writable"])
        for caps in (dict(gpu=2, ram=1), dict(gpu=1, ram=1, file=0),
                     dict(gpu=0, ram=4, file=1), dict(gpu=True, ram=2, file=3)):
            with self.assertRaises(ValueError):
                self.call("limits", layer=0, limits=caps)
        self.call("limits", layer=0, limits=dict(gpu=1, ram=1, file=2))
        self.assertEqual(self.child.tiers[0], "2012")
        result = self.call("move", layer=0, experts=[3, 3], target="gpu")
        self.assertEqual(result["moved"], [3])
        self.assertEqual(result["limits"], dict(gpu=2, ram=None, file=None))
        self.assertEqual(self.call("snapshot")["layers"]["0"]["pins"], [3])
        self.assertEqual(self.call("limits", layer=0, limits=ctl.EMPTY)["defaults"], defaults["defaults"])
        self.assertEqual(self.call("snapshot")["layers"]["0"]["pins"], [])

    def test_full_vram_swaps_coldest_unselected_and_confirms_actual_tiers(self):
        self.child.activity.feed("EXPERT_ACTIVITY 4 00230223 0:9,1:1")
        self.child.fail[0] = "VRAM_SHORT 1"
        self.call("move", layer=0, experts=[2], target="gpu")
        self.assertEqual(self.child.tiers[0], "0102")
        self.assertEqual(self.child.commands[-1], "SET 0 -1 -1 -1 0102 0010")
        self.child.fail[0] = "VRAM_SHORT 2"
        with self.assertRaisesRegex(ValueError, "VRAM"):
            self.call("move", layer=0, experts=[0, 1, 2, 3], target="gpu")

    def test_snapshot_restore_failure_rolls_back_and_activation_keeps_live_edits(self):
        first = self.call("snapshot")["layers"]
        jobs = [dict(layer=i, experts=[0], target="ram") for i in (0, 1)]
        self.assertEqual(self.call("move", jobs=jobs)["completed"], [0, 1])
        second = self.call("snapshot")["layers"]
        self.child.fail[1] = "allocation failed"
        with self.assertRaisesRegex(ValueError, "allocation failed"):
            self.call("restore", layers=first)
        self.assertEqual(self.call("snapshot")["layers"], second)
        self.call("activate", route="a", layers=first, **ctl.DEFAULT)
        self.assertEqual(self.call("snapshot")["layers"], first)
        self.call("move", jobs=jobs)
        self.call("activate", route="a", layers=first, **ctl.DEFAULT)
        self.assertEqual(self.call("snapshot")["layers"], second)
        self.call("activate", route="b", layers=first, **ctl.DEFAULT)
        self.assertEqual(self.call("snapshot")["layers"], first)

    def test_split_restores_peers_on_failure_and_explicit_reapply_overrides_edits(self):
        rear = Child()
        native = SimpleNamespace(process=self.child, expert_activity=self.child.activity, broken=False, segments=[(0, 1)])
        worker = StageWorker(SimpleNamespace(process=rear, expert_activity=rear.activity, broken=False,
                                             stage=2, shape={"lo": 1, "hi": 2}), "model", 2, 1)
        peer = SimpleNamespace(call=worker.handle, address=("127.0.0.1", 11892), key=b"test")
        self.session._split_resident = {"native": native}
        self.session._proc = None
        self.session._expert_activity = None
        plan = SimpleNamespace(route="saved-preset/1", expert_snapshot={
            "local": {"0": dict(tiers="1012", limits=ctl.EMPTY, pins=[0])},
            "worker": {"1": dict(tiers="2112", limits=ctl.EMPTY, pins=[0])},
        })
        def bind(**kw):
            manager.bind_split(self.session, native, plan, {"worker": peer}, **kw)
        self.child.fail[0] = "device full"
        with self.assertRaisesRegex(ValueError, "device full"):
            bind()
        self.assertEqual(rear.tiers[1], "0112")
        bind()
        self.assertEqual(rear.tiers[1], "2112")
        self.assertEqual(self.child.tiers[0], "1012")
        rear.call("move", layer=1, experts=[0], target="gpu")
        bind()
        self.assertEqual(rear.tiers[1], "0112")
        bind(force=True)
        self.assertEqual(rear.tiers[1], "2112")
        self.assertEqual(set(manager._targets(self.app)), {"local", "worker"})

    def test_pipeline_preload_binds_authenticated_remote_only_layout_without_prompt(self):
        from contextlib import nullcontext
        from basalama.manager_native_split import ManagerNativeSplit, NativeSplitSettings
        from basalama.engine_session import BasalamaEngineSession
        from basalama.preset_chat import Layout

        settings = NativeSplitSettings("model", "127.0.0.1", 11892, 1, 4096, b"test")
        config = SimpleNamespace(default_engine_exe=Path(__file__))
        session = BasalamaEngineSession(config, self.app.catalog)
        split = ManagerNativeSplit(session, settings)
        plan = Layout("model", "qwen4exp", 2, 1, 4096, "worker", False, is_pipeline=True,
                      route="saved-preset/1", pc_segments=(("worker", ((0, 2),)),),
                      expert_snapshot={"worker": self.child.call("snapshot")["layers"]})
        worker = StageWorker(SimpleNamespace(process=self.child, expert_activity=self.child.activity, broken=False,
                                             stage=3, shape={"lo": 0, "hi": 2, "context": 4096, "width": 4}),
                             "model", 2, 1, segments=[(0, 2)])
        self.child.call("move", layer=1, experts=[0], target="ram")
        peer = SimpleNamespace(call=worker.handle, address=("127.0.0.1", 11892), key=b"test", close=lambda: None)
        with (
            patch.object(session, "reserve_idle_engine", return_value=nullcontext((config, self.app.catalog))),
            patch.object(split, "_model", return_value=({"arch": "qwen4exp"}, 2, "model", None)),
            patch.object(split, "_kick_segment_peer", return_value=("ready", worker.identity)),
            patch("basalama.manager_native_split.Peer", return_value=peer),
            patch("basalama.manager_native_split._load_basalt_tokenizer") as tokenizer,
        ):
            result = split.prepare_pipeline(plan, {"worker": peer.address})
        tokenizer.assert_not_called()
        self.assertTrue(result["ready"])
        self.assertEqual(self.child.tiers[1], "0112")
        self.assertEqual(session.status()["split_route"], plan.route)
        self.assertEqual(set(manager._targets(SimpleNamespace(session=session))), {"worker"})
        session.unload_split(remote=False)

    def test_live_policy_and_rollback_if_persistence_fails(self):
        for bad in ({"win": 0}, {"win": 4097}, {"min_miss": 17}, {"cpu_first": 1}):
            with self.assertRaises(ValueError):
                manager.dispatch(self.app, "policy", bad)
        result = manager.dispatch(self.app, "policy", dict(cpu_first=False, win=72))
        self.assertTrue(result["applied_live"])
        self.assertEqual(self.child.commands[-1], "POLICY 72 2 0")
        self.assertEqual(ctl.current_policy(), dict(win=72, min_miss=2, cpu_first=False))
        with patch.object(manager, "save_policy", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                manager.dispatch(self.app, "policy", {"win": 4})
        self.assertEqual(self.child.control.policy, ctl.current_policy())

    def test_worker_restricts_layer_range_and_active_lease(self):
        native = SimpleNamespace(process=self.child, expert_activity=self.child.activity, stage=2,
                                 shape=dict(lo=1, hi=2), broken=False)
        worker = StageWorker(native, "test", 2, 1)
        def handle(action, **kw):
            return worker.handle(dict(op="placement", request=dict(action=action, **kw)))
        self.assertEqual(set(handle("snapshot")["layers"]), {"1"})
        with self.assertRaises(StageError):
            handle("move", pid=713, layer=0, experts=[0], target="ram")
        worker.owner = "a" * 32
        with self.assertRaises(StageError):
            handle("restore", pid=713, layers={})
        with self.assertRaises(StageError):
            handle("policy", **ctl.DEFAULT)
        handle("move", pid=713, layer=1, experts=[0], target="ram")
        self.assertEqual(self.child.tiers, ["0012", "1112"])

    def test_named_preset_serializes_exact_snapshot_rejects_partial_or_duplicate(self):
        self.call("move", layer=1, experts=[1, 2], target="file")
        result = manager.save_current(self.app, "my live layout")
        self.assertEqual(result["experts_captured"], 8)
        stored = self.app.presets.get(result["preset"]["id"])
        self.assertEqual(stored["modules"], {"engram-module": "asset:example"})
        self.assertEqual(stored["expert_snapshot"]["local"], self.call("snapshot")["layers"])
        with self.assertRaises(ValueError):
            manager.save_current(self.app, "my live layout")
        self.app.catalog.get = lambda mid: dict(expert_count=4, layers=3)
        with self.assertRaises(ValueError):
            manager.save_current(self.app, "partial")
        self.assertIsNone(self.app.presets.get("partial"))

    def test_default_policy_is_not_auto_sent_but_saved_default_policy_is_honored(self):
        import sys
        from basalama.native_stage import NativeStage

        fake_stage = """
import sys
print("INFO placement=1", flush=True)
print("INFO expert_activity=1", flush=True)
print("STAGE_READY 1 0 2 2 16 caps=0,8,1,512,0,0,1", flush=True)
cmds = []
for raw in sys.stdin:
    line = raw.strip()
    if line == "EXPERT_ACTIVITY":
        print("EXPERT_ACTIVITY 4 00120012 -", flush=True)
    elif line.startswith("PLACEMENT "):
        _, serial, rest = line.split(" ", 2)
        cmds.append(rest)
        print(f"PLACEMENT_REPLY {serial} OK", flush=True)
    elif line == "RESET":
        print("STAGE_RESET", flush=True)
        # Report count of POLICY commands received via stderr-free channel? No, test via SYNC or file.
    elif line.startswith("CHECK_POLICIES"):
        print(f"STAGE_HAND 0 {len([c for c in cmds if c.startswith('POLICY ')]):04x}", flush=True)
"""
        # 1. No saved policy file -> NativeStage.__init__ must NOT send POLICY
        self.assertFalse(ctl.has_saved_policy())
        ns1 = NativeStage([sys.executable, "-u", "-c", fake_stage], 1, timeout=5)
        try:
            self.assertFalse(ns1.expert_activity.control.policy_explicit)
            self.assertEqual(ns1._call("CHECK_POLICIES", "STAGE_HAND"), "STAGE_HAND 0 0000")
        finally:
            ns1.close()

        # 2. Explicitly save policy with exact DEFAULT values -> must be treated as explicit user policy
        ctl.save_policy(ctl.DEFAULT)
        self.assertTrue(ctl.has_saved_policy())
        ns2 = NativeStage([sys.executable, "-u", "-c", fake_stage], 1, timeout=5)
        try:
            self.assertTrue(ns2.expert_activity.control.policy_explicit)
            self.assertEqual(ns2._call("CHECK_POLICIES", "STAGE_HAND"), "STAGE_HAND 0 0001")
        finally:
            ns2.close()

    def test_front_placement_succeeds_during_speculative_commit_verify_in_both_coordinators(self):
        import sys
        import threading
        import time
        from basalama.native_stage import Coordinator, NativeStage, Peer, PipelineCoordinator, PipelinePeer, WorkerServer

        # Fake stage child enforcing serve.cpp's exact pending_rows != 0 -> "stage busy" guard!
        fake_spec = """
import sys, time
role = sys.argv[1]
segs = [tuple(map(int, s.split(":"))) for s in sys.argv[2].split(",")]
n_seg = len(segs)
total_layers = int(sys.argv[3])
emits = (segs[-1][1] == total_layers)
delay = float(sys.argv[4])
print("INFO placement=1", flush=True)
print("INFO expert_activity=1", flush=True)
if n_seg == 1:
    print(f"STAGE_READY 1 {segs[0][0]} {segs[0][1]} 2 128 caps={int(emits)},8,1,512,{4 if emits else 0},{int(emits)},1", flush=True)
else:
    spec = ",".join(f"{a}:{b}" for a, b in segs)
    print(f"STAGE_READY 2 {spec} 2 128 caps={int(emits)},8,1,512,{4 if emits else 0},{int(emits)},1", flush=True)
next_pos = [0] * n_seg
pending = [0] * n_seg
tiers = ["0023"] * total_layers
to_wire = str.maketrans("0123", "0231")
piggy_count = 0
def emit_activity():
    print("EXPERT_ACTIVITY 4 " + "".join(tiers) + " -", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "EXPERT_ACTIVITY":
        emit_activity()
        continue
    if line == "RESET":
        next_pos = [0] * n_seg
        pending = [0] * n_seg
        print("STAGE_RESET", flush=True)
        continue
    if line.startswith("PLACEMENT "):
        _, serial, rest = line.split(" ", 2)
        if any(p != 0 for p in pending):
            print(f"PLACEMENT_REPLY {serial} stage busy", flush=True)
            continue
        parts = rest.split()
        if parts[0] == "SET":
            layer = int(parts[1])
            tiers[layer] = parts[5].translate(to_wire)
        emit_activity()
        print(f"PLACEMENT_REPLY {serial} OK", flush=True)
        continue
    parts = line.split()
    op = parts[0]
    if op == "PIGGY_COUNT":
        print(f"STAGE_HAND 0 {piggy_count:04x}", flush=True)
        continue
    if op == "STATE_CHECK":
        # Encode seg0_pos, sum(pending), commit_count into 4 hex chars each (unused width=2 uses STAGE_HAND)
        pos_hex = f"{next_pos[0]:04x}"
        pend_sum = sum(pending)
        print(f"STAGE_HAND {pend_sum} {pos_hex}", flush=True)
        continue
    if op == "COMMIT":
        seg, keep = int(parts[1]), int(parts[2])
        assert pending[seg] > 0 and 1 <= keep <= pending[seg]
        next_pos[seg] += keep
        pending[seg] = 0
        print(f"STAGE_COMMIT {next_pos[seg]}", flush=True)
        continue
    if op in ("STEP", "STEP_SEG", "COMMIT_STEP"):
        idx = 1
        seg = 0 if op == "STEP" else int(parts[1])
        if op == "COMMIT_STEP":
            keep = int(parts[2])
            assert pending[seg] > 0 and 1 <= keep <= pending[seg]
            next_pos[seg] += keep
            pending[seg] = 0
            piggy_count += 1
            idx = 3
        elif op == "STEP_SEG":
            idx = 2
        p, tok = int(parts[idx]), int(parts[idx + 1])
        assert p == next_pos[seg] and pending[seg] == 0
        next_pos[seg] += 1
        if segs[seg][1] == total_layers:
            if delay > 0:
                time.sleep(delay)
            print(f"STAGE_TOKEN {p} 10 DRAFT 2 11 12", flush=True)
        else:
            print(f"STAGE_HAND {p} {tok:04x}", flush=True)
        continue
    if op in ("VERIFY", "COMMIT_VERIFY"):
        seg = int(parts[1])
        if op == "COMMIT_VERIFY":
            keep = int(parts[2])
            assert pending[seg] > 0 and 1 <= keep <= pending[seg]
            next_pos[seg] += keep
            pending[seg] = 0
            piggy_count += 1
            idx = 3
        else:
            idx = 2
        p, n = int(parts[idx]), int(parts[idx + 1])
        toks = [int(x) for x in parts[idx + 2: idx + 2 + n]]
        assert p == next_pos[seg] and pending[seg] == 0
        pending[seg] = n
        hand = "".join(f"{t:04x}" for t in toks)
        print(f"STAGE_VERIFY {p} {n} {hand}", flush=True)
        continue
    if op == "VERIFY_COMMIT":
        seg, p, n = int(parts[1]), int(parts[2]), int(parts[3])
        toks = [int(x) for x in parts[4: 4 + n]]
        assert p == next_pos[seg] and pending[seg] == 0
        if delay > 0:
            time.sleep(delay)
        picks = toks[1:] + [10]
        keep = n
        next_pos[seg] += keep
        picks_s = " ".join(map(str, picks))
        print(f"STAGE_VERIFY_COMMIT {p} {n} {keep} {picks_s} DRAFT 2 11 12", flush=True)
        continue
"""
        for mode in ("coordinator", "pipeline_multi_seg"):
            if mode == "coordinator":
                front = NativeStage([sys.executable, "-u", "-c", fake_spec, "front", "0:2", "4", "0"], 1, timeout=5)
                rear = NativeStage([sys.executable, "-u", "-c", fake_spec, "rear", "2:4", "4", "0.015"], 2, timeout=5)
                extra = None
                worker = StageWorker(rear, "fixture", 4, 2)
                workers = [(worker, None)]
            else:
                # Same front PC owns two non-contiguous segments [0,1) and [2,3), remote owns [1,2) and [3,4)
                front = NativeStage([sys.executable, "-u", "-c", fake_spec, "front", "0:1,2:3", "4", "0"], 3, timeout=5)
                rear = NativeStage([sys.executable, "-u", "-c", fake_spec, "rear", "1:2,3:4", "4", "0.015"], 3, timeout=5)
                extra = None
                worker = StageWorker(rear, "fixture", 4, 1, segments=[(1, 2), (3, 4)])
                workers = [(worker, [(1, 2), (3, 4)])]
            server = WorkerServer(("127.0.0.1", 0), worker, b"fixture-key", timeout=5)
            srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
            srv_thread.start()
            peer = Peer(server.server_address, b"fixture-key", timeout=5)
            try:
                if mode == "coordinator":
                    runner = Coordinator(front, peer, "fixture", 4, 2)
                else:
                    p_peer = PipelinePeer(peer, "fixture", 4, [(1, 2), (3, 4)], 128, width=2)
                    runner = PipelineCoordinator(
                        [(front, 0, 0, 1), (p_peer, 0, 1, 2), (front, 1, 2, 3), (p_peer, 1, 3, 4)],
                        4, 128, 2,
                    )
                gen_out = []
                gen_err = []
                started = threading.Event()

                def run_gen():
                    try:
                        for i, tok in enumerate(runner.generate([1], 45, spec_lookup=False, draft_target=2)):
                            gen_out.append(tok)
                            if i == 1:
                                started.set()
                    except BaseException as exc:
                        gen_err.append(exc)

                t = threading.Thread(target=run_gen, daemon=True)
                t.start()
                self.assertTrue(started.wait(timeout=3.0))

                # Fire all 4 placement actions on Front WHILE continuous speculative COMMIT_VERIFY is running!
                pid = front.process.pid
                snap = front.execute_placement({"action": "snapshot", "pid": pid}, front.segments)
                self.assertIn("0", snap["layers"])
                mv = front.execute_placement({"action": "move", "pid": pid, "layer": 0, "experts": [0], "target": "ram"},
                                             front.segments)
                self.assertTrue(mv["ok"])
                lim = front.execute_placement({"action": "limits", "pid": pid, "layer": 0,
                                               "limits": {"gpu": 2, "ram": 2, "file": 2}}, front.segments)
                self.assertTrue(lim["ok"])
                pol = front.execute_placement({"action": "policy", "pid": pid, "win": 8, "min_miss": 2, "cpu_first": False},
                                              front.segments)
                self.assertTrue(pol["ok"])

                t.join(timeout=10.0)
                self.assertFalse(t.is_alive())
                self.assertEqual(gen_err, [])
                self.assertEqual(len(gen_out), 45)
                # Verify COMMIT_VERIFY piggybacking stayed active on normal windows!
                piggy_reply = front._call("PIGGY_COUNT", "STAGE_HAND")
                piggy_n = int(piggy_reply.split()[2], 16)
                self.assertGreater(piggy_n, 5)
                # Check zero residual pending and exact final position on front
                st_reply = front._call("STATE_CHECK", "STAGE_HAND").split()
                self.assertEqual(int(st_reply[1]), 0)
                final_pos_with_placement = runner.pos
                runner.reset()

                # Control run with NO placement requests: exact token array & final pos must match!
                baseline_out = list(runner.generate([1], 45, spec_lookup=False, draft_target=2))
                self.assertEqual(gen_out, baseline_out)
                self.assertEqual(runner.pos, final_pos_with_placement)
                st_base = front._call("STATE_CHECK", "STAGE_HAND").split()
                self.assertEqual(int(st_base[1]), 0)
                runner.reset(release=True)
            finally:
                peer.close()
                server.shutdown()
                srv_thread.join(timeout=2)
                front.close()
                rear.close()

    def _spawn_managed_remote(self, seg_spec, total_layers, delay=0.0, *, lease_seconds=300, clock=time.monotonic):
        import sys
        import threading
        from basalama.managed_worker import ManagedLink
        from basalama.native_stage import NativeStage, Peer, WorkerServer

        fake_remote = """
import sys, time
segs = [tuple(map(int, s.split(":"))) for s in sys.argv[1].split(",")]
n_seg = len(segs)
total_layers = int(sys.argv[2])
emits = (segs[-1][1] == total_layers)
delay = float(sys.argv[3])
print("INFO placement=1", flush=True)
print("INFO expert_activity=1", flush=True)
if n_seg == 1:
    print(f"STAGE_READY 1 {segs[0][0]} {segs[0][1]} 2 128 caps={int(emits)},8,1,512,{4 if emits else 0},{int(emits)},1", flush=True)
else:
    spec = ",".join(f"{a}:{b}" for a, b in segs)
    print(f"STAGE_READY 2 {spec} 2 128 caps={int(emits)},8,1,512,{4 if emits else 0},{int(emits)},1", flush=True)
next_pos = [0] * n_seg
pending = [0] * n_seg
tiers = ["0023"] * total_layers
to_wire = str.maketrans("0123", "0231")
commits = 0
piggies = 0
def emit_activity():
    print("EXPERT_ACTIVITY 4 " + "".join(tiers) + " -", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "EXPERT_ACTIVITY":
        emit_activity()
        continue
    if line == "RESET":
        next_pos = [0] * n_seg
        pending = [0] * n_seg
        print("STAGE_RESET", flush=True)
        continue
    if line.startswith("PLACEMENT "):
        _, serial, rest = line.split(" ", 2)
        if any(p != 0 for p in pending):
            print(f"PLACEMENT_REPLY {serial} stage busy", flush=True)
            continue
        parts = rest.split()
        if parts[0] == "SET":
            tiers[int(parts[1])] = parts[5].translate(to_wire)
        emit_activity()
        print(f"PLACEMENT_REPLY {serial} OK", flush=True)
        continue
    parts = line.split()
    op = parts[0]
    if op == "STATS":
        print(f"STAGE_HAND {sum(pending)} {commits:04x}", flush=True)
        continue
    if op == "SEGS":
        print("STAGE_HAND 0 " + "".join(f"{p:04x}" for p in next_pos), flush=True)
        continue
    if op == "PIGGIES":
        print(f"STAGE_HAND {next_pos[0]} {piggies:04x}", flush=True)
        continue
    if op == "COMMIT":
        seg, keep = int(parts[1]), int(parts[2])
        assert pending[seg] > 0 and 1 <= keep <= pending[seg]
        next_pos[seg] += keep
        pending[seg] = 0
        commits += 1
        print(f"STAGE_COMMIT {next_pos[seg]}", flush=True)
        continue
    if op in ("STEP", "STEP_SEG", "COMMIT_STEP"):
        seg = 0 if op == "STEP" else int(parts[1])
        if op == "COMMIT_STEP":
            keep = int(parts[2])
            assert pending[seg] > 0 and 1 <= keep <= pending[seg]
            next_pos[seg] += keep
            pending[seg] = 0
            commits += 1
            piggies += 1
            idx = 3
        elif op == "STEP_SEG":
            idx = 2
        else:
            idx = 1
        p, tok = int(parts[idx]), int(parts[idx + 1])
        assert p == next_pos[seg] and pending[seg] == 0
        next_pos[seg] += 1
        if segs[seg][1] == total_layers:
            if delay > 0:
                time.sleep(delay)
            print(f"STAGE_TOKEN {p} 10 DRAFT 2 11 12", flush=True)
        else:
            print(f"STAGE_HAND {p} {tok:04x}", flush=True)
        continue
    if op in ("VERIFY", "COMMIT_VERIFY"):
        seg = int(parts[1])
        if op == "COMMIT_VERIFY":
            keep = int(parts[2])
            assert pending[seg] > 0 and 1 <= keep <= pending[seg]
            next_pos[seg] += keep
            pending[seg] = 0
            commits += 1
            piggies += 1
            idx = 3
        else:
            idx = 2
        p, n = int(parts[idx]), int(parts[idx + 1])
        toks = [int(x) for x in parts[idx + 2: idx + 2 + n]]
        assert p == next_pos[seg] and pending[seg] == 0
        pending[seg] = n
        hand = "".join(f"{t:04x}" for t in toks)
        print(f"STAGE_VERIFY {p} {n} {hand}", flush=True)
        continue
    if op == "VERIFY_COMMIT":
        seg, p, n = int(parts[1]), int(parts[2]), int(parts[3])
        toks = [int(x) for x in parts[4: 4 + n]]
        assert p == next_pos[seg] and pending[seg] == 0
        if delay > 0:
            time.sleep(delay)
        picks = toks[1:] + [10]
        keep = n
        next_pos[seg] += keep
        commits += 1
        print(f"STAGE_VERIFY_COMMIT {p} {n} {keep} {' '.join(map(str, picks))} DRAFT 2 11 12", flush=True)
        continue
"""
        segs = [tuple(map(int, s.split(":"))) for s in seg_spec.split(",")]
        native = NativeStage([sys.executable, "-u", "-c", fake_remote, seg_spec, str(total_layers), str(delay)], 3, timeout=5)
        worker = StageWorker(native, "fixture", total_layers, segs[0][0] or 1, segments=segs,
                             lease_seconds=lease_seconds, clock=clock)
        link = ManagedLink(lambda req: {"error": "unused"})
        link.replace(worker)
        server = WorkerServer(("127.0.0.1", 0), worker, b"fixture-key", timeout=5)
        server.worker = link
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        peer = Peer(server.server_address, b"fixture-key", timeout=5)
        return native, worker, link, server, thread, peer

    def test_remote_middle_stage_aba_and_abc_commit_vs_placement_no_deadlock(self):
        """Tests 1, 2, 3, 4: A->B->A and A->B->C with real ManagedLink + StageWorker + PipelineCoordinator."""
        import threading
        from basalama.native_stage import PipelineCoordinator, PipelinePeer

        for topo in ("ABA", "ABC"):
            if topo == "ABA":
                # A owns [0,1) and [2,3); remote middle B owns [1,2)
                a_nat, _a_w, _a_l, a_srv, a_thr, _a_p = self._spawn_managed_remote("0:1,2:3", 3, delay=0.015)
                b_nat, b_w, b_link, b_srv, b_thr, b_peer = self._spawn_managed_remote("1:2", 3, delay=0.0)
                c_res = None
                p_b = PipelinePeer(b_peer, "fixture", 3, [(1, 2)], 128, width=2)
                runner = PipelineCoordinator([(a_nat, 0, 0, 1), (p_b, 0, 1, 2), (a_nat, 1, 2, 3)], 3, 128, 2)
                b_pid = b_nat.process.pid
            else:
                # A owns [0,1); remote middle B owns [1,2); remote rear C owns [2,3)
                a_nat, _a_w, _a_l, a_srv, a_thr, _a_p = self._spawn_managed_remote("0:1", 3, delay=0.0)
                b_nat, b_w, b_link, b_srv, b_thr, b_peer = self._spawn_managed_remote("1:2", 3, delay=0.0)
                c_nat, _c_w, _c_l, c_srv, c_thr, c_peer = self._spawn_managed_remote("2:3", 3, delay=0.015)
                c_res = (c_nat, c_srv, c_thr, c_peer)
                p_b = PipelinePeer(b_peer, "fixture", 3, [(1, 2)], 128, width=2)
                p_c = PipelinePeer(c_peer, "fixture", 3, [(2, 3)], 128, width=2)
                runner = PipelineCoordinator([(a_nat, 0, 0, 1), (p_b, 0, 1, 2), (p_c, 0, 2, 3)], 3, 128, 2)
                b_pid = b_nat.process.pid
            try:
                # 1) Direct VERIFY -> concurrent snapshot on remote B -> COMMIT completes immediately!
                h0 = a_nat.verify_segment(0, 0, [1, 11, 12], "-", emits_token=False)
                h1 = p_b.verify_segment(0, 0, [1, 11, 12], h0, emits_token=False)
                self.assertEqual(b_w.pending_verify, [3])

                snap_res = {}
                def call_b_snapshot():
                    t0 = time.monotonic()
                    snap_res["reply"] = b_link.handle({"op": "placement", "request": {"action": "snapshot", "pid": b_pid}})
                    snap_res["elapsed"] = time.monotonic() - t0

                t_snap = threading.Thread(target=call_b_snapshot, daemon=True)
                t_snap.start()
                time.sleep(0.05)  # snapshot is now waiting on B's _placement_cond (locks released!)
                # COMMIT on B must NOT block for 15s!
                t_c0 = time.monotonic()
                p_b.commit_segment(0, 3)
                commit_dt = time.monotonic() - t_c0
                t_snap.join(timeout=3.0)
                self.assertFalse(t_snap.is_alive())
                self.assertLess(commit_dt, 1.0)
                self.assertLess(snap_res["elapsed"], 1.5)
                self.assertIn("1", snap_res["reply"]["layers"])
                # Reset before continuous speculative generation test
                a_nat.commit_segment(0, 3)
                runner.reset()

                # 2) Continuous speculative decoding + repeated remote snapshot/move/limits/policy on B
                gen_out, gen_err = [], []
                started = threading.Event()
                def run_gen():
                    try:
                        for i, tok in enumerate(runner.generate([1], 36, spec_lookup=False, draft_target=2)):
                            gen_out.append(tok)
                            if i == 1:
                                started.set()
                    except BaseException as exc:
                        gen_err.append(exc)

                a_c0 = int(a_nat._call("STATS", "STAGE_HAND").split()[2], 16)
                b_c0 = int(b_nat._call("STATS", "STAGE_HAND").split()[2], 16)
                c_c0 = int(c_res[0]._call("STATS", "STAGE_HAND").split()[2], 16) if c_res else 0

                t_gen = threading.Thread(target=run_gen, daemon=True)
                t_gen.start()
                self.assertTrue(started.wait(timeout=3.0))
                t_ops0 = time.monotonic()
                r_snap = b_link.handle({"op": "placement", "request": {"action": "snapshot", "pid": b_pid}})
                self.assertIn("1", r_snap["layers"])
                r_move = b_link.handle({"op": "placement", "request": {"action": "move", "pid": b_pid, "layer": 1, "experts": [0], "target": "ram"}})
                self.assertTrue(r_move["ok"])
                r_lim = b_link.handle({"op": "placement", "request": {"action": "limits", "pid": b_pid, "layer": 1,
                                                                      "limits": {"gpu": 2, "ram": 2, "file": 2}}})
                self.assertTrue(r_lim["ok"])
                r_pol = b_link.handle({"op": "placement", "request": {"action": "policy", "pid": b_pid, "win": 6, "min_miss": 2, "cpu_first": False}})
                self.assertTrue(r_pol["ok"])
                self.assertLess(time.monotonic() - t_ops0, 3.0)

                t_gen.join(timeout=10.0)
                self.assertFalse(t_gen.is_alive())
                self.assertEqual(gen_err, [])
                pos_with = runner.pos
                a_stats = a_nat._call("STATS", "STAGE_HAND").split()
                b_stats = b_nat._call("STATS", "STAGE_HAND").split()
                c_stats = c_res[0]._call("STATS", "STAGE_HAND").split() if c_res else None
                self.assertEqual(int(a_stats[1]), 0)
                self.assertEqual(int(b_stats[1]), 0)
                if c_stats:
                    self.assertEqual(int(c_stats[1]), 0)
                a_commits_with = int(a_stats[2], 16) - a_c0
                b_commits_with = int(b_stats[2], 16) - b_c0
                c_commits_with = (int(c_stats[2], 16) - c_c0) if c_stats else 0
                a_segs_with = a_nat._call("SEGS", "STAGE_HAND").split()[2]
                b_segs_with = b_nat._call("SEGS", "STAGE_HAND").split()[2]
                c_segs_with = c_res[0]._call("SEGS", "STAGE_HAND").split()[2] if c_res else ""
                runner.reset()

                # Control run with zero placement requests: exact token array, final pos, per-segment positions,
                # commit counts (STATS), and zero residual pending match!
                a_c1 = int(a_nat._call("STATS", "STAGE_HAND").split()[2], 16)
                b_c1 = int(b_nat._call("STATS", "STAGE_HAND").split()[2], 16)
                c_c1 = int(c_res[0]._call("STATS", "STAGE_HAND").split()[2], 16) if c_res else 0
                baseline = list(runner.generate([1], 36, spec_lookup=False, draft_target=2))
                a_stats_b = a_nat._call("STATS", "STAGE_HAND").split()
                b_stats_b = b_nat._call("STATS", "STAGE_HAND").split()
                c_stats_b = c_res[0]._call("STATS", "STAGE_HAND").split() if c_res else None
                self.assertEqual(gen_out, baseline)
                self.assertEqual(runner.pos, pos_with)
                self.assertEqual(int(a_stats_b[1]), 0)
                self.assertEqual(int(b_stats_b[1]), 0)
                self.assertEqual(a_segs_with, a_nat._call("SEGS", "STAGE_HAND").split()[2])
                self.assertEqual(b_segs_with, b_nat._call("SEGS", "STAGE_HAND").split()[2])
                self.assertEqual(a_commits_with, int(a_stats_b[2], 16) - a_c1)
                self.assertEqual(b_commits_with, int(b_stats_b[2], 16) - b_c1)
                self.assertGreater(int(a_nat._call("PIGGIES", "STAGE_HAND").split()[2], 16), 0)
                if c_stats_b:
                    self.assertEqual(int(c_stats_b[1]), 0)
                    self.assertEqual(c_segs_with, c_res[0]._call("SEGS", "STAGE_HAND").split()[2])
                    self.assertEqual(c_commits_with, int(c_stats_b[2], 16) - c_c1)
                runner.reset(release=True)
            finally:
                for peer_obj in (b_peer, _a_p) + ((c_res[3],) if c_res else ()):
                    peer_obj.close()
                for srv, thr in ((a_srv, a_thr), (b_srv, b_thr)) + (((c_res[1], c_res[2]),) if c_res else ()):
                    srv.shutdown()
                    thr.join(timeout=2)
                for nat in (a_nat, b_nat) + ((c_res[0],) if c_res else ()):
                    nat.close()

    def test_policy_rollback_restores_auto_mode_and_reports_rollback_failure(self):
        """Tests 5, 6, 7, 9: save failure, partial remote failure, prior explicit policy, pins/limits preservation."""
        # Test 5: Unsaved policy + save_policy failure -> rolls back via POLICY AUTO to policy_explicit=False
        self.assertFalse(ctl.has_saved_policy())
        self.assertFalse(self.child.control.policy_explicit)
        # Apply manual pin & layer cap first (Test 9: must survive POLICY -> POLICY AUTO round-trip!)
        self.call("move", layer=0, experts=[0], target="ram")
        self.call("limits", layer=0, limits={"gpu": 2, "ram": 2, "file": 2})
        self.assertEqual(self.child.control.pins[0], {0})
        self.assertEqual(self.child.control.caps[0], {"gpu": 2, "ram": 2, "file": 2})

        with patch.object(manager, "save_policy", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                manager.dispatch(self.app, "policy", {"win": 10, "min_miss": 2, "cpu_first": False})
        self.assertFalse(ctl.has_saved_policy())
        self.assertFalse(self.child.control.policy_explicit)
        self.assertEqual(self.child.commands[-1], "POLICY AUTO")
        # Pins & caps preserved after POLICY AUTO!
        self.assertEqual(self.child.control.pins[0], {0})
        self.assertEqual(self.child.control.caps[0], {"gpu": 2, "ram": 2, "file": 2})

        # Test 6: Unsaved policy + partial remote PC failure -> PC A rolls back via POLICY AUTO
        remote_calls = []
        def failing_remote(req):
            remote_calls.append(req)
            raise StageError("stage busy")

        with patch.object(manager, "_targets", return_value={
            "local": (self.child.pid, lambda req: self.child.control.execute(self.child, req, binary=False)),
            "remote_b": (999, failing_remote),
        }):
            with self.assertRaisesRegex(ValueError, "remote_b"):
                manager.dispatch(self.app, "policy", {"win": 10, "min_miss": 2, "cpu_first": False})
        self.assertFalse(ctl.has_saved_policy())
        self.assertFalse(self.child.control.policy_explicit)
        self.assertEqual(self.child.commands[-1], "POLICY AUTO")

        # Also verify rollback failure is reported (not silently ignored!)
        rb_fail = [False]
        def flaky_local(req):
            if req.get("action") == "policy_rollback":
                rb_fail[0] = True
                raise ValueError("pipe broken")
            return self.child.control.execute(self.child, req, binary=False)

        with patch.object(manager, "_targets", return_value={
            "local": (self.child.pid, flaky_local),
            "remote_b": (999, failing_remote),
        }):
            with self.assertRaisesRegex(ValueError, r"이전 정책 복원 실패:.*local \(pipe broken\)"):
                manager.dispatch(self.app, "policy", {"win": 10, "min_miss": 2, "cpu_first": False})
        self.assertTrue(rb_fail[0])
        # Reset local control back to auto for Test 7
        self.child.control.execute(self.child, {"action": "policy_auto", "pid": self.child.pid}, binary=False)

        # Test 7: Existing explicit policy + change failure -> restores previous explicit policy
        manager.dispatch(self.app, "policy", {"win": 12, "min_miss": 3, "cpu_first": False})
        self.assertTrue(ctl.has_saved_policy())
        self.assertTrue(self.child.control.policy_explicit)
        with patch.object(manager, "save_policy", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                manager.dispatch(self.app, "policy", {"win": 20, "min_miss": 4, "cpu_first": True})
        self.assertTrue(self.child.control.policy_explicit)
        self.assertEqual(self.child.control.policy, {"win": 12, "min_miss": 3, "cpu_first": False})
        self.assertEqual(self.child.commands[-1], "POLICY 12 3 0")

        # activate(explicit_policy=False) on a previously-explicit engine returns it to POLICY AUTO
        self.child.control.execute(self.child, {"action": "activate", "pid": self.child.pid,
                                                "route": "r1", "layers": None, "explicit_policy": False,
                                                **ctl.DEFAULT}, binary=False)
        self.assertFalse(self.child.control.policy_explicit)
        self.assertEqual(self.child.commands[-1], "POLICY AUTO")

    def test_worker_replacement_lease_expiry_and_reset_reject_stale_pid_placement(self):
        """Test 10: ManagedLink.replace, lease expiry, and reset reject stale PID placement."""
        now = [100.0]
        clock = lambda: now[0]
        nat1, w1, link, srv1, thr1, peer1 = self._spawn_managed_remote("1:2", 2, lease_seconds=10, clock=clock)
        nat2, w2, _l2, srv2, thr2, peer2 = self._spawn_managed_remote("1:2", 2, lease_seconds=10, clock=clock)
        try:
            old_pid = nat1.process.pid
            new_pid = nat2.process.pid
            self.assertNotEqual(old_pid, new_pid)

            # Open lease on w1, expire it, takeover with new owner + reset
            sid_a = "a" * 32
            sid_b = "b" * 32
            self.assertEqual(link.handle({"op": "open", "session": sid_a, "id": 0, "identity": w1.identity}), {"opened": True})
            now[0] += 11.0  # lease expired
            self.assertEqual(link.handle({"op": "open", "session": sid_b, "id": 0, "identity": w1.identity}), {"opened": True})
            self.assertEqual(link.handle({"op": "reset", "session": sid_b, "id": 1}), {"reset": True})

            # Replace adapter in ManagedLink with w2 (new engine PID)
            link.replace(w2)
            # Stale PID request targeting old_pid MUST be rejected and never applied to w2!
            with self.assertRaises(StageError):
                link.handle({"op": "placement", "request": {"action": "move", "pid": old_pid, "layer": 1, "experts": [0], "target": "ram"}})
            # Valid PID request for new_pid succeeds on w2
            ok = link.handle({"op": "placement", "request": {"action": "snapshot", "pid": new_pid}})
            self.assertIn("1", ok["layers"])
        finally:
            peer1.close()
            peer2.close()
            srv1.shutdown(); thr1.join(timeout=2)
            srv2.shutdown(); thr2.join(timeout=2)
            nat1.close()
            nat2.close()

    def test_remote_policy_reply_loss_retry_idempotency_and_rollback(self):
        """3rd-round Tests 1, 2, 3: 1st reply lost, both replies lost, and retry+save failure rollback."""
        import basalama.native_stage as ns

        b_nat, b_w, b_link, b_srv, b_thr, b_peer = self._spawn_managed_remote("1:2", 3)
        try:
            b_pid = b_nat.process.pid
            b_ctl = b_nat.expert_activity.control
            b_sent = []
            orig_b_send = b_ctl._send
            def spy_b_send(proc, cmd, binary):
                b_sent.append(cmd)
                return orig_b_send(proc, cmd, binary)
            b_ctl._send = spy_b_send

            # --- Test 1 & 3: 1st reply lost -> Peer._exchange retries with same request_id; save_policy fails ---
            drops = [1]
            orig_signed_read = ns.signed_read
            def drop_policy_reply(sock, key, nonce, prefix, timeout):
                res = orig_signed_read(sock, key, nonce, prefix, timeout)
                if prefix.startswith(b"A") and drops[0] > 0 and isinstance(res, dict) and "previous_explicit" in res:
                    drops[0] -= 1
                    raise OSError("simulated reply loss after remote apply")
                return res

            ep_b = (*b_srv.server_address, b"fixture-key", b_pid)
            with patch.object(ns, "signed_read", drop_policy_reply), \
                 patch.object(manager, "save_policy", side_effect=OSError("disk full")), \
                 patch.object(manager, "_targets", return_value={
                     "local": (self.child.pid, lambda req: self.child.control.execute(self.child, req, binary=False)),
                     "remote_b": (b_pid, lambda req: manager._remote("remote_b", ep_b, req)),
                 }):
                with self.assertRaises(OSError):
                    manager.dispatch(self.app, "policy", {"win": 10, "min_miss": 2, "cpu_first": False})

            # B received POLICY 10 2 0 ONLY ONCE (not twice on retry!), then rolled back with POLICY AUTO!
            self.assertEqual(b_sent, ["POLICY 10 2 0", "POLICY AUTO"])
            self.assertFalse(self.child.control.policy_explicit)
            self.assertFalse(b_ctl.policy_explicit)
            self.assertEqual(self.child.commands[-1], "POLICY AUTO")

            # --- Test 2a: BOTH replies lost -> dispatch rolls back uncertain PC via policy_rollback ---
            b_sent.clear()
            drops[0] = 2
            with patch.object(ns, "signed_read", drop_policy_reply), \
                 patch.object(manager, "_targets", return_value={
                     "local": (self.child.pid, lambda req: self.child.control.execute(self.child, req, binary=False)),
                     "remote_b": (b_pid, lambda req: manager._remote("remote_b", ep_b, req)),
                 }):
                with self.assertRaises(StageError):
                    manager.dispatch(self.app, "policy", {"win": 10, "min_miss": 2, "cpu_first": False})

            self.assertEqual(b_sent, ["POLICY 10 2 0", "POLICY AUTO"])
            self.assertFalse(self.child.control.policy_explicit)
            self.assertFalse(b_ctl.policy_explicit)

            # --- Test 2b: BOTH replies lost AND policy_rollback also fails -> reports uncertain PC name ---
            b_sent.clear()
            def drop_all_policy_and_rollback(sock, key, nonce, prefix, timeout):
                res = orig_signed_read(sock, key, nonce, prefix, timeout)
                if prefix.startswith(b"A") and isinstance(res, dict) and ("previous_explicit" in res or "rolled_back" in res):
                    raise OSError("link dead")
                return res

            with patch.object(ns, "signed_read", drop_all_policy_and_rollback), \
                 patch.object(manager, "_targets", return_value={
                     "local": (self.child.pid, lambda req: self.child.control.execute(self.child, req, binary=False)),
                     "remote_b": (b_pid, lambda req: manager._remote("remote_b", ep_b, req)),
                 }):
                with self.assertRaisesRegex(ValueError, r"remote_b \(응답 유실·복구 미확정:"):
                    manager.dispatch(self.app, "policy", {"win": 10, "min_miss": 2, "cpu_first": False})
            # Local A was still cleanly rolled back to auto mode
            self.assertFalse(self.child.control.policy_explicit)
        finally:
            b_peer.close()
            b_srv.shutdown()
            b_thr.join(timeout=2)
            b_nat.close()

    def test_bind_split_failure_restores_remote_policy_both_directions(self):
        """3rd-round Tests 4 & 5: bind_split failure restores prior remote policy (auto<->explicit) and same-PC restore failure."""
        b_nat, _b_w, _b_l, b_srv, b_thr, b_peer = self._spawn_managed_remote("1:2", 3)
        try:
            b_pid = b_nat.process.pid
            b_ctl = b_nat.expert_activity.control

            class FailingPeer:
                address = ("127.0.0.1", 1)
                key = b"fixture-key"
                timeout = 5
                def call(self, req):
                    return {"error": "stage busy"}

            plan = SimpleNamespace(route="route-x", expert_snapshot=None, model="m", arch="a", context=4096, kv_cache="q8")

            # Test 4: Central auto mode, remote B has explicit POLICY 12 3 0, PC C fails -> B restored to POLICY 12 3 0
            b_ctl.execute(b_nat.process, {"action": "policy", "pid": b_pid, "win": 12, "min_miss": 3, "cpu_first": False},
                          b_nat.segments, binary=True)
            self.assertTrue(b_ctl.policy_explicit)
            self.assertFalse(ctl.has_saved_policy())
            with self.assertRaisesRegex(ValueError, "pc_c · stage busy"):
                manager.bind_split(self.session, None, plan, {"pc_b": b_peer, "pc_c": FailingPeer()})
            self.assertTrue(b_ctl.policy_explicit)
            self.assertEqual(b_ctl.policy, {"win": 12, "min_miss": 3, "cpu_first": False})

            # Test 5a: Central explicit POLICY 7 2 0, remote B in auto mode, PC C fails -> B restored to auto mode
            b_ctl.execute(b_nat.process, {"action": "policy_auto", "pid": b_pid}, b_nat.segments, binary=True)
            self.assertFalse(b_ctl.policy_explicit)
            ctl.save_policy({"win": 7, "min_miss": 2, "cpu_first": False})
            with self.assertRaisesRegex(ValueError, "pc_c · stage busy"):
                manager.bind_split(self.session, None, plan, {"pc_b": b_peer, "pc_c": FailingPeer()})
            self.assertFalse(b_ctl.policy_explicit)

            # Test 5b: Same PC: policy applied in activate, then restore fails -> PC restores its own prior auto mode
            with self.assertRaises(ValueError):
                b_ctl.execute(b_nat.process, {
                    "action": "activate", "pid": b_pid, "route": "r-bad",
                    "layers": {"99": {"tiers": "0120", "limits": {"gpu": None, "ram": None, "file": None}, "pins": []}},
                    "explicit_policy": True, "win": 9, "min_miss": 2, "cpu_first": False,
                }, b_nat.segments, binary=True)
            self.assertFalse(b_ctl.policy_explicit)
        finally:
            b_peer.close()
            b_srv.shutdown()
            b_thr.join(timeout=2)
            b_nat.close()

    def test_managed_link_replace_aborts_waiting_placement_without_deadlock(self):
        """3rd-round Test 6: snapshot waiting on unconfirmed VERIFY + ManagedLink.replace(None) -> no 15s stall."""
        import threading
        b_nat, b_w, b_link, b_srv, b_thr, b_peer = self._spawn_managed_remote("1:2", 3)
        try:
            b_pid = b_nat.process.pid
            sid = "c" * 32
            self.assertEqual(b_link.handle({"op": "open", "session": sid, "id": 0, "identity": b_w.identity}), {"opened": True})
            v_res = b_link.handle({"op": "verify", "session": sid, "id": 1, "seg": 0, "pos": 0,
                                   "tokens": [1, 11, 12], "hidden": "0001000b000c"})
            self.assertIn("hidden", v_res)
            self.assertEqual(b_w.pending_verify, [3])

            snap_res = {}
            def run_snap():
                t0 = time.monotonic()
                try:
                    snap_res["ok"] = b_link.handle({"op": "placement", "request": {"action": "snapshot", "pid": b_pid}})
                except BaseException as exc:
                    snap_res["err"] = exc
                snap_res["dt"] = time.monotonic() - t0

            t = threading.Thread(target=run_snap, daemon=True)
            t.start()
            time.sleep(0.05)

            t_rep = time.monotonic()
            b_link.replace(None)
            rep_dt = time.monotonic() - t_rep
            t.join(timeout=2.0)

            self.assertFalse(t.is_alive())
            self.assertLess(rep_dt, 1.0)
            self.assertLess(snap_res["dt"], 1.0)
            self.assertIsInstance(snap_res.get("err"), StageError)
            self.assertEqual(str(snap_res["err"]), "stage unavailable")
        finally:
            b_peer.close()
            b_srv.shutdown()
            b_thr.join(timeout=2)
            b_nat.close()

    def test_waiting_placement_cancelled_on_ownership_change_reset_and_release(self):
        """3rd-round Tests 7 & 8: lease expiry takeover (same PID), reset, and release cancel waiting placement."""
        import threading
        now = [200.0]
        b_nat, b_w, b_link, b_srv, b_thr, b_peer = self._spawn_managed_remote("1:2", 3, lease_seconds=10, clock=lambda: now[0])
        try:
            b_pid = b_nat.process.pid
            b_ctl = b_nat.expert_activity.control

            # Test 7: Session A owns + VERIFY -> policy waits -> lease expires -> Session B open+reset (same PID)
            sid_a, sid_b = "a" * 32, "b" * 32
            self.assertEqual(b_link.handle({"op": "open", "session": sid_a, "id": 0, "identity": b_w.identity}), {"opened": True})
            b_link.handle({"op": "verify", "session": sid_a, "id": 1, "seg": 0, "pos": 0,
                           "tokens": [1, 11, 12], "hidden": "0001000b000c"})

            wait_res = {}
            def run_policy():
                t0 = time.monotonic()
                try:
                    wait_res["ok"] = b_link.handle({"op": "placement", "request": {
                        "action": "policy", "pid": b_pid, "win": 10, "min_miss": 2, "cpu_first": False}})
                except BaseException as exc:
                    wait_res["err"] = exc
                wait_res["dt"] = time.monotonic() - t0

            t = threading.Thread(target=run_policy, daemon=True)
            t.start()
            time.sleep(0.05)

            now[0] += 11.0  # Session A lease expires
            self.assertEqual(b_link.handle({"op": "open", "session": sid_b, "id": 0, "identity": b_w.identity}), {"opened": True})
            self.assertEqual(b_link.handle({"op": "reset", "session": sid_b, "id": 1}), {"reset": True})
            t.join(timeout=2.0)

            self.assertFalse(t.is_alive())
            self.assertLess(wait_res["dt"], 1.0)
            self.assertIsInstance(wait_res.get("err"), StageError)
            self.assertEqual(str(wait_res["err"]), "stage session changed")
            self.assertFalse(b_ctl.policy_explicit)

            # Test 8a: Waiting placement + reset
            b_link.handle({"op": "verify", "session": sid_b, "id": 2, "seg": 0, "pos": 0,
                           "tokens": [1, 11, 12], "hidden": "0001000b000c"})
            wait_res.clear()
            t = threading.Thread(target=run_policy, daemon=True)
            t.start()
            time.sleep(0.05)
            self.assertEqual(b_link.handle({"op": "reset", "session": sid_b, "id": 3}), {"reset": True})
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive())
            self.assertLess(wait_res["dt"], 1.0)
            self.assertEqual(str(wait_res.get("err")), "stage session changed")
            self.assertFalse(b_ctl.policy_explicit)

            # Test 8b: Waiting placement + release
            b_link.handle({"op": "verify", "session": sid_b, "id": 4, "seg": 0, "pos": 0,
                           "tokens": [1, 11, 12], "hidden": "0001000b000c"})
            wait_res.clear()
            t = threading.Thread(target=run_policy, daemon=True)
            t.start()
            time.sleep(0.05)
            self.assertEqual(b_link.handle({"op": "release", "session": sid_b, "id": 5}), {"reset": True})
            t.join(timeout=2.0)
            self.assertFalse(t.is_alive())
            self.assertLess(wait_res["dt"], 1.0)
            self.assertEqual(str(wait_res.get("err")), "stage session changed")
            self.assertFalse(b_ctl.policy_explicit)
        finally:
            b_peer.close()
            b_srv.shutdown()
            b_thr.join(timeout=2)
            b_nat.close()

    def test_auto_mode_recovery_preserves_ram_pins_and_slot_limits_in_snapshot(self):
        """3rd-round Tests 9 & 10 (Python/wire): POLICY AUTO preserves manual RAM pins & layer slot limits."""
        self.call("move", layer=0, experts=[0], target="ram")
        self.call("limits", layer=0, limits={"gpu": 2, "ram": 2, "file": 2})
        self.child.control.execute(self.child, {"action": "policy", "pid": self.child.pid,
                                                "win": 10, "min_miss": 2, "cpu_first": False}, binary=False)
        self.assertTrue(self.child.control.policy_explicit)
        self.child.control.execute(self.child, {"action": "policy_auto", "pid": self.child.pid}, binary=False)
        snap = self.call("snapshot")
        self.assertFalse(snap["policy_explicit"])
        self.assertEqual(snap["layers"]["0"]["pins"], [0])
        self.assertEqual(snap["layers"]["0"]["limits"], {"gpu": 2, "ram": 2, "file": 2})

    def test_bind_split_activation_reply_loss_restores_policy_layers_pins_caps_and_bound(self):
        """4th-round Tests 1, 2, 3, 9: activation reply loss (1x, 2x, layer-only, rollback reply loss)."""
        import basalama.native_stage as ns
        b_nat, _b_w, _b_l, b_srv, b_thr, b_peer = self._spawn_managed_remote("1:2", 3)
        try:
            b_pid = b_nat.process.pid
            b_ctl = b_nat.expert_activity.control
            b_sent = []
            orig_b_send = b_ctl._send
            def spy_b_send(proc, cmd, binary):
                b_sent.append(cmd)
                return orig_b_send(proc, cmd, binary)
            b_ctl._send = spy_b_send

            initial_snap = b_ctl.execute(b_nat.process, {"action": "snapshot", "pid": b_pid}, b_nat.segments, binary=True)
            preset_layers = {
                "1": {"tiers": "1012", "limits": {"gpu": 1, "ram": 2, "file": 1}, "pins": [0]},
            }
            plan = SimpleNamespace(
                route="route-preset",
                expert_snapshot={"pc_b": preset_layers},
                model="m", arch="a", context=4096, kv_cache="q8",
            )

            class FailingPeer:
                address = ("127.0.0.1", 1)
                key = b"fixture-key"
                timeout = 5
                def call(self, req):
                    return {"error": "stage busy"}

            orig_signed_read = ns.signed_read

            # --- Test 1: Policy + layer preset simultaneous apply, 1st reply lost, PC C fails -> full restore ---
            ctl.save_policy({"win": 7, "min_miss": 2, "cpu_first": False})
            drops = [1]
            def drop_activate_replies(sock, key, nonce, prefix, timeout):
                res = orig_signed_read(sock, key, nonce, prefix, timeout)
                if prefix.startswith(b"A") and drops[0] > 0 and isinstance(res, dict) and "policy_changed" in res:
                    drops[0] -= 1
                    raise OSError("simulated activate reply drop")
                return res

            plan_two = SimpleNamespace(
                route="route-preset",
                expert_snapshot={"pc_b": preset_layers, "pc_c": preset_layers},
                model="m", arch="a", context=4096, kv_cache="q8",
            )
            b_sent.clear()
            with patch.object(ns, "signed_read", drop_activate_replies):
                with self.assertRaisesRegex(ValueError, "pc_c · stage busy"):
                    manager.bind_split(self.session, None, plan_two, {"pc_b": b_peer, "pc_c": FailingPeer()})
            snap_after = b_ctl.execute(b_nat.process, {"action": "snapshot", "pid": b_pid}, b_nat.segments, binary=True)
            self.assertEqual(snap_after["layers"], initial_snap["layers"])
            self.assertFalse(b_ctl.policy_explicit)
            self.assertIsNone(b_ctl.bound)

            # --- Test 2: Policy + layer preset simultaneous apply, BOTH replies lost -> full restore (tiers/limits/pins/bound/policy) ---
            b_sent.clear()
            drops[0] = 2
            with patch.object(ns, "signed_read", drop_activate_replies):
                with self.assertRaises(StageError):
                    manager.bind_split(self.session, None, plan, {"pc_b": b_peer})
            snap_after = b_ctl.execute(b_nat.process, {"action": "snapshot", "pid": b_pid}, b_nat.segments, binary=True)
            self.assertEqual(snap_after["layers"], initial_snap["layers"])
            self.assertFalse(b_ctl.policy_explicit)
            self.assertIsNone(b_ctl.bound)
            self.assertIn("POLICY AUTO", b_sent)

            # --- Test 3: Layer-only preset (no policy change), BOTH replies lost -> restores layers without POLICY cmd ---
            ctl.POLICY.unlink(missing_ok=True)
            self.assertFalse(ctl.has_saved_policy())
            b_sent.clear()
            drops[0] = 2
            with patch.object(ns, "signed_read", drop_activate_replies):
                with self.assertRaises(StageError):
                    manager.bind_split(self.session, None, plan, {"pc_b": b_peer})
            snap_after = b_ctl.execute(b_nat.process, {"action": "snapshot", "pid": b_pid}, b_nat.segments, binary=True)
            self.assertEqual(snap_after["layers"], initial_snap["layers"])
            self.assertIsNone(b_ctl.bound)
            self.assertFalse(any(cmd.startswith("POLICY") for cmd in b_sent))

            # --- Test 9: Rollback command itself loses 1st reply & retries -> idempotent, no duplicate SET/POLICY ---
            ctl.save_policy({"win": 7, "min_miss": 2, "cpu_first": False})
            b_sent.clear()
            act_drops = [2]
            rb_drops = [1]
            def drop_activate_and_rollback(sock, key, nonce, prefix, timeout):
                res = orig_signed_read(sock, key, nonce, prefix, timeout)
                if prefix.startswith(b"A") and isinstance(res, dict):
                    if act_drops[0] > 0 and "policy_changed" in res:
                        act_drops[0] -= 1
                        raise OSError("activate reply lost")
                    if rb_drops[0] > 0 and "rolled_back" in res:
                        rb_drops[0] -= 1
                        raise OSError("rollback reply lost")
                return res

            with patch.object(ns, "signed_read", drop_activate_and_rollback):
                with self.assertRaises(StageError):
                    manager.bind_split(self.session, None, plan, {"pc_b": b_peer})
            snap_after = b_ctl.execute(b_nat.process, {"action": "snapshot", "pid": b_pid}, b_nat.segments, binary=True)
            self.assertEqual(snap_after["layers"], initial_snap["layers"])
            self.assertFalse(b_ctl.policy_explicit)
            self.assertIsNone(b_ctl.bound)
            self.assertEqual(b_sent.count("POLICY AUTO"), 1)
            self.assertEqual(sum(1 for c in b_sent if c.startswith("SET ")), 2)  # 1 apply + 1 rollback (NOT 2 rollbacks!)
        finally:
            b_peer.close()
            b_srv.shutdown()
            b_thr.join(timeout=2)
            b_nat.close()

    def test_same_pc_layer_restore_and_policy_rollback_both_fail_reports_both_and_keeps_state(self):
        """4th-round Test 4: layer SET fails + policy rollback fails -> reports both errors & current policy, preserves recovery meta."""
        b_nat, _b_w, _b_l, b_srv, b_thr, b_peer = self._spawn_managed_remote("1:2", 3)
        try:
            b_pid = b_nat.process.pid
            b_ctl = b_nat.expert_activity.control
            orig_send = b_ctl._send
            fail_policy_auto = [True]
            def flaky_send(proc, cmd, binary):
                if cmd.startswith("SET "):
                    raise ValueError("mock layer error")
                if cmd == "POLICY AUTO" and fail_policy_auto[0]:
                    raise ValueError("mock rollback pipe error")
                return orig_send(proc, cmd, binary)

            preset_layers = {
                "1": {"tiers": "1012", "limits": {"gpu": 1, "ram": 2, "file": 1}, "pins": [0]},
            }
            req_id = "act-double-fail-1"
            with patch.object(b_ctl, "_send", flaky_send):
                with self.assertRaises(ValueError) as cm:
                    b_ctl.execute(b_nat.process, {
                        "action": "activate", "pid": b_pid, "route": "r-fail", "layers": preset_layers,
                        "explicit_policy": True, "win": 7, "min_miss": 2, "cpu_first": False,
                        "request_id": req_id,
                    }, b_nat.segments, binary=True)
            msg = str(cm.exception)
            self.assertIn("mock layer error", msg)
            self.assertIn("mock rollback pipe error", msg)
            self.assertIn("명시적 POLICY 7 2 0", msg)
            # Python state MUST remain truthful to the engine (explicit=True, not silently flipped to False!)
            self.assertTrue(b_ctl.policy_explicit)
            self.assertEqual(b_ctl.policy, {"win": 7, "min_miss": 2, "cpu_first": False})

            # Once link recovers, follow-up activation_rollback using the preserved req_id restores auto mode!
            fail_policy_auto[0] = False
            rb = b_ctl.execute(b_nat.process, {
                "action": "activation_rollback", "pid": b_pid, "target_request_id": req_id, "request_id": "rb-1",
            }, b_nat.segments, binary=True)
            self.assertTrue(rb["rolled_back"])
            self.assertFalse(b_ctl.policy_explicit)
        finally:
            b_peer.close()
            b_srv.shutdown()
            b_thr.join(timeout=2)
            b_nat.close()

    def test_cancelled_placement_reply_loss_retry_stays_cancelled_on_takeover_reset_and_release(self):
        """4th-round Tests 5 & 6: session change / reset / release cancel reply lost -> Peer._exchange retry stays cancelled."""
        import threading
        import basalama.native_stage as ns
        now = [300.0]
        b_nat, b_w, b_link, b_srv, b_thr, b_peer = self._spawn_managed_remote("1:2", 3, lease_seconds=10, clock=lambda: now[0])
        try:
            b_pid = b_nat.process.pid
            b_ctl = b_nat.expert_activity.control
            ep_b = (*b_srv.server_address, b"fixture-key", b_pid)
            orig_signed_read = ns.signed_read

            for case in ("takeover", "reset", "release"):
                sid_a = ("a" if case == "takeover" else "c" if case == "reset" else "e") * 32
                sid_b = "b" * 32
                self.assertEqual(b_link.handle({"op": "open", "session": sid_a, "id": 0, "identity": b_w.identity}), {"opened": True})
                b_link.handle({"op": "verify", "session": sid_a, "id": 1, "seg": 0, "pos": 0,
                               "tokens": [1, 11, 12], "hidden": "0001000b000c"})

                drops = [1]
                def drop_cancel_reply(sock, key, nonce, prefix, timeout):
                    res = orig_signed_read(sock, key, nonce, prefix, timeout)
                    if prefix.startswith(b"A") and drops[0] > 0 and isinstance(res, dict) and res.get("error") == "stage session changed":
                        drops[0] -= 1
                        raise OSError("cancel reply lost on wire")
                    return res

                res_box = {}
                def run_remote_policy():
                    try:
                        with patch.object(ns, "signed_read", drop_cancel_reply):
                            res_box["ok"] = manager._remote("pc_b", ep_b, {
                                "action": "policy", "pid": b_pid, "request_id": f"cancel-{case}",
                                "win": 10, "min_miss": 2, "cpu_first": False,
                            })
                    except BaseException as exc:
                        res_box["err"] = exc

                t = threading.Thread(target=run_remote_policy, daemon=True)
                t.start()
                time.sleep(0.06)

                if case == "takeover":
                    now[0] += 11.0
                    self.assertEqual(b_link.handle({"op": "open", "session": sid_b, "id": 0, "identity": b_w.identity}), {"opened": True})
                    self.assertEqual(b_link.handle({"op": "reset", "session": sid_b, "id": 1}), {"reset": True})
                elif case == "reset":
                    self.assertEqual(b_link.handle({"op": "reset", "session": sid_a, "id": 2}), {"reset": True})
                else:
                    self.assertEqual(b_link.handle({"op": "release", "session": sid_a, "id": 2}), {"reset": True})

                t.join(timeout=3.0)
                self.assertFalse(t.is_alive())
                self.assertEqual(drops[0], 0)  # Cancel reply WAS dropped and Peer._exchange DID retry!
                self.assertIsInstance(res_box.get("err"), ValueError)
                self.assertIn("stage session changed", str(res_box["err"]))
                self.assertFalse(b_ctl.policy_explicit)

                if case == "takeover":
                    b_link.handle({"op": "release", "session": sid_b, "id": 2})
                elif case == "reset":
                    b_link.handle({"op": "release", "session": sid_a, "id": 3})
        finally:
            b_peer.close()
            b_srv.shutdown()
            b_thr.join(timeout=2)
            b_nat.close()

    def test_request_id_mismatch_and_unknown_or_stale_rollback_rejected(self):
        """4th-round Tests 7 & 8: mismatched args for same request_id rejected; unknown/expired/stale rollback rejected."""
        # Test 7: Same request_id with different args rejected in Control
        self.child.control.execute(self.child, {
            "action": "policy", "pid": self.child.pid, "request_id": "req-dup",
            "win": 10, "min_miss": 2, "cpu_first": False,
        }, binary=False)
        with self.assertRaisesRegex(ValueError, "일치하지 않습니다"):
            self.child.control.execute(self.child, {
                "action": "policy", "pid": self.child.pid, "request_id": "req-dup",
                "win": 20, "min_miss": 3, "cpu_first": True,
            }, binary=False)

        # Test 8a: Unknown / expired target_request_id MUST NOT report false-positive rollback success
        with self.assertRaisesRegex(ValueError, "복구 대상 요청 정보를 찾을 수 없습니다"):
            self.child.control.execute(self.child, {
                "action": "policy_rollback", "pid": self.child.pid,
                "target_request_id": "nonexistent-or-expired", "request_id": "rb-miss",
            }, binary=False)

        # Test 8b: Newer user edit after req-dup -> delayed rollback of req-dup MUST NOT overwrite newer policy!
        self.child.control.execute(self.child, {
            "action": "policy", "pid": self.child.pid, "request_id": "req-newer",
            "win": 15, "min_miss": 3, "cpu_first": True,
        }, binary=False)
        with self.assertRaisesRegex(ValueError, "이후 새로운 배치·정책 변경이 적용"):
            self.child.control.execute(self.child, {
                "action": "policy_rollback", "pid": self.child.pid,
                "target_request_id": "req-dup", "request_id": "rb-stale",
            }, binary=False)
        self.assertEqual(self.child.control.policy, {"win": 15, "min_miss": 3, "cpu_first": True})

    def test_split_failure_preserves_newer_edits_after_acknowledged_activation(self):
        rear = Child()
        rear.pid = 812
        worker = StageWorker(SimpleNamespace(process=rear, expert_activity=rear.activity, broken=False,
                                             stage=2, shape={"lo": 1, "hi": 2}), "model", 2, 1)
        peer = SimpleNamespace(call=worker.handle, address=("127.0.0.1", 11892), key=b"test")
        local = SimpleNamespace(process=self.child, expert_activity=self.child.activity, segments=[(0, 1)])
        plan = SimpleNamespace(route="preset", expert_snapshot={
            "local": {"0": dict(tiers="1012", limits=ctl.EMPTY, pins=[0])},
            "rear": {"1": dict(tiers="2112", limits=ctl.EMPTY, pins=[0])},
        })
        newer_limits = {"gpu": 2, "ram": 2, "file": 2}

        def fail_front(*args, **kwargs):
            # The other PC has already acknowledged activation when the front fails.
            self.assertEqual(rear.tiers[1], "2112")
            rear.call("policy", win=15, min_miss=3, cpu_first=True)
            rear.call("limits", layer=1, limits=newer_limits)
            raise ValueError("front failed")

        ctl.save_policy({"win": 7, "min_miss": 2, "cpu_first": False})
        with patch.object(self.child.control, "execute", side_effect=fail_front):
            with self.assertRaisesRegex(ValueError, "front failed.*rear.*새로운 배치"):
                manager.bind_split(self.session, local, plan, {"rear": peer})
        self.assertEqual(rear.control.policy["win"], 15)
        self.assertEqual(rear.control.caps[1], newer_limits)
        self.assertEqual(rear.tiers[1], "2112")
        self.assertEqual(rear.control.pins[1], {0})

    def test_policy_save_failure_preserves_newer_edit_on_acknowledged_pc(self):
        def edit_then_fail(values):
            self.assertEqual(self.child.control.policy["win"], 7)
            self.call("policy", win=15, min_miss=3, cpu_first=True)
            raise OSError("save failed")

        with patch.object(manager, "save_policy", side_effect=edit_then_fail):
            with self.assertRaisesRegex(ValueError, "save failed.*local.*새로운 배치"):
                manager.dispatch(self.app, "policy", {"win": 7, "min_miss": 2, "cpu_first": False})
        self.assertTrue(self.child.control.policy_explicit)
        self.assertEqual(self.child.control.policy["win"], 15)
        self.assertNotIn("POLICY AUTO", self.child.commands)

    def test_partial_manual_edit_also_invalidates_older_rollback(self):
        self.call("policy", request_id="before-edit", win=7, min_miss=2, cpu_first=False)
        self.child.fail[1] = "slot unavailable"
        with self.assertRaisesRegex(ValueError, "slot unavailable"):
            self.call("move", jobs=[dict(layer=0, target="ram", experts=[0]),
                                    dict(layer=1, target="ram", experts=[0])])
        with self.assertRaisesRegex(ValueError, "새로운 배치"):
            self.call("policy_rollback", target_request_id="before-edit", request_id="late-undo")
        self.assertEqual(self.child.control.pins[0], {0})
