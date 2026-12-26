"""Manager-to-child placement protocol tests. No user models or GPU required."""

import tempfile
import threading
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
