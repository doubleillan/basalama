"""CPU unit tests for Phase 2-4 features: presets, telemetry, live pause/TPS, and single-PC cluster simulation."""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path

_REPO = str(Path(__file__).resolve().parent.parent)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from basalama.cluster import ClusterCoordinator
from basalama.monitor import collect_telemetry, host_ram_info
from basalama.presets import PresetStore
from basalama_worker import make_worker_server


class BasalamaPhase2To4Test(unittest.TestCase):
    def test_preset_store_crud(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = PresetStore(Path(td) / "presets.json")
            self.assertEqual(store.list_presets(), [])
            saved = store.save(
                {
                    "name": "Qwen4 Fast",
                    "model_id": "qwen4_35b_nvfp4",
                    "modules": {"engram-module": "Qwen4-35B-A3B-engram-Q8_0.gguf"},
                    "kv": "fp16",
                    "context": 16384,
                    "spec_mode": "off",
                }
            )
            self.assertEqual(len(store.list_presets()), 1)
            self.assertEqual(store.get(saved["id"])["name"], "Qwen4 Fast")
            self.assertTrue(store.delete(saved["id"]))
            self.assertEqual(store.list_presets(), [])

    def test_tier_telemetry(self) -> None:
        ram = host_ram_info()
        self.assertGreaterEqual(ram["total_gib"], 0.0)
        tel = collect_telemetry(Path(_REPO), Path(_REPO), {"loaded": False})
        self.assertIn("ram", tel)
        self.assertIn("ssd", tel)
        self.assertIn("gpus", tel)

    def test_single_pc_cluster_simulation_and_reconnect_recovery(self) -> None:
        """Single-PC loopback simulation of 2-stage multi-PC execution, KV consistency, and disconnect recovery."""
        with tempfile.TemporaryDirectory() as td:
            coord = ClusterCoordinator(Path(td) / "nodes.json")
            w1 = make_worker_server("sim-front", "127.0.0.1", 0)
            w2 = make_worker_server("sim-back", "127.0.0.1", 0)
            t1 = threading.Thread(target=w1.serve_forever, daemon=True)
            t2 = threading.Thread(target=w2.serve_forever, daemon=True)
            t1.start()
            t2.start()
            try:
                coord.register_node("sim-front", f"http://127.0.0.1:{w1.server_port}", 0, 20)
                coord.register_node("sim-back", f"http://127.0.0.1:{w2.server_port}", 20, 40)

                polled = coord.poll_nodes(timeout=2.0)
                self.assertEqual(len(polled), 2)
                self.assertTrue(all(n["online"] for n in polled))

                plan = coord.validate_stage_plan(40)
                self.assertTrue(plan["valid"])

                # Stage handshake & KV state signature consistency
                res = coord.run_stage_handshake("sess-1", [1, 2, 3, 4], total_layers=40)
                self.assertTrue(res["ok"])
                self.assertEqual(len(res["stages"]), 2)
                self.assertEqual(res["stages"][0]["kv_sig"], res["stages"][1]["kv_sig"])

                # Simulate disconnect of back worker -> handshake fails cleanly
                w2.shutdown()
                w2.server_close()
                with self.assertRaises(RuntimeError):
                    coord.run_stage_handshake("sess-2", [1, 2, 3], total_layers=40, retries=0)

                # Simulate reconnect on new worker instance -> succeeds again
                w2_re = make_worker_server("sim-back-reconnected", "127.0.0.1", 0)
                threading.Thread(target=w2_re.serve_forever, daemon=True).start()
                try:
                    coord.remove_node("sim-back")
                    coord.register_node("sim-back", f"http://127.0.0.1:{w2_re.server_port}", 20, 40)
                    res2 = coord.run_stage_handshake("sess-3", [1, 2, 3], total_layers=40)
                    self.assertTrue(res2["ok"])
                finally:
                    w2_re.shutdown()
                    w2_re.server_close()
            finally:
                w1.shutdown()
                w1.server_close()


if __name__ == "__main__":
    unittest.main()
