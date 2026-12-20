"""DeepSeek telemetry compatibility using measured-format fixtures, no sockets or GPU."""

from email.message import Message
from io import BytesIO
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from basalama.expert_activity import ExpertActivity
from basalama_app import make_unified_handler
from runtime_metrics import generation_metrics, openai_metrics, sanitize_generation_metrics


class ManagerExpertActivityTests(TestCase):
    def setUp(self):
        activity = ExpertActivity()
        # Real DeepSeek width and two adjacent layer ranges. Sparse deltas map to
        # the correct original expert IDs, not display ranks or whole-layer totals.
        width = 384
        homes = "0" * width + "3" * width
        self.assertTrue(activity.feed(f"EXPERT_ACTIVITY {width} {homes} 1:2,385:3"))
        self.assertTrue(activity.feed(f"EXPERT_ACTIVITY {width} {homes} 1:4,767:1"))
        self.snap = {**activity.view(), "model": "DeepSeek 1214"}
        self.session = Mock()
        self.session.expert_activity.return_value = self.snap
        self.session.status.return_value = {}
        self.split = Mock(settings=SimpleNamespace(model="DeepSeek 1214"))
        self.controller = Mock(session=self.session, native_worker=None)
        self.controller.cluster.list_nodes.return_value = []
        self.controller.cluster.node_expert_report.return_value = None
        chat = SimpleNamespace(Handler=object, json_response=self.respond)
        self.handler = make_unified_handler(chat, self.controller, self.split)
        self.token = self.invoke("state", "GET")[0]["native_split"]["token"]

    @staticmethod
    def respond(handler, data, status=200):
        handler.result = data, status

    def invoke(self, route, method="POST", **body):
        raw = json.dumps(body).encode()
        h = self.handler()
        h.path = "/manager/api/" + route
        h.command = method
        h.server = SimpleNamespace(server_port=8100)
        h.client_address = ("127.0.0.1", 18000)
        h.rfile = BytesIO(raw)
        h.headers = Message()
        h.headers["Host"] = "127.0.0.1:8100"
        h.headers["Origin"] = "http://127.0.0.1:8100"
        h.headers["Content-Type"] = "application/json"
        h.headers["Content-Length"] = str(len(raw))
        h.headers["X-Basalama-Native-Token"] = getattr(self, "token", "")
        self.assertTrue(h._handle_manager())
        return h.result

    def test_all_scope_is_local_with_no_remote_samples(self):
        data, status = self.invoke("residency/expert-activity", pc="all")
        self.assertEqual(status, 200)
        self.assertEqual(data["scope"], "local")
        self.assertTrue(data["live"])
        self.assertEqual(data["n_experts"], 384)
        self.assertEqual([sum(r["freq"]) for r in data["layers"]], [6, 4])
        self.assertEqual(data["layers"][1]["freq"][1], 3)
        self.assertNotIn("scope", self.snap)

    def test_remote_and_split_do_not_show_a_solo_snapshot(self):
        peer, _ = self.invoke("residency/expert-activity", pc="peer")
        self.assertEqual((peer["source"], peer["scope"], peer["layers"]), ("remote-unavailable", "none", []))

        def during_generate(*args):
            for pc in ("all", "local", "peer"):
                data, status = self.invoke("residency/expert-activity", pc=pc)
                self.assertEqual(status, 200)
                self.assertEqual(data["source"], "native-split-unavailable")
                self.assertFalse(data["live"])
                self.assertEqual(data["layers"], [])
            return {"executed_layers": True}

        self.split.generate.side_effect = during_generate
        self.assertEqual(self.invoke("native-split/generate", prompt="hello", max_tokens=8)[1], 200)
        self.session.expert_activity.assert_not_called()
        self.assertTrue(self.invoke("residency/expert-activity", pc="local")[0]["live"])

    def test_split_failure_clears_the_unmeasured_state(self):
        self.split.generate.side_effect = RuntimeError("fixture failure")
        self.assertEqual(self.invoke("native-split/generate", prompt="hello", max_tokens=8)[1], 400)
        self.assertEqual(self.invoke("residency/expert-activity", pc="local")[0]["scope"], "local")


class AggregateDraftObservabilityTests(TestCase):
    def test_aggregate_position_rates_require_matching_counts_on_all_routes(self):
        bad = {"draft_metric_scope": "aggregate", "draft_n": 8, "draft_n_accepted": 4,
               "draft_decode_windows": 4, "draft_acc_per_pos": [1.0, 1.0],
               "draft_position_counts": [{"offered": 3, "accepted": 3}, {"offered": 1, "accepted": 0}]}
        for data in (bad, {**bad, "draft_position_counts": None},
                     {**bad, "draft_position_counts": [{"offered": 4, "accepted": 1}, {"offered": 4, "accepted": 3}]}):
            with self.subTest(data=data):
                for view in (sanitize_generation_metrics(data), openai_metrics({"timings": data}),
                             generation_metrics(data)):
                    self.assertEqual(view["draft_n_accepted"], 4)
                    self.assertNotIn("draft_acc_per_pos", view)
                    self.assertNotIn("draft_position_counts", view)
        good = {**bad, "draft_position_counts": [{"offered": 4, "accepted": 3}, {"offered": 4, "accepted": 1}]}
        self.assertEqual(sanitize_generation_metrics(good)["draft_acc_per_pos"], [0.75, 0.25])

    def test_legacy_providers_keep_their_explicit_ratios(self):
        report = sanitize_generation_metrics({"draft_n": 2, "draft_n_accepted": 1, "draft_acc_per_pos": [1.0, 0.0]})
        self.assertEqual(report["draft_acc_per_pos"], [1.0, 0.0])
