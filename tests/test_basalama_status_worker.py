from __future__ import annotations

from contextlib import contextmanager
import http.client
import os
import secrets
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
import urllib.error
import urllib.request
from pathlib import Path

from basalama import status_worker as worker
from basalama.cluster import ClusterCoordinator


@contextmanager
def _listener(server):
    with server:
        thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join(timeout=2)


class StatusWorkerTests(unittest.TestCase):
    def setUp(self):
        self.key = secrets.token_bytes(32)
        self.telemetry = Mock(return_value=({"total_gib": 64.0}, [{"name": "GPU"}]))
        self.provider = Mock(return_value=[
            {"id": "m1", "name": "M1", "arch": "qwen35", "layers": 48, "size": "40 GiB",
             "file_layers": [20, 48], "embedding_length": 5120, "structure": "moe", "expert_count": 16,
             "path": r"C:\Users\private", "files": [{"path": "private"}]},
            {"id": r"C:\private", "name": "excluded"},
        ])

    def _server(self, allowed="127.0.0.1", provider=True):
        return worker._make_server("127.0.0.1", 0, allowed, self.key, "rear",
                                   self.telemetry, self.provider if provider else None)

    def _request(self, url, path, *, key=None, nonce=None, stamp=None, method="GET"):
        key = self.key if key is None else key
        nonce = secrets.token_hex(32) if nonce is None else nonce
        stamp = str(int(time.time())) if stamp is None else stamp
        headers = {worker.NONCE_HEADER: nonce, worker.TIME_HEADER: stamp,
                   worker.MAC_HEADER: worker._mac(key, path, nonce, stamp)}
        return urllib.request.Request(url + path, headers=headers, method=method)

    def _response_code(self, request):
        try:
            with worker._OPENER.open(request, timeout=2) as resp:
                return resp.status
        except urllib.error.HTTPError as exc:
            exc.close()
            return exc.code

    def test_worker_requires_a_fresh_signed_request_and_accepts_one_source(self):
        with _listener(self._server("127.0.0.2")) as url:
            with self.assertRaises((http.client.RemoteDisconnected, OSError, urllib.error.URLError)):
                worker._read_response(url, worker.STATUS_PATH, self.key, 2)
        with _listener(self._server()) as url:
            self.assertEqual(self._response_code(url + worker.STATUS_PATH), 401)
            self.assertEqual(self._response_code(self._request(
                url, worker.STATUS_PATH, key=secrets.token_bytes(32))), 401)
            self.assertEqual(self._response_code(self._request(
                url, worker.STATUS_PATH, stamp=str(int(time.time()) - worker.MAX_SKEW - 1))), 401)
            self.telemetry.assert_not_called()
            req = self._request(url, worker.STATUS_PATH)
            self.assertEqual(self._response_code(req), 200)
            self.assertEqual(self._response_code(req), 401)
            self.assertEqual(self.telemetry.call_count, 1)

    def test_stage_bounds_reach_the_signed_catalog_without_paths(self):
        from basalama_app import _status_catalog
        ctl = Mock()
        base = dict(arch="deepseek41", layers=40, path="private-location")
        ctl.catalog.refresh.return_value = {
            "front": dict(base, id="front", stage=[0, 31]),
            "rear": dict(base, id="rear", stage=[20, 40]),
            "overlap": dict(base, id="overlap", stage=[0, 31], stage_members=[
                {"stage": [20, 40], "path": "private-location"},
                {"stage": [0, 31]}, {"stage": [0, 31]}]),
            "unknown": dict(base, id="unknown", stage=None),
            "invalid": dict(base, id="invalid", stage=[False, 40]),
        }
        self.provider.side_effect = lambda: _status_catalog(ctl)
        with _listener(self._server()) as url:
            wire = worker._read_response(url, worker.CATALOG_PATH, self.key, 3)
            rows = {r["id"]: r for r in worker._public_models(wire["models"])}
        self.assertNotIn("private-location", str(wire))
        self.assertNotIn("stage_members", str(wire))
        self.assertEqual(rows["front"]["file_layers"], [0, 31])
        self.assertEqual(rows["rear"]["file_layers"], [20, 40])
        self.assertEqual(rows["rear"]["layers"], 40)
        self.assertEqual(rows["overlap"]["file_layer_ranges"], [[0, 31], [20, 40]])
        for mid in ("unknown", "invalid", "overlap"):
            self.assertNotIn("file_layers", rows[mid])
        for span in ([0, 41], [22, 22], [-1, 31], [0, "31"]):
            self.assertEqual(worker.file_layer_fields(dict(base, stage=span)), {})

    def test_only_read_status_and_catalog_are_exposed(self):
        with _listener(self._server()) as url:
            for path in ("/worker/reset", "/worker/stage", "/"):
                self.assertEqual(self._response_code(self._request(url, path)), 404)
                self.assertEqual(self._response_code(self._request(url, path, method="POST")), 405)
            self.assertEqual(self._response_code(self._request(url, worker.STATUS_PATH, method="POST")), 405)
            status = worker._read_response(url, worker.STATUS_PATH, self.key, 2)
            self.assertEqual(status["stage_backend"], "monitor")
            self.assertFalse(status["executes_layers"])
            self.assertEqual(status["ram"]["total_gib"], 64)
            self.provider.assert_not_called()
            cat = worker._read_response(url, worker.CATALOG_PATH, self.key, 2)["models"]
            self.assertEqual(cat, [
                {"id": "m1", "name": "M1", "arch": "qwen35", "layers": 48, "size": "40 GiB",
                 "file_layers": [20, 48], "embedding_length": 5120, "structure": "moe", "expert_count": 16}
            ])

    def test_expert_report_requires_authentication_and_does_not_change_worker(self):
        report = Mock(return_value={"supported": True, "layers": [{"layer": 31, "tier": [0], "freq": [7]}]})
        path = worker.EXPERT_ACTIVITY_PATH
        server = worker._make_server("127.0.0.1", 0, "127.0.0.1", self.key, "rear",
                                     self.telemetry, report_providers={path: report})
        with _listener(server) as url:
            self.assertEqual(self._response_code(url + path), 401)
            self.assertEqual(self._response_code(self._request(url, path, method="POST")), 405)
            report.assert_not_called()
            result = worker._read_response(url, path, self.key, 2)
            self.assertEqual(result["report"]["layers"][0]["layer"], 31)
            report.assert_called_once_with()
            self.telemetry.assert_not_called()

    def test_signature_is_scoped_to_route_and_payload(self):
        with _listener(self._server()) as url:
            nonce, stamp = secrets.token_hex(32), str(int(time.time()))
            request = urllib.request.Request(url + worker.CATALOG_PATH, headers={
                worker.NONCE_HEADER: nonce, worker.TIME_HEADER: stamp,
                worker.MAC_HEADER: worker._mac(self.key, worker.STATUS_PATH, nonce, stamp),
            })
            self.assertEqual(self._response_code(request), 401)
            self.provider.assert_not_called()
            with patch.object(worker, "_mac", wraps=worker._mac) as calc:
                self.assertIn("models", worker._read_response(url, worker.CATALOG_PATH, self.key, 2))
                success_calls = [args for args, kwargs in calc.call_args_list if "body" in kwargs]
                self.assertEqual(len(success_calls), 2)
                self.assertEqual({args[1] for args in success_calls}, {worker.CATALOG_PATH})

    def test_catalog_not_available_without_provider_and_production_cannot_bind_loopback(self):
        with _listener(self._server(provider=False)) as url:
            self.assertEqual(self._response_code(self._request(url, worker.CATALOG_PATH)), 404)
        for host in ("127.0.0.1", "0.0.0.0", "8.8.8.8", "localhost"):
            with self.assertRaises(ValueError):
                worker.make_status_server(None, host, 19542, "192.168.0.1", self.key)

    def test_no_unsigned_private_response_or_redirect(self):
        with _listener(self._server()) as url:
            with patch.object(worker, "_mac", side_effect=[
                "0" * 64,
                "0" * 64,
                "1" * 64,
                "2" * 64,
            ]):
                with self.assertRaisesRegex(ValueError, "서명 불일치"):
                    worker._read_response(url, worker.STATUS_PATH, self.key, 2)
        self.assertIsNone(worker.NoRedirect().redirect_request(None, None, 302, "", {}, "http://192.168.1.1:1"))


class ClusterRegistryTests(unittest.TestCase):
    def test_upsert_by_id_and_id_stable_on_same_url(self):
        with tempfile.TemporaryDirectory() as home:
            coord = ClusterCoordinator(Path(home) / "nodes.json")
            row = coord.register_node("rear", "http://127.0.0.1:19542", 10, 20)
            moved = coord.register_node("rear", "http://192.168.137.177:19542", 10, 20, row["id"])
            again = coord.register_node("Rear lab", moved["url"], 10, 20)
            self.assertEqual(again["id"], row["id"])
            self.assertEqual(coord.list_nodes(), [again])

    def test_private_status_never_falls_back_to_unsigned_or_runs_simulation(self):
        with tempfile.TemporaryDirectory() as home:
            coord = ClusterCoordinator(Path(home) / "nodes.json")
            row = coord.register_node("rear", "http://192.168.137.177:19542", 0, 20)
            with patch.dict(os.environ, {worker.STATUS_KEY: "bad"}), patch("basalama.cluster._OPENER.open") as legacy:
                self.assertFalse(coord.poll_nodes()[0]["online"])
                self.assertIn(worker.STATUS_KEY, coord.poll_nodes()[0]["error"])
                with self.assertRaisesRegex(ValueError, "루프백"):
                    coord.run_stage_handshake("m", [1, 2], 20)
                legacy.assert_not_called()
            key = secrets.token_hex(32)
            with patch.dict(os.environ, {worker.STATUS_KEY: key}), \
                    patch("basalama.cluster.read_catalog", return_value=[]) as read_catalog:
                self.assertEqual(coord.node_catalog(row["id"]), [])
                read_catalog.assert_called_once_with(row["url"], bytes.fromhex(key), 2.0)

    def test_registration_cannot_be_an_arbitrary_http_target(self):
        for url in ("http://8.8.8.8:80", "http://localhost:80", "http://0.0.0.0:80",
                    "http://user@192.168.1.2:80", "http://192.168.1.2:80/a",
                    "http://192.168.1.2:80?x", "https://192.168.1.2:80",
                    "http://192.168.1.2:80#"):
            with self.assertRaises(ValueError):
                worker.registration_host(url)


if __name__ == "__main__":
    unittest.main()
