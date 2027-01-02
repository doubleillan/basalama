"""Exercise the native authenticated server with a small catalog and no model loads."""
import contextlib
import http.client
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from basalama import api_access as access
from basalama.api_server import make_api_server

NAME = "basalama"


def factory(host, port, key):
    model = {"id": "example", "arch": "demo", "layers": 1, "expert_count": 0, "context_length": 2048}
    session = SimpleNamespace(_gen_lock=threading.Lock(), status=lambda: {}, state=None,
                              catalog=SimpleNamespace(refresh=lambda: {"test": model}))
    return make_api_server(session, host, port, client_key_file=key)


def settings_factory(path, view, apply):
    model = {"id": "example", "arch": "demo", "layers": 1, "expert_count": 0, "context_length": 2048}
    session = SimpleNamespace(_gen_lock=threading.Lock(), status=lambda: {}, state=None,
                              catalog=SimpleNamespace(refresh=lambda: {"example": model}))
    controller = SimpleNamespace(presets=SimpleNamespace(list_presets=lambda: []), local_model_view=view,
                                 application_model_settings=apply)
    return make_api_server(session, "127.0.0.1", 0, controller=controller, client_key_file=path)


class ApiAccessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder / (NAME + ".key")

    def test_console_and_key_lifetime(self):
        path, servers = access.open_listeners(NAME, 0, "local", factory, directory=self.folder)
        server, = servers
        self.addCleanup(server.server_close)
        key = path.read_text().strip()
        self.assertTrue(access.KEY.fullmatch(key))
        access.ensure_key(path)
        self.assertTrue(path.read_text().strip() == key)
        console, logfile = io.StringIO(), io.StringIO()
        console.isatty = lambda: True
        with contextlib.redirect_stdout(logfile):
            access.show_access(NAME, path, servers)
            self.assertFalse(key in logfile.getvalue())
            logfile.console = console
            access.show_access(NAME, path, servers)
        self.assertTrue(key in console.getvalue())
        self.assertFalse(key in logfile.getvalue())
        self.assertIn(f"127.0.0.1:{server.server_port}/v1", logfile.getvalue())
        access.ensure_key(path, rotate=True)
        self.assertFalse(key == path.read_text().strip())

    def test_network_scope(self):
        ips = ["100.75.1.2", "192.168.0.2", "8.8.8.8", "0.0.0.0", "127.0.0.1"]
        rows = [(None, None, None, None, (ip, 0)) for ip in ips]
        with patch.object(access.socket, "getaddrinfo", return_value=rows):
            self.assertEqual(list(access.addresses("local")), [ips[4]])
            self.assertEqual(set(access.addresses("private")), {ips[4], ips[1], ips[0]})
            self.assertEqual(set(access.addresses("tailscale")), {ips[4], ips[0]})
            self.assertEqual(set(access.addresses("lan")), {ips[4], ips[1]})

    def test_http_and_rotation(self):
        access.ensure_key(self.path)
        server = factory("127.0.0.1", 0, self.path)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        key = self.path.read_text().strip()

        def call(token, path="/v1/models", extra=None, method="GET"):
            c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                headers = {"Authorization": "Bearer " + token} if token else {}
                c.request(method, path, headers={**headers, **(extra or {})})
                r = c.getresponse()
                data = r.read()
                self.assertIsNone(r.getheader("Access-Control-Allow-Origin"))
                if r.status == 200:
                    row = json.loads(data)["data"][0]
                    self.assertEqual(row["id"], "example")
                    self.assertEqual(row["max_context_length"], 2048)
                    self.assertIsNone(row["loaded_context_length"])
                return r.status
            finally:
                c.close()

        self.assertEqual(call(""), 401)
        self.assertEqual(call("wrong"), 401)
        self.assertEqual(call(key), 200)
        self.assertEqual(call(key, extra={"Origin": "https://example.invalid"}), 403)
        self.assertEqual(call(key, extra={"Host": "example.invalid"}), 403)
        self.assertEqual(call(key, "/v1/illama/load", method="POST"), 404)
        self.assertEqual(call("", "/v1/chat/completions", method="POST"), 401)
        access.ensure_key(self.path, rotate=True)
        self.assertEqual(call(key), 401)
        self.assertEqual(call(self.path.read_text().strip()), 200)

    def test_loaded_context_is_separate_from_model_capacity(self):
        access.ensure_key(self.path)
        key = self.path.read_text().strip()
        model = {"id": "example", "arch": "demo", "layers": 1, "context_length": 32768}
        session = SimpleNamespace(_gen_lock=threading.Lock(), state=None,
                                  catalog=SimpleNamespace(refresh=lambda: {"example": model}),
                                  status=lambda: {"loaded": True, "model": "example", "context": 8192})
        server = make_api_server(session, "127.0.0.1", 0, client_key_file=self.path)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        self.addCleanup(conn.close)
        conn.request("GET", "/v1/models", headers={"Authorization": "Bearer " + key})
        res = conn.getresponse()
        self.assertEqual(res.status, 200)
        row = json.loads(res.read())["data"][0]
        self.assertEqual(row["status"]["value"], "loaded")
        self.assertEqual(row["max_context_length"], 32768)
        self.assertEqual(row["loaded_context_length"], 8192)

    def test_api_listener_matches_the_client_network(self):
        from http.client import HTTPMessage
        for host, allowed, wrong in (("192.168.1.2", "192.168.1.5", "100.75.1.3"),
                                     ("100.75.1.2", "100.75.1.3", "192.168.1.5")):
            headers = HTTPMessage()
            headers["Host"] = host + ":9000"
            req = SimpleNamespace(server=SimpleNamespace(server_port=9000), headers=headers,
                                  client_address=(allowed, 50000))
            self.assertTrue(access.client_allowed(req, host))
            req.client_address = (wrong, 50000)
            self.assertFalse(access.client_allowed(req, host))
            req.client_address = ("8.8.8.8", 50000)
            self.assertFalse(access.client_allowed(req, host))

    def test_model_settings_api(self):
        access.ensure_key(self.path)
        key = self.path.read_text().strip()
        saved = {"batch": 64, "private-extension": "keep", "prefill-async": True}
        writes = []
        def view(model):
            if model != "example":
                raise ValueError("secret directory")
            return {"model": model, "saved": dict(saved), "settings": dict(saved), "draft": True,
                    "mtp": True, "draft_max": 8, "kv_types": ["fp16", "int8"], "kv_v": True,
                    "info": {"path": "private-directory"}, "controls": {"ubatch": NAME == "illama"},
                    "modules": {"mtp": [{"id": "private-directory/test.gguf", "label": "private-directory/test.gguf",
                                         "compatibility": "compatible"}]}}
        def apply(body):
            if "settings" not in body:
                return view(body["model"])
            values = body["settings"]
            writes.append(values)
            if NAME == "illama":
                saved.clear()
            saved.update(values)
            return dict(view(body["model"]), reload_pending=True)
        server = settings_factory(self.path, view, apply)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)

        def request(body=None, auth=True, headers=None):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                h = {"Content-Type": "application/json"}
                if auth:
                    h["Authorization"] = "Bearer " + key
                h.update(headers or {})
                if body is None:
                    conn.request("GET", "/v1/models", headers=h)
                else:
                    conn.request("POST", "/v1/model-settings", json.dumps(body), h)
                res = conn.getresponse()
                raw = res.read()
                self.assertNotIn(b"private-directory", raw)
                self.assertNotIn(b"private-extension", raw)
                self.assertNotIn(key.encode(), raw)
                return res.status, json.loads(raw)
            finally:
                conn.close()

        self.assertEqual(request()[1]["data"][0]["x_model_settings"], 1)
        read = {"model": "example"}
        self.assertEqual(request(read, False)[0], 401)
        self.assertEqual(request(read, headers={"Origin": "https://example.invalid"})[0], 403)
        self.assertEqual(request(read, headers={"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(request({"model": "unknown"})[0], 404)
        self.assertEqual(request({"model": "x" * 33000})[0], 413)
        code, obj = request(read)
        self.assertEqual(code, 200)
        self.assertEqual(obj["engine"], NAME)
        fields = {f["key"]: f for f in obj["fields"]}
        self.assertEqual("ubatch" in fields, NAME == "illama")
        self.assertEqual(fields["batch"]["value"], 64)
        self.assertEqual(fields["mtp-module"]["options"][-1]["label"], "test.gguf")
        rev = obj["revision"]
        for change in ({"batch": True}, {"batch": 0}, {"batch": 2.1}, {"threads": 10000},
                       {"kv-cache": "bad"}, {"draft-max": 9}, {"draft": 1}, {"pc-settings": {}},
                       {"mtp-module": "../foo"}, {"baseUrl": "http://example.invalid"}, {}):
            self.assertEqual(request(dict(read, changes=change, revision=rev))[0], 400)
        self.assertFalse(writes)
        selected = fields["mtp-module"]["options"][-1]["value"]
        change = {"kv-cache": "int8", "batch": 256, "draft": True, "draft-max": 4, "mtp-module": selected}
        code, result = request(dict(read, revision=rev, changes=change))
        self.assertEqual(code, 200)
        self.assertTrue(result["reload_pending"])
        self.assertEqual(saved["private-extension"], "keep")
        self.assertEqual(saved["mtp-module"], "private-directory/test.gguf")
        self.assertEqual(saved["batch"], 256)
        self.assertNotEqual(rev, result["revision"])
        self.assertEqual(request(dict(read, revision=rev, changes=change))[0], 409)
        self.assertEqual(len(writes), 1)
        self.assertEqual(request(dict(read, revision=result["revision"], changes={"batch": None}))[0], 200)
        self.assertIsNone(saved.get("batch"))
        self.assertEqual(saved["kv-cache"], "int8")

        saved["mtp-module"] = "private-directory/removed.gguf"
        code, stale = request(read)
        self.assertEqual(code, 200)
        field = next(f for f in stale["fields"] if f["key"] == "mtp-module")
        self.assertTrue(field["unavailable"])
        self.assertEqual(request(dict(read, revision=stale["revision"],
                                      changes={"mtp-module": field["value"]}))[0], 400)
        self.assertEqual(request(dict(read, revision=stale["revision"], changes={"mtp-module": "none"}))[0], 200)
        self.assertEqual(saved["mtp-module"], "none")


if __name__ == "__main__":
    unittest.main()
