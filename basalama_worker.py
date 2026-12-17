#!/usr/bin/env python3
"""Transport fixture: never runs model layers or owns a live KV cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from basalama.monitor import gpu_vram_info, host_ram_info


def make_worker_server(name: str, host: str = "127.0.0.1", port: int = 19542) -> ThreadingHTTPServer:
    kv_sessions: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()

    class WorkerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/worker/health":
                with lock:
                    n_sess = len(kv_sessions)
                self._send_json(
                    {
                        "service": "basalama-worker",
                        "stage_backend": "simulation",
                        "executes_layers": False,
                        "name": name,
                        "online": True,
                        "sessions": n_sess,
                        "ram": host_ram_info(),
                        "gpus": gpu_vram_info(),
                    }
                )
                return
            self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            path = urlsplit(self.path).path.rstrip("/") or "/"
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if path == "/worker/stage":
                sid = str(body.get("session_id") or "")
                lo = int(body.get("stage_lo", 0))
                hi = int(body.get("stage_hi", 0))
                kv_sig = str(body.get("kv_sig") or "")
                in_state = str(body.get("in_state") or "")
                out_state = hashlib.sha256(f"{in_state}:{lo}-{hi}:{kv_sig}".encode("ascii")).hexdigest()[:16]
                with lock:
                    kv_sessions[sid] = {"range": [lo, hi], "kv_sig": kv_sig, "out_state": out_state}
                self._send_json({"ok": True, "simulation": True, "executes_layers": False,
                                 "name": name, "kv_sig": kv_sig, "out_state": out_state})
                return
            if path == "/worker/reset":
                sid = str(body.get("session_id") or "")
                with lock:
                    if sid:
                        kv_sessions.pop(sid, None)
                    else:
                        kv_sessions.clear()
                self._send_json({"ok": True})
                return
            self._send_json({"error": "not found"}, 404)

    srv = ThreadingHTTPServer((host, port), WorkerHandler)
    srv.daemon_threads = True
    return srv


def main() -> int:
    p = argparse.ArgumentParser(description="basalama peer worker node")
    p.add_argument("--name", default="worker-1")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=19542)
    args = p.parse_args()
    srv = make_worker_server(args.name, args.host, args.port)
    print(f"basalama-worker '{args.name}' listening on http://{args.host}:{srv.server_port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
