#!/usr/bin/env python3
"""Unified basalama application host: illama-compatible Chat GUI + /manager/ + OpenAI loopback API.

Default ports (distinct from illama's 8000 / 19440 / 19443):
- Web GUI & /manager/: http://127.0.0.1:8100/
- OpenAI loopback API: http://127.0.0.1:19543/v1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import urllib.parse
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
APP_CHAT_DIR = REPO_ROOT / "app" / "chat"
APP_MANAGER_DIR = REPO_ROOT / "app" / "manager"

for p in (str(REPO_ROOT), str(APP_CHAT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from basalama.api_server import make_api_server
from basalama.controller import BasalamaController


def make_unified_handler(chat_mod: Any, controller: BasalamaController):
    class BasalamaUnifiedHandler(chat_mod.Handler):
        def _send_manager_json(self, obj: Any, status: int = 200) -> None:
            chat_mod.json_response(self, obj, status=status)

        def _send_manager_file(self, filename: str, content_type: str) -> None:
            fp = APP_MANAGER_DIR / filename
            if not fp.is_file():
                self.send_error(404)
                return
            data = fp.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _read_manager_body(self) -> dict[str, Any]:
            size = int(self.headers.get("Content-Length", "0") or 0)
            if size < 0 or size > 4 * 1024 * 1024:
                raise ValueError("body too large")
            raw = self.rfile.read(size) if size > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def _handle_manager(self) -> bool:
            path = urllib.parse.urlsplit(self.path).path
            if path == "/basalama/health" or path == "/illama/health":
                self._send_manager_json({"service": "basalama-unified", "chat": True, "manager": True, **controller.session.status()})
                return True
            if path == "/manager":
                self.send_response(302)
                self.send_header("Location", "/manager/")
                self.end_headers()
                return True
            if not path.startswith("/manager/"):
                return False

            sub = path[len("/manager") :]
            if self.command == "GET":
                if sub == "/":
                    self._send_manager_file("index.html", "text/html; charset=utf-8")
                    return True
                if sub == "/style.css":
                    self._send_manager_file("style.css", "text/css; charset=utf-8")
                    return True
                if sub == "/app.js":
                    self._send_manager_file("app.js", "application/javascript; charset=utf-8")
                    return True
                if sub == "/api/state":
                    models = list(sorted(controller.catalog.refresh().values(), key=lambda x: x["id"].casefold()))
                    self._send_manager_json(
                        {
                            "paths": controller.paths_info(),
                            "status": controller.session.status(),
                            "telemetry": controller.telemetry(),
                            "presets": controller.presets.list_presets(),
                            "nodes": controller.cluster.poll_nodes(timeout=1.0),
                            "models": models,
                            "warnings": controller.catalog.warnings,
                        }
                    )
                    return True
                if sub == "/api/telemetry":
                    self._send_manager_json(controller.telemetry())
                    return True
                if sub == "/api/presets":
                    self._send_manager_json({"presets": controller.presets.list_presets()})
                    return True
                if sub == "/api/nodes":
                    self._send_manager_json({"nodes": controller.cluster.poll_nodes(timeout=1.5)})
                    return True
                self._send_manager_json({"error": f"Unknown manager GET route: {sub}"}, 404)
                return True

            if self.command == "POST":
                try:
                    body = self._read_manager_body()
                    if sub == "/api/paths":
                        info = controller.reload_paths(
                            models_dir=body.get("models_dir"),
                            modules_dir=body.get("modules_dir"),
                            reset_models_dir=bool(body.get("reset_models_dir")),
                            reset_modules_dir=bool(body.get("reset_modules_dir")),
                        )
                        self._send_manager_json({"ok": True, "paths": info})
                        return True
                    if sub == "/api/model":
                        self._send_manager_json(controller.local_model_view(str(body.get("model") or "")))
                        return True
                    if sub == "/api/model-settings":
                        self._send_manager_json(controller.application_model_settings(body))
                        return True
                    if sub == "/api/load":
                        st = controller.session.load(
                            str(body.get("model") or ""),
                            engram=body.get("engram"),
                            mmproj=body.get("mmproj"),
                            mtp=body.get("mtp"),
                            rank=body.get("rank"),
                            spec_mode=str(body.get("spec_mode") or "off"),
                            context=int(body.get("context") or 16384),
                            kv=str(body.get("kv") or "fp16"),
                        )
                        self._send_manager_json(st)
                        return True
                    if sub == "/api/unload":
                        self._send_manager_json(controller.session.unload())
                        return True
                    if sub == "/api/cancel":
                        controller.session.cancel_active()
                        self._send_manager_json({"ok": True})
                        return True
                    if sub == "/api/pause":
                        self._send_manager_json(controller.session.set_paused(bool(body.get("paused", True))))
                        return True
                    if sub == "/api/tps":
                        self._send_manager_json(controller.session.set_tps_limit(body.get("tps_limit")))
                        return True
                    if sub == "/api/presets/save":
                        rec = controller.presets.save(body)
                        self._send_manager_json({"ok": True, "preset": rec})
                        return True
                    if sub == "/api/presets/delete":
                        ok = controller.presets.delete(str(body.get("id") or ""))
                        self._send_manager_json({"ok": ok})
                        return True
                    if sub == "/api/presets/apply":
                        preset = controller.presets.get(str(body.get("id") or ""))
                        if not preset:
                            raise ValueError("프리셋을 찾을 수 없습니다.")
                        mods = preset.get("modules") or {}
                        st = controller.session.load(
                            preset["model_id"],
                            engram=mods.get("engram-module"),
                            mmproj=mods.get("mmproj-module"),
                            mtp=mods.get("mtp-module"),
                            rank=mods.get("rank-module"),
                            spec_mode=preset.get("spec_mode", "off"),
                            context=int(preset.get("context") or 16384),
                            kv=str(preset.get("kv") or "fp16"),
                        )
                        if preset.get("tps_limit") is not None:
                            controller.session.set_tps_limit(preset.get("tps_limit"))
                        self._send_manager_json({"ok": True, "preset": preset, "status": st})
                        return True
                    if sub == "/api/nodes/add":
                        row = controller.cluster.register_node(
                            str(body.get("name") or ""),
                            str(body.get("url") or ""),
                            int(body.get("stage_lo") or 0),
                            int(body.get("stage_hi") or 0),
                        )
                        self._send_manager_json({"ok": True, "node": row})
                        return True
                    if sub == "/api/nodes/remove":
                        ok = controller.cluster.remove_node(str(body.get("id") or ""))
                        self._send_manager_json({"ok": ok})
                        return True
                    self._send_manager_json({"error": f"Unknown manager POST route: {sub}"}, 404)
                    return True
                except Exception as exc:
                    self._send_manager_json({"error": str(exc)}, 400)
                    return True
            return False

        def do_GET(self) -> None:
            if not self._handle_manager():
                super().do_GET()

        def do_POST(self) -> None:
            if not self._handle_manager():
                super().do_POST()

    return BasalamaUnifiedHandler


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="basalama unified GUI + OpenAI API server")
    p.add_argument("--host", default="127.0.0.1", help="Web GUI bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8100, help="Web GUI port (default: 8100)")
    p.add_argument("--api-port", type=int, default=19543, help="Loopback OpenAI API port (default: 19543)")
    p.add_argument("--models-dir", default=None, help="Override models directory")
    p.add_argument("--modules-dir", "--attachments-dir", dest="modules_dir", default=None, help="Override modules directory")
    p.add_argument("--engine", default=None, help="Override basalt.exe path")
    p.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = p.parse_args(argv)

    if args.port == args.api_port:
        raise ValueError("--port and --api-port must be distinct")

    os.environ.setdefault("BASALAMA_CHAT_DATA", str(REPO_ROOT / ".local" / "chat_data"))
    import illama_chat as chat  # type: ignore

    controller = BasalamaController(args.models_dir, args.modules_dir, args.engine)
    chat.UNIFIED_CONTROLLER = controller

    api_server = make_api_server(controller.session, "127.0.0.1", args.api_port)
    chat.LOCAL_API_BASE = f"http://127.0.0.1:{api_server.server_port}"
    chat.ensure_store()

    gui_server = ThreadingHTTPServer((args.host, args.port), make_unified_handler(chat, controller))
    gui_server.daemon_threads = True

    threads = [
        threading.Thread(target=api_server.serve_forever, daemon=True),
        threading.Thread(target=gui_server.serve_forever, daemon=True),
    ]
    for t in threads:
        t.start()

    gui_url = f"http://127.0.0.1:{gui_server.server_port}/"
    api_url = f"http://127.0.0.1:{api_server.server_port}/v1"
    print(f"basalama GUI:     {gui_url}", flush=True)
    print(f"basalama Manager: {gui_url}manager/", flush=True)
    print(f"basalama API:     {api_url}", flush=True)
    print(f"Models dir:       {controller.config.models_dir}", flush=True)
    print(f"Modules dir:      {controller.config.modules_dir}", flush=True)

    if not args.no_browser:
        webbrowser.open(gui_url)

    try:
        while all(t.is_alive() for t in threads):
            threading.Event().wait(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        controller.close()
        for srv in (gui_server, api_server):
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
