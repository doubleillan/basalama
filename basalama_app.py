#!/usr/bin/env python3
"""Unified basalama application host: illama-identical Chat GUI + /manager/ (pc_web) + OpenAI loopback API.

Default ports (distinct from illama's 8000 / 19440 / 19443):
- Web GUI & /manager/: http://127.0.0.1:8100/
- OpenAI loopback API: http://127.0.0.1:19543/v1
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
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
from basalama.modules import library as module_library


def _pc_web_memory(controller: BasalamaController) -> dict[str, Any]:
    tel = controller.telemetry()
    ram = tel.get("ram") or {}
    gpus = []
    for g in tel.get("gpus") or []:
        gpus.append(
            {
                "index": g["index"],
                "name": g["name"],
                "used": int(g["used_mib"]) * (1024**2),
                "total": int(g["total_mib"]) * (1024**2),
                "free": int(g["free_mib"]) * (1024**2),
                "vram_used": round(g["used_mib"] / 1024.0, 2),
                "vram_total": round(g["total_mib"] / 1024.0, 2),
                "vram_free": round(g["free_mib"] / 1024.0, 2),
                "util": g["util_pct"],
                "temp": g["temp_c"],
            }
        )
    return {
        "ram": {
            "total": int(ram.get("total_gib", 0) * (1024**3)),
            "used": int(ram.get("used_gib", 0) * (1024**3)),
            "free": int(ram.get("free_gib", 0) * (1024**3)),
            "total_gib": ram.get("total_gib", 0),
            "used_gib": ram.get("used_gib", 0),
            "free_gib": ram.get("free_gib", 0),
            "percent": ram.get("load_pct", 0),
        },
        "gpus": gpus,
    }


def _pc_web_profile(controller: BasalamaController) -> dict[str, Any]:
    models_dict = controller.catalog.refresh()
    lib = module_library(controller.catalog)
    st = controller.session.status()
    models = []
    for m in sorted(models_dict.values(), key=lambda x: x["id"].casefold()):
        saved = controller.get_saved_model_settings(m["id"])
        models.append(
            {
                "id": m["id"],
                "arch": m["arch"],
                "name": m["id"],
                "size": m.get("size_label") or "",
                "context_length": m.get("context_length") or 16384,
                "placement": "solo",
                "source": "file",
                "path": m["path"],
                "engine": "llama",
                "layers": m.get("layers"),
                "mtp_layers": 0,
                "embedding_length": m.get("embedding_length"),
                "structure": m.get("structure", "unknown"),
                "expert_count": m.get("expert_count"),
                "engram_embedded": bool(m.get("engram_embedded")),
                "vision": False,
                "draft": bool(m.get("mtp")),
                "native": False,
                "settings": {"kv-cache": saved.get("kv-cache", "fp16"), **saved},
            }
        )
    return {
        "service": "basalama-worker",
        "protocol": 1,
        "name": socket.gethostname(),
        "models": models,
        "rank_root": str(controller.config.modules_dir / "rank"),
        "rank_modules": lib.get("rank", []),
        "mtp_modules": lib.get("mtp", []),
        "mmproj_modules": lib.get("mmproj", []),
        "presets": controller.presets.list_presets(),
        "active": bool(st.get("loaded")),
        "loaded_model": st.get("model") or "",
        "memory": _pc_web_memory(controller),
        "capabilities": {
            "attachment_direct_load": 1,
            "expert_rank_modules": 1,
            "preset_row_modules": 1,
            "local_execution_loop": 1,
            "preset_resources": 1,
            "profile_layout_transaction": True,
            "target_layout": True,
            "free_layer_order": True,
            "chimera_presets": True,
            "stage_transport_version": 2,
            "model_references": 1,
            "preset_settings": 1,
            "vision_embeddings": 1,
            "runtime_residency": 1,
        },
    }


def make_unified_handler(chat_mod: Any, controller: BasalamaController):
    csrf_token = "basalama-local-csrf"
    lru_policy = {"win": 4, "min_miss": 2, "cpu_first": True}
    pc_exec_saved: dict[str, dict[str, Any]] = {}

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
            if size < 0 or size > 16 * 1024 * 1024:
                raise ValueError("body too large")
            raw = self.rfile.read(size) if size > 0 else b"{}"
            if not raw.strip():
                return {}
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def _handle_manager(self) -> bool:
            path = urllib.parse.urlsplit(self.path).path
            if path in ("/basalama/health", "/illama/health"):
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
                if sub == "/api/paths":
                    self._send_manager_json(controller.paths_info())
                    return True
                if sub == "/api/state":
                    st = controller.session.status()
                    phase = "busy" if st.get("phase") == "generating" else (st.get("phase") or "idle")
                    self._send_manager_json(
                        {
                            "csrf": csrf_token,
                            "name": socket.gethostname(),
                            "nodes": controller.cluster.list_nodes(),
                            "front": {"phase": phase, "model": st.get("model") or ""},
                            "back": {"phase": "idle", "model": ""},
                            "session": {"active": bool(st.get("loaded")), "model": st.get("model") or "", "phase": phase},
                            "paths": controller.paths_info(),
                            "status": st,
                        }
                    )
                    return True
                if sub == "/api/telemetry":
                    self._send_manager_json(controller.telemetry())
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
                    if sub == "/api/monitor":
                        st = controller.session.status()
                        local_pc = {
                            "id": "",
                            "name": socket.gethostname(),
                            "online": True,
                            "memory": _pc_web_memory(controller),
                            "residency": {
                                "active": bool(st.get("loaded")),
                                "model": st.get("model") or "",
                                "engram": st.get("engram") or "",
                                "kv": st.get("kv") or "",
                                "context": st.get("context") or 0,
                                "layers": [],
                            },
                        }
                        remote_pcs = []
                        for n in controller.cluster.poll_nodes(timeout=1.5):
                            w = n.get("worker") or {}
                            remote_pcs.append(
                                {
                                    "id": n["id"],
                                    "name": n["name"],
                                    "online": bool(n.get("online")),
                                    "error": n.get("error") or "",
                                    "memory": {"ram": w.get("ram", {}), "gpus": w.get("gpus", [])} if n.get("online") else None,
                                    "residency": None,
                                }
                            )
                        self._send_manager_json({"pcs": [local_pc] + remote_pcs, "pc_exec": pc_exec_saved})
                        return True
                    if sub == "/api/profile/info":
                        self._send_manager_json(_pc_web_profile(controller))
                        return True
                    if sub == "/api/layout/models":
                        self._send_manager_json(_pc_web_profile(controller))
                        return True
                    if sub == "/api/layout/info":
                        mid = str(body.get("model") or "")
                        m = controller.catalog.get(mid)
                        layers = int(m.get("layers") or 0) if m else 0
                        preset = controller.presets.get(mid)
                        rows = preset.get("rows") if preset and preset.get("rows") else ([{"pc": "local", "model": mid, "start": 0, "end": layers}] if m else [])
                        self._send_manager_json({"model": mid, "layers": layers, "rows": rows, "profile": _pc_web_profile(controller)})
                        return True
                    if sub == "/api/engram/list":
                        lib = module_library(controller.catalog)
                        self._send_manager_json({"assets": lib.get("engram", [])})
                        return True
                    if sub == "/api/presets/save":
                        rec = controller.presets.save(
                            {
                                "id": body.get("preset_id") or body.get("id"),
                                "name": body.get("name"),
                                "model_id": body.get("model") or body.get("model_id"),
                                "modules": body.get("modules") or {},
                                "kv": body.get("kv") or "fp16",
                                "context": body.get("context") or 16384,
                                "spec_mode": body.get("spec_mode") or "off",
                            }
                        )
                        rec["base_model"] = rec["model_id"]
                        rec["rows"] = body.get("rows") or []
                        self._send_manager_json({"ok": True, "preset": rec, "profile": _pc_web_profile(controller)})
                        return True
                    if sub == "/api/presets/delete":
                        pid = str(body.get("preset_id") or body.get("id") or "")
                        controller.presets.delete(pid)
                        self._send_manager_json({"ok": True, "profile": _pc_web_profile(controller)})
                        return True
                    if sub == "/api/presets/apply":
                        pid = str(body.get("preset_id") or body.get("id") or "")
                        preset = controller.presets.get(pid)
                        if not preset:
                            raise ValueError("프리셋을 찾을 수 없습니다.")
                        t0 = time.monotonic()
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
                        self._send_manager_json({"ok": True, "load_s": time.monotonic() - t0, "status": st, "profile": _pc_web_profile(controller)})
                        return True
                    if sub == "/api/nodes/save":
                        row = controller.cluster.register_node(
                            str(body.get("name") or ""),
                            str(body.get("url") or ""),
                            int(body.get("stage_lo") or 0),
                            int(body.get("stage_hi") or 0),
                        )
                        self._send_manager_json({"ok": True, "node": row})
                        return True
                    if sub == "/api/nodes/check":
                        nid = str(body.get("id") or "")
                        found = next((n for n in controller.cluster.poll_nodes(timeout=2.0) if n["id"] == nid), None)
                        self._send_manager_json(found or {"online": False, "error": "노드를 찾을 수 없습니다."})
                        return True
                    if sub == "/api/nodes/delete":
                        controller.cluster.remove_node(str(body.get("id") or ""))
                        self._send_manager_json({"ok": True})
                        return True
                    if sub == "/api/worker/pairing":
                        self._send_manager_json({"name": socket.gethostname(), "url": f"http://127.0.0.1:19542"})
                        return True
                    if sub == "/api/pc-exec-settings":
                        pc_key = str(body.get("pc") or "local")
                        pc_exec_saved[pc_key] = dict(body.get("values") or {})
                        self._send_manager_json({"ok": True, "pc_exec": pc_exec_saved})
                        return True
                    if sub == "/api/residency/lru-policy":
                        if "win" in body:
                            lru_policy["win"] = int(body["win"])
                        if "min_miss" in body:
                            lru_policy["min_miss"] = int(body["min_miss"])
                        if "cpu_first" in body:
                            lru_policy["cpu_first"] = bool(body["cpu_first"])
                        self._send_manager_json(dict(lru_policy))
                        return True
                    if sub == "/api/residency/save-preset":
                        st = controller.session.status()
                        if not st.get("loaded"):
                            raise ValueError("적재된 모델이 없습니다.")
                        rec = controller.presets.save({"name": body.get("name"), "model_id": st["model"], "kv": st["kv"], "context": st["context"]})
                        self._send_manager_json({"ok": True, "preset": rec})
                        return True
                    if sub in ("/api/residency/expert-activity", "/api/residency/rank-order", "/api/residency/slot-limits", "/api/residency/move-experts", "/api/residency/move-component"):
                        self._send_manager_json({"ok": True, "supported": False, "note": "Basalt 런타임에서 전문가 수동 이동/실시간 트레이스는 추후 지원 예정입니다."})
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
