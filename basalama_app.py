#!/usr/bin/env python3
"""Unified basalama application host: illama-identical Chat GUI + /manager/ (pc_web) + OpenAI loopback API.

Default ports (distinct from illama's 8000 / 19440 / 19443):
- Web GUI & /manager/: http://127.0.0.1:8100/
- OpenAI loopback API: http://127.0.0.1:19543/v1
"""

from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import secrets
import socket
import sys
import threading
import time
import urllib.parse
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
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
from basalama.config import DEFAULT_MODELS_DIR, LOCAL_DIR
from basalama import manager_stage_config, placement_manager, preset_chat, residency
from basalama.expert_activity import merge_activity
from basalama.status_worker import (
    EXPERT_ACTIVITY_PATH, EXPERT_RANKS_PATH, MODULE_ASSETS_PATH, RANK_ASSETS_PATH, file_layer_fields, make_status_server, status_key,
)
from basalama.manager_native_split import ManagerNativeSplit, NativeSplitSettings
from basalama.managed_worker import ManagedWorker, configured_key, rear_config
from basalama.stage_link import read_settings
from basalama.model_download import (
    DownloadError,
    DownloadManager,
    curated_sources,
    list_hf_files,
    validate_repo_id,
    validate_revision,
)
from basalama.modules import library as module_library


def _pc_web_memory(controller: BasalamaController) -> dict[str, Any]:
    tel = controller.telemetry()
    return _monitor_memory(tel.get("ram") or {}, tel.get("gpus") or [])


def _monitor_memory(ram: dict[str, Any], gpu_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Translate worker / engine metric names to the Manager schema."""

    gpus = []
    for g in gpu_rows:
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
                "util": g.get("util_pct"),
                "temp": g.get("temp_c"),
                "load_pct": g.get("util_pct"),
                "temp_c": g.get("temp_c"),
            }
        )
    return {
        "ram_total": ram.get("total_gib") or None,
        "ram_free": ram.get("free_gib"),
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


def _status_catalog(controller: BasalamaController) -> list[dict[str, Any]]:
    fields = ("id", "arch", "layers", "embedding_length", "structure", "expert_count")
    return [
        {**{k: model[k] for k in fields if model.get(k) is not None}, **file_layer_fields(model),
         "name": model["id"], "size": model.get("size_label") or ""}
        for model in sorted(controller.catalog.refresh().values(), key=lambda row: row["id"].casefold())
    ]


def _local_tailscale_ip() -> str | None:
    """Return this host's active Tailscale IPv4 (100.64.0.0/10) if present."""
    import ipaddress
    net = ipaddress.IPv4Network("100.64.0.0/10")
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            try:
                if ipaddress.IPv4Address(ip) in net:
                    return ip
            except ValueError:
                continue
    except OSError:
        pass
    return None


def _local_activity(controller, pid=None):
    read = getattr(controller.session, "expert_activity", None)
    samples = [read()] if callable(read) else []
    worker = getattr(controller, "native_worker", None)
    if worker is not None:
        samples.append(worker.expert_activity())
    selected = next((row for row in samples if (row.get("supported") or row.get("cards")) and (pid is None or row.get("pid") == pid)), {})
    spans = selected.get("segments")
    if not spans:
        return selected
    return {**selected, "layers": [row for row in selected["layers"]
                                    if any(lo <= row["layer"] < hi for lo, hi in spans)]}


def _local_residency(controller, *, placement=False):
    snap = controller.session.residency_snapshot()
    worker = getattr(controller, "native_worker", None)
    if worker is not None:
        wsnap = worker.residency_snapshot()
        if wsnap.get("processes"):
            seen = {p.get("pid") for p in snap.get("processes", [])}
            snap = {**snap, "processes": [*snap.get("processes", []), *[p for p in wsnap["processes"] if p.get("pid") not in seen]]}
    # Older runtime snapshots label process-wide working set as allocator output.
    for process in snap["processes"]:
        for component in process.get("components", []):
            if component.get("allocation_source") == "engine-allocator":
                component["allocation_source"] = "process-telemetry"
                component["actual_locations"] = [
                    tier for tier, key in (("VRAM", "gpu_bytes"), ("RAM", "ram_bytes")) if process.get(key)
                ]
    return residency.placement_view(snap, _local_activity(controller)) if placement else snap


def _local_rank_view(controller, pid=None):
    sources = [controller.session]
    worker = getattr(controller, "native_worker", None)
    if worker is not None:
        sources.append(worker)
    for owner in sources:
        get_source = getattr(owner, "expert_rank_source", None)
        if callable(get_source):
            result = residency.rank_view(*get_source(pid))
            if result["supported"]:
                return result
    return residency.rank_view(None, ())


def _local_rank_reports(controller):
    return {
        str(process["pid"]): {
            **_local_rank_view(controller, process["pid"]),
            "model": next((row.get("model") for row in process.get("components", [])
                           if row.get("model")), None),
        }
        for process in _local_residency(controller).get("processes", [])
    }


def _rank_assets(controller, *, public=False):
    rows = module_library(controller.catalog).get("rank", [])
    if public:
        fields = ("id", "label", "layers", "experts", "format", "ranked", "covered_layers", "bytes")
        return [{key: row[key] for key in fields if key in row} for row in rows]
    return rows


def _module_assets(controller):
    lib = module_library(controller.catalog)
    fields = ("id", "label", "method", "arch", "mtp", "mtp_expert_format", "layers", "experts", "format", "ranked", "covered_layers", "bytes")
    out = {}
    for kind in ("mtp", "mmproj", "engram", "rank"):
        items = []
        for row in lib.get(kind, []):
            entry = {key: row[key] for key in fields if key in row}
            p = row.get("path")
            if p:
                entry["filename"] = Path(str(p)).name
            items.append(entry)
        out[kind] = items
    return out


def _peer_reports(controller, pc, path):
    def read(node_id):
        try:
            return controller.cluster.node_expert_report(node_id, path)
        except (OSError, ValueError):
            return None

    if pc != "all":
        return [(pc, read(pc))]
    ids = [row["id"] for row in controller.cluster.list_nodes()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(zip(ids, pool.map(read, ids)))


def _pc_exec_view(controller):
    state = controller.session.status()
    model = controller.catalog.get(state.get("model") or "") if state.get("loaded") else None
    if not model:
        return {"supported": False}
    saved = controller.get_saved_model_settings(model["id"])
    fields = ["ram-margin-gib", "vram-margin-gib"]
    if model.get("arch") == "qwen4exp":
        fields.insert(0, "threads")
    values = {key: saved[key] for key in fields if key in saved}
    for tier in ("ram", "vram"):
        if saved.get(f"{tier}-margin") is False:
            values.pop(f"{tier}-margin-gib", None)
    return {"supported": True, "model": model["id"], "fields": fields, "pc_settings": {"local": values}}


def _save_pc_exec(controller, body):
    view = _pc_exec_view(controller)
    if body.get("pc") not in (None, "", "local") or not view["supported"]:
        raise ValueError("현재 모델이 적재된 이 PC에서 실행 설정을 변경하십시오.")
    values = body["values"]
    fields = view["fields"]
    if body.get("model") != view["model"] or not isinstance(values, dict) or not values.keys() <= set(fields):
        raise ValueError("현재 모델과 설정 항목을 확인하십시오.")
    for key, value in values.items():
        if key == "threads":
            valid = type(value) is int and 1 <= value <= 256
        else:
            valid = type(value) in (int, float) and math.isfinite(value) and 0.1 <= value <= 256
        if not valid:
            raise ValueError(f"{key} 범위가 올바르지 않습니다.")
    settings = {key: values.get(key) for key in fields}
    for tier in ("ram", "vram"):
        settings[f"{tier}-margin"] = True if f"{tier}-margin-gib" in values else None
    controller.application_model_settings({"model": view["model"], "settings": settings, "defer_reload": True})
    return {"ok": True, "values": values, "live_applied": False}



def _start_status_listener(controller: BasalamaController) -> ThreadingHTTPServer | None:
    """Opt-in, private authenticated telemetry; unrelated to engine and simulator."""
    path = LOCAL_DIR / "status_link.json"
    if not path.is_file():
        return None
    try:
        with path.open("rb") as stream:
            raw = stream.read(4097)
        if len(raw) > 4096:
            raise ValueError("oversized status settings")
        conf = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(conf, dict) or set(conf) != {"host", "peer_host", "port"}:
            raise ValueError("invalid status settings")
        key_path = LOCAL_DIR / "status_link.key"
        with key_path.open("rb") as stream:
            key_text = stream.read(129).decode("ascii").strip()
        key = status_key(key_text)
        report_providers = {
            EXPERT_ACTIVITY_PATH: lambda: _local_activity(controller),
            EXPERT_RANKS_PATH: lambda: _local_rank_reports(controller),
            RANK_ASSETS_PATH: lambda: _rank_assets(controller, public=True),
            MODULE_ASSETS_PATH: lambda: _module_assets(controller),
        }
        bind_host = conf["host"]
        ts_ip = _local_tailscale_ip()
        try:
            server = make_status_server(socket.gethostname(), bind_host, conf["port"],
                                        conf["peer_host"], key,
                                        catalog_provider=lambda: _status_catalog(controller),
                                        residency_provider=lambda: _local_residency(controller, placement=True),
                                        report_providers=report_providers)
            if ts_ip and ts_ip != bind_host:
                try:
                    extra = make_status_server(socket.gethostname(), ts_ip, conf["port"],
                                               conf["peer_host"], key,
                                               catalog_provider=lambda: _status_catalog(controller),
                                               residency_provider=lambda: _local_residency(controller, placement=True),
                                               report_providers=report_providers)
                    threading.Thread(target=extra.serve_forever, daemon=True, name="basalama-status-ts").start()
                    controller._extra_status_server = extra
                except OSError:
                    pass
        except OSError:
            if not ts_ip or ts_ip == bind_host:
                raise
            bind_host = ts_ip
            server = make_status_server(socket.gethostname(), bind_host, conf["port"],
                                        conf["peer_host"], key,
                                        catalog_provider=lambda: _status_catalog(controller),
                                        residency_provider=lambda: _local_residency(controller, placement=True),
                                        report_providers=report_providers)
        controller.cluster.monitor_key = key
        controller.status_link_url = f"http://{bind_host}:{server.server_port}"
        return server
    except (TypeError, ValueError, OSError) as exc:
        print(f"Basalama PC status listener unavailable: {type(exc).__name__}", file=sys.stderr, flush=True)
        return None


def _manager_preset_row(model: dict[str, Any], modules: dict[str, Any]) -> list[dict[str, Any]]:
    layers = model.get("layers")
    if not isinstance(layers, int) or isinstance(layers, bool) or layers < 1:
        return []
    row: dict[str, Any] = {"pc": "local", "model": model["id"], "start": 0, "end": layers,
                           "memory": "gpu", "gpu": 0}
    for key, field in (("mmproj-module", "projector"), ("mtp-module", "draft_model")):
        if modules.get(key):
            value = modules[key]
            row[field] = "none" if value == "none" else {"module": value}
    if "engram-module" in modules:
        value = modules["engram-module"]
        row["engram"] = [value] if value and value != "none" else []
    if modules.get("rank-module"):
        row["expert_rank"] = modules["rank-module"]
    return [row]


def _manager_preset_modules(model: dict[str, Any], rows: Any) -> dict[str, str]:
    expected = _manager_preset_row(model, {})
    error = "현재 프리셋은 이 PC의 GPU 0에서 한 모델의 모든 레이어를 실행하는 구성만 지원합니다."
    if not isinstance(rows, list) or len(rows) != 1 or not expected or not isinstance(rows[0], dict):
        raise ValueError(error)
    row = rows[0]
    if any(type(row.get(k)) is not type(v) or row[k] != v for k, v in expected[0].items()):
        raise ValueError(error)
    if row.get("structure", "auto") != "auto" or row.get("expert_placement", True) is not True:
        raise ValueError("모델 구조와 전문가 배치를 개별 프리셋에서 바꾸는 기능은 아직 지원하지 않습니다.")
    result: dict[str, str] = {}
    for key, field in (("mmproj-module", "projector"), ("mtp-module", "draft_model")):
        if field in row:
            value = row[field]
            if value == "none":
                result[key] = value
            elif isinstance(value, dict) and isinstance(value.get("module"), str) and value["module"]:
                result[key] = value["module"]
            else:
                raise ValueError("선택한 모듈 형식은 아직 지원하지 않습니다.")
    if "expert_rank" in row:
        if not isinstance(row["expert_rank"], str) or not row["expert_rank"]:
            raise ValueError("전문가 랭크 선택을 확인하십시오.")
        result["rank-module"] = row["expert_rank"]
    if "engram" in row:
        values = row["engram"]
        if not isinstance(values, list) or len(values) > 1 or any(not isinstance(v, str) or not v for v in values):
            raise ValueError("현재 프리셋은 외부 Engram 경로를 하나만 지원합니다.")
        result["engram-module"] = values[0] if values else "none"
    return result


def _preset_pcs(controller: BasalamaController) -> list[dict[str, str]]:
    return [{"id": "local", "name": socket.gethostname() + " (이 PC)"}] + [
        {"id": n["id"], "name": n["name"]} for n in controller.cluster.list_nodes()
    ]


def _planning_rows(rows: Any, pcs: list[dict[str, str]], layers: int) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or not 1 <= len(rows) <= 256 or layers < 1:
        raise ValueError("유효한 모델과 실행 구간을 선택하십시오.")
    allowed = {pc["id"] for pc in pcs}
    result = []
    cursor = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("실행 구간 형식이 올바르지 않습니다.")
        pc, model, lo, hi = (row.get(k) for k in ("pc", "model", "start", "end"))
        mem, gpu = row.get("memory"), row.get("gpu")
        if (not isinstance(pc, str) or pc not in allowed or not isinstance(model, str)
                or not model.strip() or len(model) > 512):
            raise ValueError("등록된 PC와 해당 PC의 모델 이름을 확인하십시오.")
        if type(lo) is not int or type(hi) is not int or lo != cursor or not lo < hi <= layers:
            raise ValueError("레이어는 0부터 끝까지 빈 곳이나 중복 없이 연결해야 합니다.")
        if mem not in ("gpu", "ram") or (mem == "gpu" and (type(gpu) is not int or not 0 <= gpu <= 31)):
            raise ValueError("적재 메모리와 GPU 번호를 확인하십시오.")
        clean = {"pc": pc, "model": model.strip(), "start": lo, "end": hi,
                 "memory": mem, "gpu": gpu if mem == "gpu" else None}
        for key in ("structure", "expert_placement", "expert_rank", "projector", "draft_model", "engram"):
            if key in row:
                clean[key] = row[key]
        result.append(clean)
        cursor = hi
    if cursor != layers:
        raise ValueError("마지막 구간은 모델의 끝 레이어까지 지정하십시오.")
    return result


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
                **file_layer_fields(m),
                "mtp_layers": 0,
                "embedding_length": m.get("embedding_length"),
                "structure": m.get("structure", "unknown"),
                "expert_count": m.get("expert_count"),
                "engram_embedded": bool(m.get("engram_embedded")),
                "dspark_embedded": bool(m.get("dspark_embedded")),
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
        "mtp_modules": [r for r in lib.get("mtp", []) if r.get("method") == "mtp"],
        "dflash_modules": [r for r in lib.get("mtp", []) if r.get("method") == "dflash"],
        "dspark_modules": [r for r in lib.get("mtp", []) if r.get("method") == "dspark"],
        "mmproj_modules": lib.get("mmproj", []),
        "presets": [{**preset, "base_model": preset["model_id"]} for preset in controller.presets.list_presets() if preset.get("model_id")],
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
            "target_layout": False,
            "free_layer_order": False,
            "preset_pc_layouts": True,
            "chimera_presets": False,
            "local_full_model_presets": True,
            "model_references": 1,
            "preset_settings": 1,
            "vision_embeddings": 1,
            "runtime_residency": 1,
        },
    }


def _local_manager_origin(client: str, host: str, port: int) -> str | None:
    if client not in ("127.0.0.1", "::1") or host not in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"):
        return None
    return f"http://{host}"


def make_unified_handler(chat_mod: Any, controller: BasalamaController, native_split: ManagerNativeSplit | None = None):
    csrf_token = "basalama-local-csrf"
    native_split_token = secrets.token_urlsafe(32)
    stage_config_lock = threading.Lock()
    native_split_generation = threading.Lock()
    controller.native_split = native_split

    def _refresh_after_download() -> None:
        controller.catalog.refresh()
        module_library(controller.catalog, refresh=True)

    def _default_download_dirs() -> tuple[Path, Path]:
        # Prefer basalama's own `./models` for downloads unless CLI/env explicitly overrode models_dir.
        if controller.config.models_dir_source == "local_config":
            return (DEFAULT_MODELS_DIR, DEFAULT_MODELS_DIR / "attachments")
        return (controller.config.models_dir, controller.config.modules_dir)

    downloader = DownloadManager(
        get_dirs=_default_download_dirs,
        on_complete=_refresh_after_download,
    )
    controller.downloader = downloader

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

        def _native_split_origin(self) -> str | None:
            return _local_manager_origin(self.client_address[0], self.headers.get("Host", ""), self.server.server_port)

        def _handle_native_split(self, sub: str) -> bool:
            if self.command != "POST" or sub not in ("/api/native-split/connect", "/api/native-split/check", "/api/native-split/generate"):
                return False
            active_split = getattr(controller, "native_split", None)
            if active_split is None:
                self._send_manager_json({"error": "네이티브 분산 테스트가 설정되지 않았습니다."}, 404)
                return True
            origin = self._native_split_origin()
            supplied = self.headers.get("X-Basalama-Native-Token", "").encode("utf-8")
            if (origin is None or self.headers.get("Origin") != origin or
                    not hmac.compare_digest(supplied, native_split_token.encode("ascii"))):
                self._send_manager_json({"error": "이 PC의 관리 화면에서 실행하십시오."}, 403)
                return True
            try:
                if self.headers.get_content_type() != "application/json" or not 2 <= int(self.headers.get("Content-Length", "0")) <= 65536:
                    raise ValueError("요청 본문은 64 KiB 이하의 JSON이어야 합니다.")
                body = self._read_manager_body()
                if sub.endswith("/connect") and not body:
                    answer = active_split.connect()
                elif sub.endswith("/check") and not body:
                    answer = active_split.check()
                elif sub.endswith("/generate") and set(body) == {"prompt", "max_tokens"}:
                    if not native_split_generation.acquire(blocking=False):
                        raise RuntimeError("분산 추론이 이미 실행 중입니다.")
                    try:
                        answer = active_split.generate(body["prompt"], body["max_tokens"])
                    finally:
                        native_split_generation.release()
                else:
                    raise ValueError("지원하지 않는 분산 테스트 요청입니다.")
                self._send_manager_json(answer)
            except (ValueError, RuntimeError, OSError) as exc:
                self._send_manager_json({"error": str(exc)}, 400)
            return True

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
            if sub == "/api/native-split/settings" and self.command == "POST":
                origin = self._native_split_origin()
                supplied = self.headers.get("X-Basalama-Native-Token", "").encode("utf-8")
                if origin is None or self.headers.get("Origin") != origin or not hmac.compare_digest(
                        supplied, native_split_token.encode("ascii")):
                    self._send_manager_json({"error": "이 PC의 관리 화면에서 설정하세요."}, 403)
                    return True
                try:
                    if self.headers.get_content_type() != "application/json" or not 2 <= int(self.headers.get("Content-Length", "0")) <= 4096:
                        raise ValueError("작업기 설정 요청 형식이 올바르지 않습니다.")
                    body = self._read_manager_body()
                    role = body.get("role")
                    if type(role) is not str or role not in ("front", "rear"):
                        raise ValueError("올바른 작업기 역할을 선택하세요.")
                    if set(body) not in ({"role"}, {"role", "settings"}):
                        raise ValueError("작업기 설정 요청 형식이 올바르지 않습니다.")
                    locked = role in getattr(controller, "stage_cli_overrides", ())
                    with stage_config_lock:
                        if "settings" in body:
                            if locked:
                                raise ValueError("실행 옵션으로 지정한 작업기 설정은 여기서 변경할 수 없습니다.")
                            row = manager_stage_config.save_config(LOCAL_DIR, role, body["settings"], controller.catalog)
                            restart_required = True
                            if role == "front" and not native_split_generation.locked():
                                front_path = manager_stage_config.settings_path(LOCAL_DIR, "front")
                                controller.native_split = ManagerNativeSplit(
                                    controller.session,
                                    NativeSplitSettings.parse(read_settings(front_path), configured_key(LOCAL_DIR)),
                                )
                                restart_required = False
                            elif role == "rear" and callable(getattr(controller, "reload_native_worker", None)):
                                controller.reload_native_worker(manager_stage_config.settings_path(LOCAL_DIR, "rear"))
                                restart_required = False
                            self._send_manager_json({"settings": row, "restart_required": restart_required})
                        else:
                            row = manager_stage_config.read_view(LOCAL_DIR, role)
                            models = sorted(controller.catalog.refresh(), key=str.casefold)
                            self._send_manager_json({"settings": row, "models": models, "locked": locked})
                except (ValueError, RuntimeError) as exc:
                    self._send_manager_json({"error": str(exc)}, 400)
                except OSError:
                    self._send_manager_json({"error": "로컬 작업기 설정 파일을 읽거나 저장할 수 없습니다."}, 400)
                return True
            if self._handle_native_split(sub):
                return True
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
                if sub == "/api/downloads/presets":
                    self._send_manager_json({"presets": curated_sources()})
                    return True
                if sub == "/api/downloads/status":
                    self._send_manager_json(downloader.status())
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
                            "capabilities": {"pc_exec_settings": True, "global_lru_policy": True},
                            "status": st,
                            **({"native_setup_token": native_split_token} if self._native_split_origin() else {}),
                            "native_worker": (controller.native_worker.status() if getattr(controller, "native_worker", None)
                                              else {"phase": getattr(controller, "native_worker_phase", "not_configured"),
                                                    "model_ready": False}),
                            **({"native_split": {"model": active_split.settings.model, "token": native_split_token,
                                                   "uses_saved_preset": (not active_split.settings.model and
                                                       getattr(active_split.settings, "allow_prepare", False) is True)}}
                               if (active_split := getattr(controller, "native_split", None)) is not None and self._native_split_origin() else {}),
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
                            extra_models_dirs=body.get("extra_models_dirs"),
                            extra_modules_dirs=body.get("extra_modules_dirs"),
                            reset_models_dir=bool(body.get("reset_models_dir")),
                            reset_modules_dir=bool(body.get("reset_modules_dir")),
                            create_missing=bool(body.get("create_missing")),
                        )
                        self._send_manager_json({"ok": True, "paths": info})
                        return True
                    if sub == "/api/paths/init":
                        origin = self._native_split_origin()
                        if origin is None or self.headers.get("Origin") != origin:
                            self._send_manager_json({"error": "폴더 초기화는 이 PC의 관리 화면에서만 실행할 수 있습니다."}, 403)
                            return True
                        info = controller.init_standalone_layout(reset_to_default=bool(body.get("reset_to_default")))
                        self._send_manager_json({"ok": True, "paths": info})
                        return True
                    if sub == "/api/downloads/list":
                        origin = self._native_split_origin()
                        if origin is None or self.headers.get("Origin") != origin:
                            self._send_manager_json({"error": "모델 조회는 이 PC의 관리 화면에서만 실행할 수 있습니다."}, 403)
                            return True
                        repo = validate_repo_id(body.get("repo") or "")
                        rev = validate_revision(body.get("revision"))
                        files = list_hf_files(repo, rev)
                        self._send_manager_json({"repo": repo, "revision": rev, "files": files})
                        return True
                    if sub == "/api/downloads/start":
                        origin = self._native_split_origin()
                        if origin is None or self.headers.get("Origin") != origin:
                            self._send_manager_json({"error": "모델 다운로드는 이 PC의 관리 화면에서만 실행할 수 있습니다."}, 403)
                            return True
                        raw_files = body.get("files")
                        if isinstance(raw_files, str):
                            raw_files = [raw_files]
                        target_models_dir = None
                        raw_target = str(body.get("target_models_dir") or "").strip()
                        if raw_target:
                            cand = Path(raw_target).expanduser().resolve()
                            allowed_roots = {
                                os.path.normcase(os.path.abspath(str(p)))
                                for p in (DEFAULT_MODELS_DIR, *controller.config.all_models_dirs)
                            }
                            if os.path.normcase(os.path.abspath(str(cand))) not in allowed_roots:
                                raise DownloadError("허용된 모델 폴더 목록에 있는 경로만 저장 위치로 선택할 수 있습니다.")
                            target_models_dir = cand
                        job = downloader.start(
                            repo=body.get("repo") or "",
                            files=raw_files or [],
                            kind=body.get("kind") or "model",
                            model_id=body.get("model_id") or None,
                            revision=body.get("revision") or "main",
                            all_shards=bool(body.get("all_shards")),
                            target_models_dir=target_models_dir,
                        )
                        self._send_manager_json({"ok": True, "job": job})
                        return True
                    if sub == "/api/downloads/cancel":
                        origin = self._native_split_origin()
                        if origin is None or self.headers.get("Origin") != origin:
                            self._send_manager_json({"error": "다운로드 취소는 이 PC의 관리 화면에서만 실행할 수 있습니다."}, 403)
                            return True
                        self._send_manager_json(downloader.cancel())
                        return True
                    if sub == "/api/monitor":
                        local_pc = {
                            "id": "",
                            "name": socket.gethostname(),
                            "online": True,
                            "memory": _pc_web_memory(controller),
                            "residency": _local_residency(controller, placement=True),
                        }
                        remote_pcs = []
                        for n in controller.cluster.poll_nodes(timeout=1.5):
                            w = n.get("worker") or {}
                            remote_res = w.get("residency") if isinstance(w.get("residency"), dict) else None
                            if (n.get("online") and isinstance(remote_res, dict)
                                    and any(isinstance(p, dict) and not p.get("placement") for p in remote_res.get("processes", []))):
                                try:
                                    peer_act_rows = _peer_reports(controller, n["id"], EXPERT_ACTIVITY_PATH)
                                    peer_act = peer_act_rows[0][1] if peer_act_rows and isinstance(peer_act_rows[0][1], dict) else {}
                                    if peer_act:
                                        remote_res = residency.placement_view(remote_res, peer_act)
                                except Exception:
                                    pass
                            remote_pcs.append(
                                {
                                    "id": n["id"],
                                    "name": n["name"],
                                    "online": bool(n.get("online")),
                                    "stage_backend": w.get("stage_backend"),
                                    "executes_layers": w.get("executes_layers") is True,
                                    "error": n.get("error") or "",
                                    "memory": _monitor_memory(w.get("ram", {}), w.get("gpus", [])) if n.get("online") else None,
                                    "residency": remote_res,
                                }
                            )
                        self._send_manager_json({"pcs": [local_pc] + remote_pcs, "pc_exec": _pc_exec_view(controller)})
                        return True
                    if sub == "/api/profile/info":
                        self._send_manager_json(_pc_web_profile(controller))
                        return True
                    if sub == "/api/layout/models":
                        pc = body.get("pc") or "local"
                        if pc == "local":
                            data = _pc_web_profile(controller)
                        elif any(n["id"] == pc for n in controller.cluster.list_nodes()):
                            remote_mods = _peer_reports(controller, pc, MODULE_ASSETS_PATH)[0][1]
                            if isinstance(remote_mods, dict):
                                remote_ranks = remote_mods.get("rank") or []
                                all_rmtp = remote_mods.get("mtp") or []
                                remote_mtps = [r for r in all_rmtp if r.get("method") == "mtp"]
                                remote_dflashes = [r for r in all_rmtp if r.get("method") == "dflash"]
                                remote_dsparks = [r for r in all_rmtp if r.get("method") == "dspark"]
                                remote_mmprojs = remote_mods.get("mmproj") or []
                            else:
                                remote_ranks = _peer_reports(controller, pc, RANK_ASSETS_PATH)[0][1]
                                remote_ranks = remote_ranks if isinstance(remote_ranks, list) else []
                                remote_mtps, remote_dflashes, remote_dsparks, remote_mmprojs = [], [], [], []
                            data = {"models": controller.cluster.node_catalog(pc, timeout=4.0),
                                    "rank_modules": remote_ranks,
                                    "mtp_modules": remote_mtps, "dflash_modules": remote_dflashes,
                                    "dspark_modules": remote_dsparks, "mmproj_modules": remote_mmprojs}
                        else:
                            raise ValueError("등록된 PC를 선택하십시오.")
                        self._send_manager_json(data)
                        return True
                    if sub == "/api/layout/info":
                        mid = str(body.get("model") or "")
                        preset = controller.presets.get(mid)
                        m = controller.catalog.get(preset["model_id"] if preset else mid)
                        layers = int(m.get("layers") or 0) if m else 0
                        rows = preset.get("layout_rows") if preset else None
                        if rows is None:
                            rows = _manager_preset_row(m, (preset or {}).get("modules") or {}) if m else []
                        self._send_manager_json({"model": mid, "layers": layers, "rows": rows,
                                                 "pcs": _preset_pcs(controller)})
                        return True
                    if sub == "/api/engram/list":
                        lib = module_library(controller.catalog)
                        self._send_manager_json({"assets": lib.get("engram", []) if body.get("pc") in (None, "", "local") else []})
                        return True
                    if sub == "/api/presets/save":
                        pid = body.get("preset_id") or body.get("id")
                        prior = controller.presets.get(pid) if pid else None
                        mid = str(body.get("model") or body.get("model_id") or "")
                        model = controller.catalog.get(mid)
                        if not model:
                            raise ValueError("선택한 모델을 찾을 수 없습니다.")
                        same = prior if prior and prior.get("model_id") == mid else {}
                        defaults = controller.get_saved_model_settings(mid)
                        if body.get("plan_only") is True:
                            rows = _planning_rows(body.get("rows"), _preset_pcs(controller), int(model.get("layers") or 0))
                            if rows != same.get("layout_rows"):
                                same = {k: v for k, v in same.items() if k != "expert_snapshot"}
                            rec = controller.presets.save({
                                **same, "id": pid, "name": body.get("name"), "model_id": mid,
                                "layout_rows": rows, "modules": same.get("modules") or {},
                                "spec_mode": same.get("spec_mode") or "off",
                                "kv": same.get("kv") or defaults.get("kv-cache") or "fp16",
                                "context": same.get("context") or defaults.get("context") or 16384,
                            })
                            self._send_manager_json({"ok": True, "preset": {**rec, "base_model": mid, "rows": rows},
                                                     "profile": _pc_web_profile(controller)})
                            return True
                        modules = _manager_preset_modules(model, body.get("rows"))
                        if same.get("layout_rows") is not None:
                            same = {k: v for k, v in same.items() if k != "expert_snapshot"}
                        embedded_dspark = (model.get("arch") == "deepseek41" and model.get("format") == "basalt-pack"
                                            and model.get("dspark_embedded") is True)
                        if embedded_dspark:
                            default_mode = "dspark" if defaults.get("dspark") is True else "off"
                        else:
                            default_mode = "lookup" if defaults.get("draft") is True else "off"
                        if "spec_mode" not in body:
                            selected = modules.get("mtp-module")
                            previous = (same.get("modules") or {}).get("mtp-module")
                            existing = same.get("spec_mode") if selected == previous else None
                            if selected not in (None, "none") and existing not in ("mtp", "dflash", "dflash2"):
                                asset = next((r for r in module_library(controller.catalog).get("mtp", [])
                                              if r["id"] == selected), None)
                                if not asset or asset["method"] not in {"mtp", "dflash"}:
                                    raise ValueError("선택한 MTP / DFlash2 모듈을 확인하십시오.")
                                existing = asset["method"]
                            if selected == "none" and existing in ("mtp", "dflash", "dflash2"):
                                existing = None
                            spec_mode = str(existing or default_mode)
                        else:
                            spec_mode = str(body.get("spec_mode") or same.get("spec_mode") or default_mode)
                        if spec_mode not in {"off", "lookup", "mtp", "dflash", "dflash2", "dspark"}:
                            raise ValueError("추측 디코딩 모드를 확인하십시오.")
                        selected_draft = modules.get("mtp-module") not in (None, "none")
                        if spec_mode == "dspark":
                            if not embedded_dspark or selected_draft:
                                raise ValueError("DSpark는 드래프터가 내장된 DeepSeek .basalt 팩만 지원합니다.")
                        elif spec_mode == "lookup" and embedded_dspark:
                            raise ValueError("DSpark 내장 팩은 lookup 단독을 지원하지 않습니다.")
                        elif spec_mode in {"dflash", "dflash2"}:
                            if model.get("arch") != "qwen4exp":
                                raise ValueError("현재 이 런타임에서 DFlash2는 Qwen4 모델만 지원합니다.")
                            if not selected_draft:
                                raise ValueError("DFlash2 모듈을 명시적으로 선택하십시오.")
                        elif spec_mode == "mtp":
                            if selected_draft and model.get("arch") != "qwen4exp":
                                raise ValueError("외부 MTP는 Qwen Flash Next 모델만 지원합니다.")
                            if not selected_draft and not model.get("mtp"):
                                raise ValueError("호환 MTP 모듈을 선택하거나 내장 MTP가 있는 모델을 사용하십시오.")
                        elif selected_draft:
                            raise ValueError("외부 추측 모듈을 사용하려면 MTP 또는 DFlash2 모드를 선택하십시오.")
                        rec = controller.presets.save({
                            **same, "id": pid, "name": body.get("name"), "model_id": mid,
                            "modules": modules, "layout_rows": None,
                            "kv": same.get("kv") or defaults.get("kv-cache") or "fp16",
                            "context": same.get("context") or defaults.get("context") or 16384,
                            "spec_mode": spec_mode,
                        })
                        rec["base_model"] = rec["model_id"]
                        rec["rows"] = _manager_preset_row(model, modules)
                        self._send_manager_json({"ok": True, "preset": rec, "profile": _pc_web_profile(controller)})
                        return True
                    if sub == "/api/presets/delete":
                        pid = str(body.get("preset_id") or body.get("id") or "")
                        preset = controller.presets.get(pid)
                        if not preset or not controller.presets.delete(pid):
                            raise ValueError("프리셋을 찾을 수 없습니다.")
                        self._send_manager_json({"ok": True, "name": preset["name"], "profile": _pc_web_profile(controller)})
                        return True
                    if sub == "/api/presets/apply":
                        pid = str(body.get("preset_id") or body.get("id") or "")
                        preset = controller.presets.get(pid)
                        if not preset:
                            raise ValueError("프리셋을 찾을 수 없습니다.")
                        t0 = time.monotonic()
                        if preset.get("layout_rows") is not None:
                            if not preset.get("expert_snapshot"):
                                raise ValueError("분산 배치를 적재하려면 채팅에서 프리셋을 선택하십시오.")
                            origin = self._native_split_origin()
                            if not origin or self.headers.get("Origin") != origin or self.headers.get("X-Illama-Token") != csrf_token:
                                self._send_manager_json({"error": "이 PC의 연결 관리자에서 실행하십시오."}, 403)
                                return True
                            plan = preset_chat.resolve(controller, preset_chat.PREFIX + preset["id"])
                            if preset_chat.prepare(controller, plan) is None:
                                raise ValueError("여러 구간이 있는 배치는 채팅에서 이 프리셋을 선택하면 복원됩니다.")
                            self._send_manager_json({"ok": True, "load_s": time.monotonic() - t0,
                                                     "status": controller.session.status(), "profile": _pc_web_profile(controller)})
                            return True
                        mods = preset.get("modules") or {}
                        st = placement_manager.load_solo(
                            controller.session, preset,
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
                            node_id=str(body.get("id") or "") or None,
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
                        url = getattr(controller, "status_link_url", None)
                        if not url:
                            raise ValueError("이 PC에 상태 조회용 사설 주소가 설정되어 있지 않습니다.")
                        self._send_manager_json({"name": socket.gethostname(), "url": url})
                        return True
                    if sub == "/api/pc-exec-settings":
                        result = _save_pc_exec(controller, body) if "values" in body else _pc_exec_view(controller)
                        self._send_manager_json(result)
                        return True
                    placement_actions = {
                        "/api/residency/lru-policy": "policy",
                        "/api/residency/move-experts": "move",
                        "/api/residency/slot-limits": "limits",
                        "/api/residency/save-preset": "save",
                    }
                    action = placement_actions.get(sub)
                    if action:
                        if action == "policy" and not body:
                            self._send_manager_json(placement_manager.dispatch(controller, action, body))
                            return True
                        origin = self._native_split_origin()
                        if not origin or self.headers.get("Origin") != origin or self.headers.get("X-Illama-Token") != csrf_token:
                            self._send_manager_json({"error": "이 PC의 연결 관리자에서 실행하십시오."}, 403)
                            return True
                        if action == "save":
                            result = placement_manager.save_current(controller, body.get("name"))
                        else:
                            result = placement_manager.dispatch(controller, action, body)
                        self._send_manager_json(result)
                        return True
                    if sub in ("/api/rank/list", "/api/rank/register"):
                        pc = body.get("pc") or "local"
                        if sub.endswith("/register"):
                            if self._native_split_origin() is None or self.headers.get("Origin") != self._native_split_origin():
                                self._send_manager_json({"error": "Open the Manager on this PC to register a file."}, 403)
                                return True
                            if pc != "local":
                                raise ValueError("Register rank files in the Manager running on their PC.")
                            registered = residency.register_rank(controller.catalog, body.get("path"), body.get("label"))
                        else:
                            registered = None
                        if pc == "local":
                            assets = _rank_assets(controller)
                            root = str(controller.config.modules_dir / "rank")
                        else:
                            assets = _peer_reports(controller, pc, RANK_ASSETS_PATH)[0][1]
                            root = None
                        if not isinstance(assets, list):
                            raise ValueError("Worker rank inventory unavailable.")
                        self._send_manager_json({"assets": assets, "registered": registered, "root": root})
                        return True
                    if sub in ("/api/residency/expert-activity", "/api/residency/rank-order"):
                        pc = str(body.get("pc") or "local")
                        pid = body.get("pid")
                        layer = body.get("layer", -1)
                        if pid is not None and (type(pid) is not int or pid <= 0):
                            raise ValueError("Invalid process ID.")
                        if type(layer) is not int or not -1 <= layer <= 4096:
                            raise ValueError("Invalid layer index.")
                        if sub.endswith("/rank-order"):
                            model = body.get("model")
                            if model and not isinstance(model, str):
                                raise ValueError("Invalid model ID.")
                            reports = []
                            if pc in ("local", "all"):
                                if model:
                                    local_ranks = _local_rank_reports(controller)
                                    reports.extend([local_ranks.get(str(pid), {})] if pid is not None else local_ranks.values())
                                else:
                                    reports.append(_local_rank_view(controller, pid))
                            if pc != "local":
                                for _, ranks in _peer_reports(controller, pc, EXPERT_RANKS_PATH):
                                    if isinstance(ranks, dict):
                                        reports.extend([ranks.get(str(pid), {})] if pid is not None else ranks.values())
                            orders = {}
                            sources = []
                            for report in reports:
                                if report.get("supported") and (not model or pc == "all" or report.get("model") == model):
                                    sources.append(report["source"])
                                    for key, order in report["orders"].items():
                                        orders.setdefault(key, order)
                            result = {"supported": bool(orders), "source": " + ".join(dict.fromkeys(sources))}
                            if layer == -1:
                                result["orders"] = orders
                            else:
                                result["order"] = orders.get(str(layer), [])
                        else:
                            probe_running = native_split_generation.locked()
                            activity = _local_activity(controller, pid) if pc in ("local", "all") and not probe_running else {}
                            peers = _peer_reports(controller, pc, EXPERT_ACTIVITY_PATH) if pc != "local" else []
                            peers = [(key, sample) for key, sample in peers if isinstance(sample, dict)
                                     and (pid is None or sample.get("pid") == pid)]
                            if pc == "all":
                                result = merge_activity([("local", activity), *peers])
                            elif pc == "local":
                                result = {"scope": "local", **activity} if activity else {}
                            else:
                                result = {"scope": "remote", **peers[0][1]} if peers and peers[0][1] else {}
                            if not result.get("supported"):
                                source = "native-split-unavailable" if probe_running else (
                                    "remote-unavailable" if pc not in ("local", "all") else "unavailable")
                                result = {"supported": False, "live": False, "scope": "none",
                                          "source": source, "layers": []}
                        self._send_manager_json({"ok": True, **result})
                        return True
                    if sub == "/api/residency/move-component":
                        self._send_manager_json({"ok": False, "supported": False, "error": "이 엔진은 공통 가중치의 장치 변경을 지원하지 않습니다."}, 501)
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
    p.add_argument("--native-split-config", type=Path, default=None,
                   help="Opt-in Manager native split test: local JSON (host, port; optionally model, cut, context); requires BASALAMA_STAGE_KEY")
    p.add_argument("--native-worker-config", type=Path, default=None,
                   help="Optional integrated rear worker configuration; defaults to .local/native_worker.json if present")
    p.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    p.add_argument("--api-network", choices=("private", "local", "lan", "tailscale"), default="private",
                   help="Key-protected API listeners. Localhost is always included.")
    p.add_argument("--rotate-api-key", action="store_true", help="Replace the existing client API key on startup")
    args = p.parse_args(argv)

    if len({args.port, args.api_port, 19544}) != 3:
        p.error("Use distinct ports. Port 19544 is reserved for the authenticated API.")

    os.environ.setdefault("BASALAMA_CHAT_DATA", str(REPO_ROOT / ".local" / "chat_data"))
    import illama_chat as chat  # type: ignore

    controller = BasalamaController(args.models_dir, args.modules_dir, args.engine)
    controller.stage_cli_overrides = tuple(role for role, path in
        (("front", args.native_split_config), ("rear", args.native_worker_config)) if path is not None)
    front_config = args.native_split_config or LOCAL_DIR / "native_front.json"
    native_split = None
    if args.native_split_config is not None or front_config.is_file():
        try:
            native_split = ManagerNativeSplit(controller.session,
                NativeSplitSettings.parse(read_settings(front_config), configured_key(LOCAL_DIR)))
        except (TypeError, OSError, ValueError):
            if args.native_split_config is not None:
                raise
            print("Basalama native front configuration is invalid; ordinary chat is still available.", flush=True)
    controller.native_worker = None
    controller.native_worker_phase = "not_configured"
    worker_lock = threading.Lock()
    worker_stack: list[ExitStack] = []

    def reload_native_worker(path: Path, *, strict: bool = False) -> None:
        with worker_lock:
            while worker_stack:
                try:
                    worker_stack.pop().close()
                except Exception:
                    pass
            controller.native_worker = None
            controller.native_worker_phase = "not_configured"
            if not path.is_file():
                return
            try:
                worker = ManagedWorker(controller.session, *rear_config(path, configured_key(LOCAL_DIR)))
            except (KeyError, TypeError, OSError, ValueError):
                controller.native_worker_phase = "invalid_configuration"
                if strict:
                    raise
                print("Basalama native worker configuration is invalid; ordinary chat is still available.", flush=True)
                return
            stack = ExitStack()
            try:
                stack.enter_context(worker.run())
            except OSError:
                stack.close()
                ts_ip = _local_tailscale_ip()
                if ts_ip and ts_ip != worker.settings.host:
                    from dataclasses import replace
                    worker = ManagedWorker(controller.session, replace(worker.settings, host=ts_ip),
                                           worker.allowed, worker.preload, worker.allow_prepare)
                    stack = ExitStack()
                    try:
                        stack.enter_context(worker.run())
                    except OSError:
                        stack.close()
                        controller.native_worker_phase = "listener_failed"
                        print("Basalama native worker could not bind its configured address.", flush=True)
                        return
                else:
                    controller.native_worker_phase = "listener_failed"
                    print("Basalama native worker could not bind its configured address.", flush=True)
                    return
            controller.native_worker = worker
            worker_stack.append(stack)

    controller.reload_native_worker = reload_native_worker
    def _remote_module_assets(pc_id: str) -> dict | None:
        rows = _peer_reports(controller, pc_id, MODULE_ASSETS_PATH)
        if rows and isinstance(rows[0][1], dict):
            return rows[0][1]
        # Fallback for older workers that only expose RANK_ASSETS_PATH
        r_rows = _peer_reports(controller, pc_id, RANK_ASSETS_PATH)
        if r_rows and isinstance(r_rows[0][1], list):
            return {"rank": r_rows[0][1]}
        return None
    controller.remote_module_assets = _remote_module_assets
    worker_config = args.native_worker_config or LOCAL_DIR / "native_worker.json"
    if args.native_worker_config is not None or worker_config.is_file():
        reload_native_worker(worker_config, strict=args.native_worker_config is not None)
    chat.UNIFIED_CONTROLLER = controller

    api_server = make_api_server(controller.session, "127.0.0.1", args.api_port, controller=controller)
    from basalama.api_access import open_listeners, show_access
    key_path, keyed = open_listeners(
        "basalama", 19544, args.api_network,
        lambda host, port, key: make_api_server(controller.session, host, port,
                                                controller=controller, client_key_file=key),
        rotate=args.rotate_api_key)
    chat.LOCAL_API_BASE = f"http://127.0.0.1:{api_server.server_port}"
    chat.ensure_store()

    unified_handler = make_unified_handler(chat, controller, native_split)
    gui_server = ThreadingHTTPServer((args.host, args.port), unified_handler)
    gui_server.daemon_threads = True
    ts_gui_server = None
    ts_gui_url = None
    if args.host in ("127.0.0.1", "localhost"):
        ts_ip = _local_tailscale_ip()
        if ts_ip and ts_ip != args.host:
            try:
                ts_gui_server = ThreadingHTTPServer((ts_ip, gui_server.server_port), unified_handler)
                ts_gui_server.daemon_threads = True
                ts_gui_url = f"http://{ts_ip}:{ts_gui_server.server_port}/"
            except OSError:
                ts_gui_server = None
    status_server = _start_status_listener(controller)

    threads = [
        threading.Thread(target=api_server.serve_forever, daemon=True),
        threading.Thread(target=gui_server.serve_forever, daemon=True),
    ]
    threads.extend(threading.Thread(target=srv.serve_forever, daemon=True) for srv in keyed)
    if ts_gui_server is not None:
        threads.append(threading.Thread(target=ts_gui_server.serve_forever, daemon=True))
    if status_server is not None:
        threads.append(threading.Thread(target=status_server.serve_forever, daemon=True))
    for t in threads:
        t.start()

    gui_url = f"http://127.0.0.1:{gui_server.server_port}/"
    api_url = f"http://127.0.0.1:{api_server.server_port}/v1"
    print(f"basalama GUI:     {gui_url}", flush=True)
    if ts_gui_url:
        print(f"basalama Phone:   {ts_gui_url}", flush=True)
    print(f"basalama Manager: {gui_url}manager/", flush=True)
    print(f"basalama API:     {api_url}", flush=True)
    show_access("basalama", key_path, keyed)
    import github_version
    github_version.start()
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
        with worker_lock:
            while worker_stack:
                try:
                    worker_stack.pop().close()
                except Exception:
                    pass
            controller.native_worker = None
        controller.close()
        for srv in (gui_server, ts_gui_server, api_server, *keyed, status_server):
            if srv is None:
                continue
            try:
                srv.shutdown()
                srv.server_close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
