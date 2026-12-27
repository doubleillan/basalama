"""Dedicated private-LAN status listener. It cannot run models or change worker state."""
from __future__ import annotations

import argparse
from contextlib import closing
import ctypes
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import socket
import threading
import time
from typing import Any
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .monitor import host_ram_info
from .stage_link import private_host


STATUS_KEY = "BASALAMA_STATUS_KEY"
STATUS_PATH = "/worker/health"
CATALOG_PATH = "/worker/catalog"
EXPERT_ACTIVITY_PATH = "/worker/expert-activity"
EXPERT_RANKS_PATH = "/worker/expert-ranks"
RANK_ASSETS_PATH = "/worker/rank-assets"
MODULE_ASSETS_PATH = "/worker/module-assets"
REPORT_PATHS = (EXPERT_ACTIVITY_PATH, EXPERT_RANKS_PATH, RANK_ASSETS_PATH, MODULE_ASSETS_PATH)
MAX_BODY = 4 * 1024 * 1024
MAX_REPORT_BODY = 32 * 1024 * 1024
MAX_SKEW = 300
NONCE_HEADER = "X-Basalama-Status-Nonce"
TIME_HEADER = "X-Basalama-Status-Time"
MAC_HEADER = "X-Basalama-Status-Mac"


def status_key(value: str | None) -> bytes:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError(f"{STATUS_KEY}에는 무작위 32바이트 키(16진수 64자)가 필요합니다.")
    return bytes.fromhex(value)


def _base_url(value: str) -> tuple[str, int]:
    try:
        u = urlsplit(value)
        host, port = u.hostname, u.port
    except ValueError:
        raise ValueError("PC 주소는 http://IPv4:포트 형식이어야 합니다.") from None
    if (u.scheme != "http" or not host or not port or u.netloc != f"{host}:{port}"
            or u.path or u.query or u.fragment or value != f"http://{host}:{port}"):
        raise ValueError("PC 주소는 http://IPv4:포트 형식이어야 합니다.")
    return host, port


def registration_host(value: str) -> str:
    host, _ = _base_url(value)
    return host if host == "127.0.0.1" else private_host(host)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def _domains(path: str, nonce: str, stamp: str, *, body: bytes | None = None) -> bytes:
    if body is None:
        return f"basalama-status-v1\nGET\n{path}\n{stamp}\n{nonce}".encode("ascii")
    head = f"basalama-status-v1\nREPLY\n{stamp}\n{nonce}\n".encode("ascii")
    return head + body


def _mac(key: bytes, path: str, nonce: str, stamp: str, *, body: bytes | None = None) -> str:
    return hmac.new(key, _domains(path, nonce, stamp, body=body), hashlib.sha256).hexdigest()


def _one_header(headers, name: str) -> str:
    values = headers.get_all(name) or []
    return values[0] if len(values) == 1 else ""


def read_status(url: str, key: bytes, timeout: float = 2.0) -> dict[str, Any]:
    host, _ = _base_url(url)
    private_host(host)
    data = _read_response(url, STATUS_PATH, key, timeout)
    if (not isinstance(data, dict) or data.get("service") != "basalama-status"
            or data.get("stage_backend") != "monitor" or data.get("executes_layers") is not False
            or data.get("online") is not True or not isinstance(data.get("ram"), dict)
            or not isinstance(data.get("gpus"), list)):
        raise ValueError("지원되는 상태 응답이 아닙니다.")
    return data


def read_catalog(url: str, key: bytes, timeout: float = 2.0) -> list[dict[str, Any]]:
    host, _ = _base_url(url)
    private_host(host)
    data = _read_response(url, CATALOG_PATH, key, timeout)
    if not isinstance(data, dict) or data.get("service") != "basalama-status":
        raise ValueError("지원되는 카탈로그 응답이 아닙니다.")
    rows = data.get("models")
    if not isinstance(rows, list):
        raise ValueError("잘못된 카탈로그 응답입니다.")
    return _public_models(rows)


def read_expert_report(url: str, path: str, key: bytes, timeout: float = 2.0) -> Any:
    host, _ = _base_url(url)
    private_host(host)
    if path not in REPORT_PATHS:
        raise ValueError("Unsupported worker expert report.")
    data = _read_response(url, path, key, timeout)
    if not isinstance(data, dict) or data.get("service") != "basalama-status" or "report" not in data:
        raise ValueError("Unsupported worker expert response.")
    return data["report"]


def _read_response(url: str, path: str, key: bytes, timeout: float) -> Any:
    nonce, stamp = secrets.token_hex(32), str(int(time.time()))
    req = urllib.request.Request(url + path, headers={
        NONCE_HEADER: nonce, TIME_HEADER: stamp, MAC_HEADER: _mac(key, path, nonce, stamp),
    })
    cap = MAX_REPORT_BODY if path in REPORT_PATHS else MAX_BODY
    try:
        with closing(_OPENER.open(req, timeout=timeout)) as resp:
            raw = resp.read(cap + 1)
            signature = _one_header(resp.headers, MAC_HEADER)
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        if code in (401, 403):
            raise ValueError("상태 조회 인증이 거부됐습니다 (키·허용 IP·시각 확인).") from None
        raise ValueError(f"상태 조회 서비스가 응답하지 않습니다 (HTTP {code}).") from None
    if len(raw) > cap or not re.fullmatch(r"[0-9a-f]{64}", signature):
        raise ValueError("서명된 상태 응답이 아닙니다.")
    if not hmac.compare_digest(signature, _mac(key, path, nonce, stamp, body=raw)):
        raise ValueError("상태 응답 서명 불일치.")
    return json.loads(raw.decode("utf-8"))


def file_layer_fields(row: dict[str, Any]) -> dict[str, Any]:
    """Export only validated half-open physical ranges, never paths or a guessed split."""
    members = row.get("stage_members")
    if isinstance(members, (list, tuple)) and members:
        spans = [part.get("stage") for part in members if isinstance(part, dict)]
    elif isinstance(row.get("file_layer_ranges"), (list, tuple)):
        spans = row["file_layer_ranges"]
    else:
        spans = [row.get("stage") or row.get("file_layers")]
    total = row.get("layers")
    upper = min(total, 2**31 - 1) if type(total) is int else 2**31 - 1
    valid = sorted({tuple(span) for span in spans
                    if isinstance(span, (tuple, list)) and len(span) == 2
                    and all(type(n) is int for n in span) and 0 <= span[0] < span[1] <= upper})
    if len(valid) == 1:
        return {"file_layers": list(valid[0])}
    if valid:
        return {"file_layer_ranges": [list(span) for span in valid]}
    return {}


def _public_models(rows) -> list[dict[str, Any]]:
    """Allowlist metadata; a debug path or file list can never slip into JSON."""
    result = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        mid = row.get("id")
        if not isinstance(mid, str) or not mid or len(mid) > 256 or any(ch in mid for ch in "/\\\\:"):
            continue
        item = {"id": mid}
        for key in ("name", "arch", "size", "structure"):
            val = row.get(key)
            if isinstance(val, str) and len(val) <= 256 and not any(ch in val for ch in "/\\\\:"):
                item[key] = val
        for key in ("layers", "embedding_length", "expert_count"):
            val = row.get(key)
            if type(val) is int and 0 <= val <= 2**63 - 1:
                item[key] = val
        item.update(file_layer_fields(row))
        result.append(item)
    return result


def _gpu_status() -> list[dict[str, Any]]:
    """Query local driver APIs only; no subprocess or remote telemetry."""
    class Memory(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("total", "free", "used")]

    if os.name != "nt":
        return []
    try:
        system = ctypes.create_unicode_buffer(32768)
        k32 = ctypes.windll.kernel32
        n = k32.GetSystemDirectoryW(system, len(system))
        if not 0 < n < len(system):
            return []
        dll = Path(system.value) / "nvml.dll"
        if not dll.is_file():
            # NVIDIA's older Windows installers keep the same driver DLL here.
            dll = dll.parents[2] / "Program Files" / "NVIDIA Corporation" / "NVSMI" / "nvml.dll"
        nv = ctypes.WinDLL(str(dll), winmode=0x00000800 | 0x00000100)
        if nv.nvmlInit_v2() != 0:
            return []
    except (AttributeError, OSError):
        return []
    try:
        count = ctypes.c_uint()
        if nv.nvmlDeviceGetCount_v2(ctypes.byref(count)):
            return []
        result = []
        for index in range(min(count.value, 32)):
            dev, name, mem = ctypes.c_void_p(), ctypes.create_string_buffer(96), Memory()
            if nv.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(index), ctypes.byref(dev)):
                continue
            if nv.nvmlDeviceGetName(dev, name, ctypes.c_uint(len(name))) or nv.nvmlDeviceGetMemoryInfo(dev, ctypes.byref(mem)):
                continue
            result.append({"index": index, "name": name.value.decode("utf-8", "replace"),
                           "total_mib": mem.total // (1024**2), "free_mib": mem.free // (1024**2),
                           "used_mib": mem.used // (1024**2)})
            # Optional on some boards. Keep memory telemetry if the query is unsupported.
            limit = ctypes.c_uint()
            query = getattr(nv, "nvmlDeviceGetEnforcedPowerLimit", None)
            if query is not None and not query(dev, ctypes.byref(limit)) and limit.value:
                result[-1]["power_limit_w"] = limit.value / 1000
        return result
    except (AttributeError, OSError):
        return []
    finally:
        nv.nvmlShutdown()


def _local_status() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    return host_ram_info(), _gpu_status()


class _StatusServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, address, handler, allowed_host):
        self.allowed_host = allowed_host
        self.slots = threading.BoundedSemaphore(8)
        super().__init__(address, handler)

    def verify_request(self, request, client_address):
        if isinstance(self.allowed_host, (set, frozenset, tuple, list)):
            return client_address[0] in self.allowed_host
        return client_address[0] == self.allowed_host

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request, client_address):
        # Do not persist request contents, credentials or IPs on socket error.
        return


def _make_server(host: str, port: int, allowed_host: str, key: bytes,
                 name: str, telemetry=_local_status, catalog_provider=None, residency_provider=None,
                 report_providers=None) -> _StatusServer:
    # Internal factory permits loopback only for in-process tests; production
    # must enter through make_status_server's strict LAN validation.
    nonce_lock = threading.Lock()
    providers = {path: provider for path, provider in (report_providers or {}).items() if path in REPORT_PATHS}
    paths = {STATUS_PATH, *providers}
    if catalog_provider is not None:
        paths.add(CATALOG_PATH)
    cache_locks = {path: threading.Lock() for path in paths}
    nonces: dict[str, float] = {}
    cached: dict[str, tuple[float, bytes]] = {}

    class StatusHandler(BaseHTTPRequestHandler):
        timeout = 3

        def log_message(self, format, *args):
            return

        def _reply(self, code, body=b"", signature=None):
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            if signature:
                self.send_header(MAC_HEADER, signature)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_POST(self):
            self._reply(405)

        do_HEAD = do_POST
        do_PUT = do_POST
        do_DELETE = do_POST
        do_PATCH = do_POST
        do_OPTIONS = do_POST

        def do_GET(self):
            path = self.path
            if path not in paths:
                self._reply(404)
                return
            if ("Transfer-Encoding" in self.headers
                    or any(v != "0" for v in self.headers.get_all("Content-Length", []))):
                self._reply(400)
                return
            nonce = _one_header(self.headers, NONCE_HEADER)
            stamp = _one_header(self.headers, TIME_HEADER)
            mac = _one_header(self.headers, MAC_HEADER)
            if (not re.fullmatch(r"[0-9a-f]{64}", nonce)
                    or not re.fullmatch(r"[0-9]{1,11}", stamp)
                    or not re.fullmatch(r"[0-9a-f]{64}", mac)
                    or abs(time.time() - int(stamp)) > MAX_SKEW
                    or not hmac.compare_digest(mac, _mac(key, path, nonce, stamp))):
                self._reply(401)
                return
            with nonce_lock:
                if nonce in nonces and nonces[nonce] < time.monotonic():
                    del nonces[nonce]
                if nonce in nonces:
                    self._reply(401)
                    return
                if len(nonces) >= 4096:
                    now = time.monotonic()
                    for old, expiry in list(nonces.items()):
                        if expiry < now:
                            del nonces[old]
                    if len(nonces) >= 4096:
                        self._reply(503)
                        return
                nonces[nonce] = time.monotonic() + 2 * MAX_SKEW + 1
            # Slow catalog refresh must not hold up independent status polling.
            with cache_locks[path]:
                saved = cached.get(path)
                max_age = 0.5 if path == EXPERT_ACTIVITY_PATH else 1.0 if path == STATUS_PATH else 5.0
                if saved is None or time.monotonic() - saved[0] > max_age:
                    try:
                        if path == STATUS_PATH:
                            ram, gpus = telemetry()
                            row = {"service": "basalama-status", "name": name,
                                   "stage_backend": "monitor", "executes_layers": False,
                                   "online": True, "ram": ram, "gpus": gpus}
                            if residency_provider is not None:
                                try:
                                    row["residency"] = residency_provider()
                                except Exception:
                                    pass
                        elif path == CATALOG_PATH:
                            row = {"service": "basalama-status", "models": _public_models(catalog_provider())}
                        else:
                            row = {"service": "basalama-status", "report": providers[path]()}
                        body = json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                    except Exception:
                        self._reply(503)
                        return
                    if len(body) > MAX_BODY and path == STATUS_PATH and isinstance(row.get("residency"), dict):
                        # Leave full expert samples available through the dedicated report.
                        res = row["residency"]
                        row["residency"] = {**res, "processes": [
                            {key: value for key, value in process.items() if key != "placement"}
                            for process in res.get("processes", [])
                        ]}
                        body = json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                    if len(body) > (MAX_REPORT_BODY if path in REPORT_PATHS else MAX_BODY):
                        self._reply(503)
                        return
                    saved = cached[path] = (time.monotonic(), body)
                raw = saved[1]
            self._reply(200, raw, _mac(key, path, nonce, stamp, body=raw))

    return _StatusServer((host, port), StatusHandler, allowed_host)


def make_status_server(name: str | None, host: str, port: int, allow_host: str, key: bytes,
                       catalog_provider=None, residency_provider=None, report_providers=None) -> _StatusServer:
    host = private_host(host)
    if isinstance(allow_host, str) and "," in allow_host:
        parts = [p.strip() for p in allow_host.split(",") if p.strip()]
        if not parts:
            raise ValueError("사설 LAN의 숫자 IPv4 주소만 사용할 수 있습니다.")
        allowed_host = tuple(private_host(p) for p in parts)
    else:
        allowed_host = private_host(allow_host)
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port: 1~65535 범위의 정수가 필요합니다.")
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError(f"{STATUS_KEY}: 32바이트 키가 필요합니다.")
    name = name or socket.gethostname()
    if len(name) > 100 or any(ord(ch) < 32 for ch in name):
        raise ValueError("잘못된 PC 이름입니다.")
    return _make_server(host, port, allowed_host, key, name,
                        catalog_provider=catalog_provider, residency_provider=residency_provider,
                        report_providers=report_providers)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=19542)
    parser.add_argument("--allow-host", required=True)
    parser.add_argument("--name")
    args = parser.parse_args(argv)
    try:
        server = make_status_server(args.name, args.host, args.port, args.allow_host,
                                    status_key(os.environ.get(STATUS_KEY)))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    with server:
        print(f"basalama-status listening on http://{args.host}:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
