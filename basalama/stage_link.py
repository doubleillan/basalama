"""Model-free checks on a configured native stage link. No model or runtime imports."""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass, field
import ipaddress
import json
import os
from pathlib import Path
import secrets

from . import native_stage as wire


_LAN = tuple(map(ipaddress.IPv4Network, ("10.0.0.0/8", "100.64.0.0/10", "172.16.0.0/12", "192.168.0.0/16")))


def private_host(value):
    if isinstance(value, str):
        try:
            ip = ipaddress.IPv4Address(value)
        except ValueError:
            pass
        else:
            if any(ip in subnet for subnet in _LAN):
                return str(ip)
    raise ValueError("사설 LAN의 숫자 IPv4 주소만 사용할 수 있습니다.")


def read_settings(path):
    with path.open("rb") as stream:
        raw = stream.read(4097)
    if len(raw) > 4096:
        raise ValueError("분산 실행 설정 파일이 너무 큽니다.")
    return json.loads(raw.decode("utf-8-sig"))


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int
    key: bytes = field(repr=False)

    def __post_init__(self):
        private_host(self.host)
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("port: 1~65535 범위의 정수가 필요합니다.")
        if not isinstance(self.key, bytes) or not 32 <= len(self.key) <= 128 or self.key.decode().strip().encode() != self.key:
            raise ValueError("유효한 BASALAMA_STAGE_KEY가 필요합니다 (32~128 바이트).")

    @property
    def address(self):
        return self.host, self.port


def local_tailscale_ip() -> str | None:
    """Return this machine's active Tailscale CGNAT IPv4 (100.64.0.0/10), if any."""
    import socket
    cgnat = ipaddress.IPv4Network("100.64.0.0/10")
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            try:
                addr = ipaddress.IPv4Address(ip)
            except ValueError:
                continue
            if addr in cgnat:
                return ip
    except OSError:
        pass
    return None


def choose_reachable_host(primary_host: str, fallback_host: str | None, port: int, timeout: float = 0.6) -> str:
    """Prefer primary_host (e.g. shared LAN/hotspot) when reachable; otherwise fall back (e.g. Tailscale)."""
    if not fallback_host or fallback_host == primary_host:
        return primary_host
    import socket
    try:
        with socket.create_connection((primary_host, int(port)), timeout=timeout):
            return primary_host
    except OSError:
        return fallback_host


def probe(endpoint: Endpoint):
    """A fresh signed exchange, without reserving a session or disclosing model identity."""
    nonce = secrets.token_hex(32)
    request = {"op": "hello", "protocol": wire.LINK_PROTOCOL, "challenge": nonce}
    with closing(wire.Peer(endpoint.address, endpoint.key, timeout=5)) as peer:
        def result(status, *, authenticated=False, compatible=False, loaded=None):
            return dict(status=status, connected=peer.connected_once, authenticated=authenticated,
                        compatible=compatible, model_ready=loaded, executed_layers=False)

        try:
            row = peer.call(request)
        except wire.StageError as exc:
            cause = exc.__cause__
            if isinstance(cause, wire._PeerAuthError):
                return result("authentication_failed")
            if isinstance(cause, (TimeoutError, wire._PeerFrameTimeout)):
                return result("timeout")
            if isinstance(cause, (wire._PeerFrameError, ValueError)):
                return result("invalid_reply")
            # A server rejecting a bad MAC closes silently. EOF alone cannot prove why.
            return result("authentication_unconfirmed" if peer.connected_once else "connection_failed")

        if row.get("challenge") != nonce:
            return result("unsupported_probe" if "error" in row else "invalid_reply")
        version = row.get("protocol")
        if type(version) is not int:
            return result("invalid_reply", authenticated=True)
        if version != wire.LINK_PROTOCOL:
            return result("version_mismatch", authenticated=True)
        if row.keys() != {"protocol", "challenge", "model_ready"} or type(row["model_ready"]) is not bool:
            return result("invalid_reply", authenticated=True)
        return result("connected" if row["model_ready"] else "model_not_ready",
                      authenticated=True, compatible=True, loaded=row["model_ready"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("worker", "probe"))
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    row = read_settings(args.config)
    fields = {"host", "port"}
    if args.role == "worker":
        fields.add("front_host")
    if not isinstance(row, dict) or row.keys() != fields:
        parser.error("Expected only " + ", ".join(sorted(fields)))
    endpoint = Endpoint(row["host"], row["port"], os.environ.get("BASALAMA_STAGE_KEY", "").encode())
    if args.role == "probe":
        state = probe(endpoint)
        print(json.dumps(state), flush=True)
        return 0 if state["compatible"] else 1

    with wire.WorkerServer(endpoint.address, None, endpoint.key, timeout=5,
                           allowed_host=private_host(row["front_host"])) as server:
        print(json.dumps({"status": "listening", "model_ready": False}), flush=True)
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
