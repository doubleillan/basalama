"""Key lifecycle and native OpenAI listener addresses for the unified server."""
import hmac
import ipaddress
import os
from pathlib import Path
import re
import secrets
import socket
import sys
import tempfile

TAIL = ipaddress.ip_network("100.64.0.0/10")
LAN = tuple(ipaddress.ip_network(net) for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
KEY = re.compile(r"local-[A-Za-z0-9_-]{43}")


def address_kind(host):
    address = ipaddress.ip_address(host)
    if host == "127.0.0.1":
        return "Local"
    if address in TAIL:
        return "Tailscale"
    if any(address in subnet for subnet in LAN):
        return "LAN"
    return None


def addresses(scope):
    yield "127.0.0.1"
    if scope == "local":
        return
    try:
        hosts = {row[4][0] for row in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET, socket.SOCK_STREAM)}
    except OSError:
        return
    for host in sorted(hosts):
        kind = address_kind(host)
        if kind in ("LAN", "Tailscale") and scope in ("private", kind.lower()):
            yield host


def ensure_key(path, rotate=False):
    """Preserve existing credentials and publish a complete key with owner-only file mode."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    missing = False
    if not rotate:
        try:
            if KEY.fullmatch(path.read_text(encoding="ascii").strip()):
                return
        except FileNotFoundError:
            missing = True
        except UnicodeError:
            pass
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(("local-" + secrets.token_urlsafe(32) + "\n").encode("ascii"))
    fresh = Path(tmp.name)
    try:
        if not missing:
            fresh.replace(path)
        else:
            try:
                if os.name == "nt":
                    fresh.rename(path)
                else:
                    os.link(fresh, path)
            except FileExistsError:
                pass
    finally:
        fresh.unlink(missing_ok=True)


def client_allowed(handler, host):
    """Match the actual listener, including Host, before processing a bearer token."""
    if (handler.headers.get_all("Host", []) != [f"{host}:{handler.server.server_port}"]
            or "Origin" in handler.headers):
        return False
    kind = address_kind(host)
    return kind is not None and address_kind(handler.client_address[0]) == kind


def key_status(handler, host, path, *, prepare_context=False):
    routes = {("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("POST", "/v1/model-settings")}
    if host == "127.0.0.1":
        routes.add(("GET", "/health"))
        if prepare_context:
            routes.add(("POST", "/v1/basalama/prepare-context"))
    if (handler.command, handler.path.partition("?")[0]) not in routes:
        return 404, "Not found"
    if not client_allowed(handler, host):
        return 403, "Use the configured API address from your application server"
    auth = handler.headers.get_all("Authorization", [])
    try:
        key = path.read_text(encoding="ascii").strip()
        if len(auth) == 1 and KEY.fullmatch(key) and hmac.compare_digest(
                auth[0].encode("ascii"), ("Bearer " + key).encode("ascii")):
            return 200, ""
    except (OSError, UnicodeError):
        pass
    return 401, "API key required"


def open_listeners(name, port, scope, factory, *, directory=None, rotate=False):
    directory = directory or Path.home() / "AppData" / "Local" / "LocalLLMAPI"
    path = directory / (name + ".key")
    ensure_key(path, rotate)
    servers = []
    for host in addresses(scope):
        try:
            server = factory(host, port, path)
        except OSError as exc:
            print(f"[{name}] API unavailable on {host}:{port} ({exc.errno})", flush=True)
            continue
        servers.append(server)
    return path, servers


def show_access(name, path, servers):
    for server in servers:
        host, port = server.server_address[:2]
        print(f"[{name}] {address_kind(host)} API  http://{host}:{port}/v1", flush=True)
    # A GUI launcher may tee stdout to a log. Write secrets only to its console.
    terminal = getattr(sys.stdout, "console", sys.stdout)
    if terminal is not None and terminal.isatty():
        print(f"[{name}] API key  " + path.read_text(encoding="ascii").strip(), file=terminal, flush=True)
    else:
        print(f"[{name}] API key hidden (output redirected). Key file: {path}", flush=True)
