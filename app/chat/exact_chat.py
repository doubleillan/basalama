"""Local browser boundary for native Chat controls."""

import re

TAB_HEADER = "X-Basalama-Exact-Tab"
_TAB = re.compile(r"[0-9a-f]{64}\Z")
_HANDLE = re.compile(r"[A-Za-z0-9_-]{43}\Z")
_ID = re.compile(r"[A-Za-z0-9_-]{1,160}\Z")
_FIELDS = frozenset(("chat_id", "generation_id", "request_id", "model"))
EXACT_CHAT_PATHS = frozenset(("/api/chat/exact-status", "/api/chat/exact-continue"))
LIVE_CHAT_PATHS = frozenset(("/api/chat/live-input-status", "/api/chat/live-input"))


def exact_browser_owner(handler):
    """A random, per-document principal, never persisted on either side."""
    host = handler.headers.get("Host")
    port = handler.server.server_port
    address = handler.client_address[0]
    owner = handler.headers.get(TAB_HEADER, "")
    content_type = handler.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
    if (handler.command == "POST" and address in ("127.0.0.1", "::1")
            and host in {f"localhost:{port}", f"127.0.0.1:{port}", f"[::1]:{port}"}
            and handler.headers.get("Origin") == f"http://{host}"
            and content_type == "application/json" and _TAB.fullmatch(owner)):
        return owner
    return None


def valid_selector(data, consume):
    if not isinstance(data, dict) or data.keys() != (_FIELDS | ({"handle"} if consume else set())):
        return False
    model = data["model"]
    return (isinstance(model, str) and 7 < len(model) <= 512 and model.startswith("illama/")
            and all(isinstance(data[k], str) and _ID.fullmatch(data[k]) for k in _FIELDS - {"model"})
            and (not consume or isinstance(data["handle"], str) and _HANDLE.fullmatch(data["handle"])))


def valid_live_selector(data, submit):
    fields = _FIELDS | ({"input_id", "text"} if submit else set())
    if not isinstance(data, dict) or data.keys() != fields or not valid_selector({k:data[k] for k in _FIELDS}, False):
        return False
    if not submit:
        return True
    ident, value = data["input_id"], data["text"]
    return (isinstance(ident, str) and re.fullmatch(r"[0-9a-f]{32}", ident)
            and isinstance(value, str) and bool(value.strip()) and len(value.encode("utf-8")) <= 4096)
