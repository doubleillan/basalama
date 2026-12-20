"""Labels for native RAM snapshots. The engine alone matches and restores token prefixes."""
import re
import secrets
import time

_KEY = re.compile(r"[A-Za-z0-9_-]{1,128}")


def drops(value):
    if type(value) is not list or len(value) > 256 or any(
            type(k) is not str or not _KEY.fullmatch(k) for k in value):
        raise ValueError("Invalid cache IDs")
    return value


def specification(value):
    if type(value) is not dict:
        raise ValueError("Expected a cache object")
    key = drops([value.get("id")])[0]
    limit = value.get("limit_bytes", 0)
    if type(limit) is not int or not 0 <= limit < 2**63 or type(value.get("enabled", True)) is not bool:
        raise ValueError("Invalid cache budget or enabled flag")
    if value.get("storage", "ram") != "ram":
        raise ValueError("Named snapshots currently require RAM")
    return dict(id=key, limit=limit or 1024**3, enabled=value.get("enabled", True),
                owner=str(value.get("owner", ""))[:160], actor=str(value.get("actor", ""))[:100],
                drops=drops(value.get("drop_ids", [])))


def cache_options(settings):
    args = []
    storage = settings.get("cache-storage")
    if storage not in (None, "ram", "vram"):
        raise ValueError("Invalid cache-storage")
    if "ram-margin" in settings or "ram-margin-gib" in settings:
        margin = settings.get("ram-margin-gib", 2)
        if type(margin) not in (float, int) or not 0.1 <= margin <= 256 or type(settings.get("ram-margin", True)) is not bool:
            raise ValueError("Invalid RAM margin")
        mib = str(round(margin * 1024) if settings.get("ram-margin", True) else 0)
        args += ["--conversation-cache-min-free-mib", mib, "--ram-reserve-mib", mib]
    if "vram-margin" in settings or "vram-margin-gib" in settings:
        margin = settings.get("vram-margin-gib", 1)
        if type(margin) not in (float, int) or not 0.1 <= margin <= 256 or type(settings.get("vram-margin", True)) is not bool:
            raise ValueError("Invalid VRAM margin")
        if settings.get("vram-margin", True):
            args += ["--vram-reserve-mib", str(round(margin * 1024))]
    if storage == "ram":
        budget = settings.get("conversation-cache-mib", 1024)
        if type(budget) is not int or not 1 <= budget <= 1048576:
            raise ValueError("Invalid RAM snapshot budget")
        args += ["--conversation-cache-mib", str(budget)]
    elif storage == "vram":
        args += ["--conversation-cache-mib", "0"]
    return args


class NamedCache:
    def __init__(self):
        self.session = secrets.token_hex(16)
        self.meta = {}

    def exchange(self, engine, command):
        proc = engine._proc
        proc.stdin.write("NCACHE " + command + "\n")
        proc.stdin.flush()
        line = engine._messages.get(timeout=120)
        fields = line.split()
        if len(fields) < 2 or fields[0] != "NCACHE" or fields[1] not in ("0", "1"):
            raise RuntimeError("Unexpected native cache response")
        entries = {}
        for item in fields[2:]:
            key, size, tokens = item.split(":")
            entries[key] = dict(self.meta.get(key, {}), id=key, kind="named", storage="ram",
                                bytes=int(size), tokens=int(tokens), ram_bytes=int(size), vram_bytes=0,
                                model=engine.state.model_id, scope="coordinator_pc")
        self.meta = entries
        return fields[1] == "1"

    def status(self, engine, keys):
        if not self.exchange(engine, "LIST " + " ".join(drops(keys))):
            raise RuntimeError("Native RAM cache unavailable")
        return dict(session=self.session, entries=list(self.meta.values()))

    def begin(self, engine, spec):
        keys = set(spec["drops"])
        if not spec["enabled"]:
            keys.add(spec["id"])
        if spec["actor"] and spec["owner"].startswith("character-chat:"):
            keys.update(k for k, e in self.meta.items() if k != spec["id"] and
                        e.get("actor") == spec["actor"] and e.get("owner") == spec["owner"])
        self.status(engine, sorted(keys))
        return dict(id=spec["id"], session=self.session, drops_applied=True, bytes=0,
                    restored_tokens=0, state="missing" if spec["enabled"] else "disabled")

    def finish(self, engine, spec, receipt):
        if not spec["enabled"]:
            return
        key = spec["id"]
        if not self.exchange(engine, f"SAVE {key} {spec['limit']}") or key not in self.meta:
            receipt.update(state="refused")
            return
        self.meta[key].update(owner=spec["owner"], actor=spec["actor"], updated_at=time.time())
        receipt.update(self.meta[key], state="retained")
