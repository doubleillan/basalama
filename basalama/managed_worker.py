"""A private rear worker owned by the Basalama app, not by a separate console."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Event, RLock, Thread
import os
import time

from .manager_native_split import NativeSplitSettings
from .native_stage import WorkerLink, WorkerServer, require
from .stage_link import private_host, read_settings
from .stage_worker import prepare


_BUSY_RETRY_SECONDS = 5.0


def configured_key(local_dir):
    # Local-only, separate from the telemetry key. Never include it in status.
    if "BASALAMA_STAGE_KEY" in os.environ:
        return os.environ["BASALAMA_STAGE_KEY"]
    path = local_dir / "native_stage.key"
    if path.is_file():
        with path.open("rb") as stream:
            raw = stream.read(131)
        key = raw.rstrip(b"\r\n")
        if len(raw) > 130 or not 32 <= len(key) <= 128:
            raise ValueError("Invalid native stage key file")
        return key.decode("utf-8")
    return ""


def rear_config(path: Path, key: str):
    row = read_settings(path)
    if not isinstance(row, dict) or "front_host" not in row:
        raise ValueError("A rear worker requires an allowed front IPv4 address")
    row = dict(row)
    allowed = private_host(row.pop("front_host"))
    preload = row.pop("load_model_on_start", False)
    allow_prepare = row.pop("allow_prepare", False)
    if type(preload) is not bool or type(allow_prepare) is not bool:
        raise ValueError("Worker startup policies must be booleans")
    settings = NativeSplitSettings.parse(row, key)
    if (preload or allow_prepare) and not settings.model:
        raise ValueError("An explicitly configured local model is required")
    if settings.host == allowed:
        raise ValueError("The allowed front must be a different PC")
    return settings, allowed, preload, allow_prepare


class ManagedLink(WorkerLink):
    """Detach and finish any pending frame before closing its native child."""
    def __init__(self, prepare_request):
        super().__init__()
        self.lock = RLock()
        self.prepare_request = prepare_request

    def replace(self, adapter):
        with self.lock:
            self.adapter = adapter

    def handle(self, request):
        if request.get("op") == "prepare":
            return self.prepare_request(request)
        with self.lock:
            return super().handle(request)


class ManagedWorker:
    def __init__(self, session, settings, allowed, preload, allow_prepare=False):
        self.session, self.settings, self.allowed, self.preload = session, settings, allowed, preload
        self.allow_prepare = allow_prepare
        self.guard = RLock()
        self.stop = Event()
        self.prepared = Event()
        self.loader = None
        self.retry_at = 0.0
        self.link = ManagedLink(self._prepare_request)
        self.phase = "configured"

    def status(self):
        adapter = self.link.adapter
        return {"phase": self.phase, "model_ready": self.phase == "ready" and
                adapter is not None and adapter.model_ready()}

    def _prepare_request(self, request):
        require(self.allow_prepare, "remote preparation is disabled")
        s = self.settings
        fields = {"op", "model", "cut", "context"}
        if s.kv_cache != "fp16":
            fields.add("kv_cache")
        require(request.keys() == fields
                and request["model"] == s.model
                and type(request["cut"]) is int and request["cut"] == s.cut
                and type(request["context"]) is int and request["context"] == s.context
                and request.get("kv_cache", "fp16") == s.kv_cache,
                "model or topology mismatch")
        self._schedule()
        return {"status": self.phase}

    def _schedule(self):
        with self.guard:
            if self.stop.is_set() or (self.loader is not None and self.loader.is_alive()):
                return
            if self.phase == "worker_busy":
                if time.monotonic() < self.retry_at:
                    return
            elif self.phase != "listening":
                return
            self.phase = "loading"
            self.prepared.clear()
            self.loader = Thread(target=self._load, name="basalama-native-rear", daemon=True)
            self.loader.start()

    def _load(self):
        try:
            with ExitStack() as engine:
                try:
                    config, catalog = engine.enter_context(self.session.reserve_idle_engine())
                except RuntimeError:
                    # The local engine is in use. Do not queue or repeat a remote
                    # request; an explicit new request can retry after a cooldown.
                    with self.guard:
                        self.retry_at = time.monotonic() + _BUSY_RETRY_SECONDS
                        self.phase = "worker_busy"
                    return
                adapter = engine.enter_context(prepare(config, self.settings, catalog))
                self.link.replace(adapter)
                self.phase = "ready"
                self.prepared.set()
                try:
                    self.stop.wait()
                finally:
                    self.link.replace(None)
        except Exception:
            self.phase = "model_failed"
            print("Basalama rear model did not prepare; authenticated link kept available.", flush=True)
        finally:
            self.prepared.set()

    @contextmanager
    def run(self):
        self.phase = "starting"
        with WorkerServer((self.settings.host, self.settings.port), None, self.settings.key,
                          allowed_host=self.allowed) as server:
            server.worker = self.link
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            thread.start()
            self.phase = "listening"
            try:
                if self.preload:
                    self._schedule()
                    self.prepared.wait()
                yield self
            finally:
                try:
                    with self.guard:
                        self.stop.set()
                        loader = self.loader
                    server.shutdown()
                    thread.join()
                    if loader is not None:
                        loader.join()
                finally:
                    self.phase = "stopped"
