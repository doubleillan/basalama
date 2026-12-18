"""A private rear worker owned by the Basalama app, not by a separate console."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import RLock, Thread
import os

from .manager_native_split import NativeSplitSettings
from .native_stage import WorkerLink, WorkerServer
from .stage_link import private_host, read_settings
from .stage_worker import prepare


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
    if type(preload) is not bool:
        raise ValueError("load_model_on_start must be a boolean")
    settings = NativeSplitSettings.parse(row, key)
    if preload and not settings.model:
        raise ValueError("An explicitly configured local model is required")
    if settings.host == allowed:
        raise ValueError("The allowed front must be a different PC")
    return settings, allowed, preload


class ManagedLink(WorkerLink):
    """Detach and finish any pending frame before closing its native child."""
    def __init__(self):
        super().__init__()
        self.lock = RLock()

    def replace(self, adapter):
        with self.lock:
            self.adapter = adapter

    def handle(self, request):
        with self.lock:
            return super().handle(request)


class ManagedWorker:
    def __init__(self, session, settings, allowed, preload):
        self.session, self.settings, self.allowed, self.preload = session, settings, allowed, preload
        self.link = ManagedLink()
        self.phase = "configured"

    def status(self):
        return {"phase": self.phase, "model_ready": self.phase == "ready" and
                self.link.adapter is not None and self.link.adapter.model_ready()}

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
                with ExitStack() as engine:
                    if self.preload:
                        self.phase = "loading"
                        try:
                            config, catalog = engine.enter_context(self.session.reserve_idle_engine())
                            adapter = engine.enter_context(prepare(config, self.settings, catalog))
                        except Exception:
                            engine.close()
                            self.phase = "model_failed"
                            print("Basalama rear model did not prepare; authenticated link kept available.", flush=True)
                        else:
                            self.link.replace(adapter)
                            self.phase = "ready"
                    try:
                        yield self
                    finally:
                        self.link.replace(None)
            finally:
                try:
                    server.shutdown()
                    thread.join()
                finally:
                    self.phase = "stopped"
