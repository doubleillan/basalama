"""A private rear worker owned by the Basalama app, not by a separate console."""
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Condition, Event, RLock, Thread
import os
import time

from .expert_activity import stage_activity
from .manager_native_split import NativeSplitSettings, deepseek_pin
from .native_stage import WorkerLink, WorkerServer, require
from .stage_link import private_host, read_settings
from . import stage_model
from .stage_worker import prepare


_BUSY_RETRY_SECONDS = 5.0
_REAR_HEALTH_POLL_SECONDS = 1.0


def _terminal_adapter_failure(adapter):
    # A poisoned request might still be cleared by RESET. A dead pipe,
    # exited child or failed RESET is terminal and must release the engine.
    if getattr(adapter, "recovery_failed", False):
        return True
    native = getattr(adapter, "native", None)
    return native is not None and (native.broken or native.process.poll() is not None)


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
    raw_front = row.pop("front_host")
    if isinstance(raw_front, str) and "," in raw_front:
        parts = [p.strip() for p in raw_front.split(",") if p.strip()]
        if not parts:
            raise ValueError("A rear worker requires an allowed front IPv4 address")
        allowed = tuple(private_host(p) for p in parts)
    else:
        allowed = private_host(raw_front)
    preload = row.pop("load_model_on_start", False)
    allow_prepare = row.pop("allow_prepare", True)
    if type(preload) is not bool or type(allow_prepare) is not bool:
        raise ValueError("Worker startup policies must be booleans")
    settings = NativeSplitSettings.parse(row, key)
    if preload and not settings.model:
        raise ValueError("An explicitly configured local model is required")
    allowed_set = set(allowed) if isinstance(allowed, tuple) else {allowed}
    if settings.host in allowed_set:
        raise ValueError("The allowed front must be a different PC")
    return settings, allowed, preload, allow_prepare


class ManagedLink(WorkerLink):
    """Detach and finish any pending frame before closing its native child."""
    def __init__(self, prepare_request, unload_request=None, pin_request=None):
        super().__init__()
        self.lock = RLock()
        self._cond = Condition(self.lock)
        self._inflight = 0
        self._replacing = False
        self.prepare_request = prepare_request
        self.unload_request = unload_request
        self.pin_request = pin_request

    def replace(self, adapter):
        with self._cond:
            self._replacing = True
            old = self.adapter
            if old is not None and hasattr(old, "abort_waiting_placements"):
                old.abort_waiting_placements()
            while self._inflight > 0:
                self._cond.wait(timeout=0.05)
            try:
                self.adapter = adapter
            finally:
                self._replacing = False
                self._cond.notify_all()

    def handle(self, request):
        if request.get("op") == "deepseek_pin" and self.pin_request is not None:
            return self.pin_request(request)
        if request.get("op") == "prepare":
            return self.prepare_request(request)
        if request.get("op") == "unload" and self.unload_request is not None:
            return self.unload_request(request)
        with self._cond:
            while self._replacing:
                self._cond.wait(timeout=0.05)
            self._inflight += 1
        try:
            return super().handle(request)
        finally:
            with self._cond:
                self._inflight -= 1
                if self._inflight == 0:
                    self._cond.notify_all()


class ManagedWorker:
    def __init__(self, session, settings, allowed, preload, allow_prepare=False):
        self.session, self.settings, self.allowed, self.preload = session, settings, allowed, preload
        self.allow_prepare = allow_prepare
        self.guard = RLock()
        self.stop = Event()
        self.wake = Event()
        self.prepared = Event()
        self.loader = None
        self.active_settings = settings if settings.model else None
        self.pending_settings = None
        self.retry_at = 0.0
        self._running = False
        self._pin_lock = RLock()
        self._verified_rear = None
        self.link = ManagedLink(self._prepare_request, self._unload_request, self._pin_request)
        self.phase = "configured"

    def status(self):
        adapter = self.link.adapter
        return {"phase": self.phase, "model_ready": self.phase == "ready" and
                adapter is not None and adapter.model_ready()}

    def _ready_native(self):
        with self.guard:
            adapter, settings = self.link.adapter, self.active_settings
            if self.phase != "ready" or adapter is None or settings is None or not adapter.model_ready():
                return None, None
            return getattr(adapter, "native", None), settings

    def expert_activity(self):
        native, settings = self._ready_native()
        return stage_activity(native, settings.model) if native is not None else {}

    def expert_rank_source(self, pid=None):
        from .residency import process_rank_source
        native, _ = self._ready_native()
        if native is None or (pid is not None and native.process.pid != pid):
            return None, ()
        return process_rank_source(native.process, native.segments)

    def residency_snapshot(self):
        """Return the live rear process's measured working set and GPU use."""
        from .engine_session import BasalamaEngineSession
        from .stage_model import split_kv_cache
        procs = []
        native, settings = self._ready_native()
        if native is not None and native.process.poll() is None:
            ram_b, gpu_b = BasalamaEngineSession._proc_mem_bytes(native.process.pid)
            kv_k, kv_v = split_kv_cache(settings.kv_cache)
            seg_label = ", ".join(f"{a}–{b - 1}층" for a, b in native.segments)
            procs.append({
                "pid": native.process.pid,
                "role": "back",
                "name": f"Basalt 후단 작업기 · {settings.model} ({seg_label})",
                "gpu_bytes": gpu_b,
                "ram_bytes": ram_b,
                "components": [{
                    "kind": "layers",
                    "name": f"{settings.model} · {seg_label}",
                    "model": settings.model,
                    "context": settings.context,
                    "cache_k": kv_k,
                    "cache_v": kv_v or kv_k,
                    "actual_locations": [tier for tier, size in (("VRAM", gpu_b), ("RAM", ram_b)) if size],
                    "gpu_bytes": gpu_b,
                    "ram_bytes": ram_b,
                    "allocation_source": "process-telemetry",
                }],
            })
        host_ram, host_gpu = BasalamaEngineSession._proc_mem_bytes(os.getpid())
        return {
            "schema": "illama.residency.v1",
            "state": "ready",
            "sampled_at": time.time(),
            "host_process": {
                "pid": os.getpid(),
                "name": "basalama 작업기",
                "ram_bytes": host_ram,
                "gpu_bytes": host_gpu,
            },
            "processes": procs,
        }

    @staticmethod
    def _topology(s):
        return None if s is None or not s.model else (
            s.model, s.cut, s.context, s.kv_cache, s.segments, getattr(s, "stage_pair", None),
            bool(getattr(s, "expert_prediction", False)),
            str(getattr(s, "expert_profile", "") or ""),
            str(getattr(s, "mtp_path", "") or ""),
        )

    def _adapter_owned(self, adapter):
        if adapter is None or getattr(adapter, "owner", None) is None:
            return False
        until = getattr(adapter, "lease_until", None)
        clock = getattr(adapter, "clock", time.monotonic)
        return until is None or clock() < until

    def _unload_request(self, request):
        require(self.allow_prepare, "remote preparation is disabled")
        require(request.keys() == {"op"}, "invalid unload request")
        with self.guard:
            if self._adapter_owned(self.link.adapter):
                return {"status": "worker_busy"}
            self.pending_settings = None
            self.active_settings = None
            self.prepared.clear()
            loader = self.loader
            if loader is not None and loader.is_alive():
                self.wake.set()
            elif not self.stop.is_set():
                self.phase = "listening"
        if loader is not None and loader.is_alive():
            loader.join(timeout=20)
        with self.guard:
            if self.link.adapter is None and not self.stop.is_set() and self.active_settings is None:
                self.phase = "listening"
        return {"status": "unloaded"}

    def _pin_request(self, request):
        # Only a dynamic, prepare-enabled worker may attest a local catalog ID.
        # Keep disk I/O off the session/adapter locks. No remote paths are accepted.
        from .deepseek_handoff import STAGE_CUTS
        require(self.allow_prepare and self.settings.model is None, "remote preparation is disabled")
        model, cut = request.get("model"), request.get("cut")
        require(request.keys() == {"op", "model", "cut"} and isinstance(model, str)
                and bool(model.strip()) and len(model) <= 256 and type(cut) is int and cut in STAGE_CUTS,
                "model or topology mismatch")
        with self._pin_lock:
            with self.guard:
                require(not self.stop.is_set() and not self._adapter_owned(self.link.adapter), "worker busy")
            try:
                digest = deepseek_pin(self.session.catalog, model, cut, rear=True)
            except (KeyError, OSError, TypeError, ValueError, RuntimeError):
                return {"error": "DeepSeek local source unavailable"}
            with self.guard:
                require(not self.stop.is_set(), "worker busy")
                self._verified_rear = (model, cut, digest)
            return {"pin": digest}

    def _prepare_request(self, request):
        require(self.allow_prepare, "remote preparation is disabled")
        s = self.settings
        if s.model:
            fields = {"op", "model", "cut", "context"}
            if s.kv_cache != "fp16":
                fields.add("kv_cache")
            require(request.keys() == fields
                    and request["model"] == s.model
                    and type(request["cut"]) is int and request["cut"] == s.cut
                    and type(request["context"]) is int and request["context"] == s.context
                    and request.get("kv_cache", "fp16") == s.kv_cache,
                    "model or topology mismatch")
            target = s
        else:
            allowed_keys = {"op", "model", "cut", "context", "kv_cache", "segments", "expert_prediction", "expert_rank", "mtp_module", "stage_pair"}
            require({"op", "model", "context"} <= request.keys() <= allowed_keys,
                    "model or topology mismatch")
            model = request["model"]
            context = request["context"]
            kv = request.get("kv_cache", "fp16")
            exp_pred = bool(request.get("expert_prediction") is True)
            req_rank = request.get("expert_rank")
            req_mtp = request.get("mtp_module")
            rank_path = None
            mtp_path = None
            raw_segs = request.get("segments")
            segments = None
            if raw_segs is not None:
                require(isinstance(raw_segs, list) and 1 <= len(raw_segs) <= 64, "model or topology mismatch")
                parsed = []
                prev = 0
                for item in raw_segs:
                    require(isinstance(item, list) and len(item) == 2
                            and type(item[0]) is int and type(item[1]) is int
                            and prev <= item[0] < item[1] <= 1024 and item[0] != 1,
                            "model or topology mismatch")
                    parsed.append((item[0], item[1]))
                    prev = item[1]
                segments = tuple(parsed)
                cut = request.get("cut", segments[0][0] if segments[0][0] >= 2 else segments[0][1])
                require(type(cut) is int and 2 <= cut <= 1023, "model or topology mismatch")
            else:
                require("cut" in request, "model or topology mismatch")
                cut = request["cut"]
                minimum = 1 if "stage_pair" in request else 2
                require(type(cut) is int and minimum <= cut <= 1023, "model or topology mismatch")
            require(isinstance(model, str) and bool(model.strip()) and len(model) <= 256
                    and type(context) is int and 64 <= context <= 1048576
                    and kv in stage_model.ALL_KV_MODES,
                    "model or topology mismatch")
            pair = None
            if "stage_pair" in request:
                pins = request["stage_pair"]
                require(isinstance(pins, list) and len(pins) == 2 and all(map(stage_model.is_stage_digest, pins))
                        and kv == "fp16" and context >= 1024 and segments is None and not exp_pred and not req_mtp,
                        "model or topology mismatch")
                with self.guard:
                    require(self._verified_rear == (model, cut, pins[1]), "model or topology mismatch")
                pair = tuple(pins)
            require(req_rank is None or isinstance(req_rank, str), "invalid expert rank")
            if req_rank not in (None, "", "auto", "none"):
                from . import modules
                from .catalog import ModelCatalog
                from .split_rank import resolve

                catalog = ModelCatalog(self.session.config)
                catalog.refresh()
                local_model = catalog.get(model)
                require(local_model is not None, "unknown local model")
                # Legacy coordinators send a file label. Require a unique inventory match.
                matches = [row["id"] for row in modules.library(catalog).get("rank", [])
                           if req_rank in (row["id"], row["label"])]
                require(len(matches) == 1, "missing or ambiguous worker expert rank")
                rank_path = resolve(catalog, local_model, matches[0])
            require(req_mtp is None or isinstance(req_mtp, str), "invalid mtp module")
            if req_mtp not in (None, "", "auto", "none"):
                from . import modules
                from .catalog import ModelCatalog
                from .gguf_meta import read_gguf_header

                catalog = ModelCatalog(self.session.config)
                catalog.refresh()
                mtp_rows = modules.library(catalog).get("mtp", [])
                chosen = None
                for row in mtp_rows:
                    p = Path(str(row.get("path") or ""))
                    if req_mtp in (row.get("id"), row.get("label"), p.name, p.stem):
                        chosen = p
                        break
                require(chosen is not None and chosen.is_file(), "requested mtp module not found")
                head = read_gguf_header(str(chosen)) or {}
                is_q2 = head.get("arch") == "qwen4exp-mtp" and head.get("mtp_expert_format") == "q2_0"
                is_gguf_nextn = head.get("arch") == "qwen4exp" and int(head.get("mtp") or 0) >= 1
                require(is_q2 or is_gguf_nextn, "unsupported mtp module")
                mtp_path = chosen
            target = replace(s, model=model, cut=cut, context=context,
                             kv_cache=stage_model.parse_kv_cache(kv), segments=segments,
                             stage_pair=pair, auto_stage_pair=pair is not None,
                             expert_prediction=exp_pred, expert_profile=rank_path, mtp_path=mtp_path)
        switched = self._schedule(target)
        if switched == "worker_busy":
            return {"status": "worker_busy"}
        phase, adapter = self.phase, self.link.adapter
        if phase == "ready" and (adapter is None or _terminal_adapter_failure(adapter)):
            # Never promise a dead adapter is ready while its loader unwinds.
            return {"status": "model_failed"}
        return {"status": phase}

    def _schedule(self, target=None):
        with self.guard:
            if self.stop.is_set():
                return None
            target = target or self.settings
            if not target.model:
                return None
            if self.loader is not None and self.loader.is_alive():
                if self.settings.model is None and self._topology(target) != self._topology(self.active_settings):
                    if self.phase == "ready":
                        if self._adapter_owned(self.link.adapter):
                            return "worker_busy"
                        self.pending_settings = target
                        self.phase = "loading"
                        self.prepared.clear()
                        self.wake.set()
                return None
            if self.phase == "worker_busy":
                if time.monotonic() < self.retry_at:
                    return None
            elif self.phase == "model_failed":
                if self.settings.model is not None or self._topology(target) == self._topology(self.active_settings):
                    return None
            elif self.phase != "listening":
                return None
            self.active_settings = target
            self.pending_settings = None
            self.phase = "loading"
            self.prepared.clear()
            self.wake.clear()
            self.loader = Thread(target=self._load, name="basalama-native-rear", daemon=True)
            try:
                self.loader.start()
            except RuntimeError as exc:
                self.loader = None
                self._record_failure(exc)
                self.prepared.set()
            return None

    def _record_failure(self, exc=None):
        with self.guard:
            if self.stop.is_set():
                return
            self.phase = "model_failed"
        detail = f" ({type(exc).__name__})" if exc is not None else ""
        print(f"Basalama rear model failed{detail}; authenticated link kept available.", flush=True)

    def _load(self):
        try:
            while not self.stop.is_set():
                with self.guard:
                    target = self.active_settings
                    self.wake.clear()
                if target is None or not target.model:
                    return
                with ExitStack() as engine:
                    try:
                        if hasattr(self.session, "unload_solo_if_idle"):
                            self.session.unload_solo_if_idle()
                        config, catalog = engine.enter_context(self.session.reserve_idle_engine())
                    except RuntimeError:
                        # The local engine is in use. Do not queue or repeat a remote
                        # request; an explicit new request can retry after a cooldown.
                        with self.guard:
                            if not self.stop.is_set():
                                self.retry_at = time.monotonic() + _BUSY_RETRY_SECONDS
                                self.phase = "worker_busy"
                        return
                    if self.stop.is_set():
                        return
                    adapter = engine.enter_context(prepare(config, target, catalog))
                    with self.guard:
                        # Shutdown may have won while this adapter was loading.
                        if self.stop.is_set():
                            return
                        self.link.replace(adapter)
                        self.phase = "ready"
                        self.prepared.set()
                    try:
                        # Poll from the loader thread, not from successful token
                        # dispatch. Do not detach on a recoverable poisoned request.
                        while not self.wake.wait(_REAR_HEALTH_POLL_SECONDS):
                            if self.stop.is_set():
                                break
                            if _terminal_adapter_failure(adapter):
                                raise RuntimeError("Rear adapter cannot recover")
                    finally:
                        # replace() waits for a current frame to finish before the
                        # native context exits and the engine lock is released.
                        self.link.replace(None)
                with self.guard:
                    if self.stop.is_set() or self.pending_settings is None:
                        return
                    self.active_settings = self.pending_settings
                    self.pending_settings = None
                    self.phase = "loading"
                    self.prepared.clear()
        except Exception as exc:
            self._record_failure(exc)
        finally:
            self.prepared.set()

    @contextmanager
    def run(self):
        with self.guard:
            if self._running:
                raise RuntimeError("Rear worker is already running")
            if self.stop.is_set():
                # Server handler threads can outlive shutdown briefly. Never
                # reactivate their callbacks on an old listener instance.
                raise RuntimeError("Stopped rear worker requires a new listener")
            self._running = True
            self.phase = "starting"
        try:
            from .stage_link import local_tailscale_ip
            bind_hosts = [self.settings.host]
            ts_ip = local_tailscale_ip() if (self.settings.host != "127.0.0.1" and self.settings.port != 0) else None
            if ts_ip and ts_ip not in bind_hosts and isinstance(self.allowed, tuple):
                bind_hosts.append(ts_ip)
            servers = []
            threads = []
            with ExitStack() as srv_stack:
                last_err = None
                for bh in bind_hosts:
                    try:
                        srv = srv_stack.enter_context(
                            WorkerServer((bh, self.settings.port), None, self.settings.key, allowed_host=self.allowed)
                        )
                        srv.worker = self.link
                        th = Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
                        th.start()
                        servers.append(srv)
                        threads.append(th)
                    except OSError as exc:
                        last_err = exc
                if not servers and ts_ip and ts_ip not in bind_hosts:
                    srv = srv_stack.enter_context(
                        WorkerServer((ts_ip, self.settings.port), None, self.settings.key, allowed_host=self.allowed)
                    )
                    srv.worker = self.link
                    th = Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
                    th.start()
                    servers.append(srv)
                    threads.append(th)
                if not servers:
                    raise last_err or OSError("Failed to bind rear worker")
                self.phase = "listening"
                try:
                    if self.preload:
                        self._schedule()
                        self.prepared.wait()
                    yield self
                finally:
                    with self.guard:
                        self.stop.set()
                        self.wake.set()
                        loader = self.loader
                    try:
                        for srv in servers:
                            srv.shutdown()
                        for th in threads:
                            th.join()
                    finally:
                        if loader is not None:
                            loader.join()
        finally:
            with self.guard:
                self.phase = "stopped"
                self._running = False
