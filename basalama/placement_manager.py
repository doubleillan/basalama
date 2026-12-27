"""Route Manager changes only to the local child or its authenticated native stages."""
from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
import secrets
import time
from .native_stage import Peer, StageError
from .placement_control import current_policy, has_saved_policy, policy, save_policy


def _reply(value, pc):
    if not isinstance(value, dict) or value.get("error"):
        message = value.get("error") if isinstance(value, dict) else "잘못된 응답"
        if message == "invalid session":
            message = "이 PC의 basalama 엔진과 작업기를 업데이트하십시오."
        raise ValueError(f"{pc} · {message}")
    return value


def _remote(pc, endpoint, request):
    host, port, key, pid = endpoint
    if pid is not None and "pid" not in request:
        request = dict(request, pid=pid)
    with closing(Peer((host, port), key, timeout=120)) as peer:
        return _reply(peer.call({"op": "placement", "request": request}), pc)


def bind_split(session, native, plan, peers, *, force=False):
    """Called inside the engine reservation, before any peer acquires a decode lease."""
    saved = getattr(plan, "expert_snapshot", None) or {}
    route = getattr(plan, "route", "")
    actual = set(peers)
    if native is not None:
        actual.add("local")
    if saved and (not isinstance(saved, dict) or set(saved) != actual):
        raise ValueError("저장된 배치의 PC 구성이 현재 실행 구간과 다릅니다.")
    control = getattr(getattr(native, "expert_activity", None), "control", None)
    if not saved and (native is not None and (control is None or not control.ready.is_set())):
        return
    values = current_policy()
    explicit = has_saved_policy()

    def activation(pc):
        return {"action": "activate", "route": route, "layers": saved.get(pc), "force": force,
                "explicit_policy": explicit, "request_id": secrets.token_hex(16), **values}

    endpoints = {}
    undo = []
    try:
        for pc, peer in peers.items():
            if not pc or not hasattr(peer, "address") or not hasattr(peer, "key"):
                if saved:
                    raise ValueError("분산 프리셋의 작업기 연결을 확인하십시오.")
                continue
            peer.timeout = 120
            act_req = activation(pc)
            try:
                result = peer.call({"op": "placement", "request": act_req})
            except (OSError, ValueError, RuntimeError, EOFError, StageError):
                undo.append((pc, peer, {"action": "activation_rollback", "target_request_id": act_req["request_id"],
                                        "request_id": secrets.token_hex(16)}))
                raise
            if not saved and isinstance(result, dict) and result.get("error") == "invalid session":
                # Legacy peers can still serve unmodified presets.
                continue
            reply = _reply(result, pc)
            pid = reply.get("pid")
            if type(pid) is not int:
                raise ValueError(f"{pc} · 작업기 PID를 확인할 수 없습니다.")
            endpoints[pc] = (*peer.address, peer.key, pid)
            # The worker checks its current revision under the same lock as the restore.
            if reply.get("policy_changed") or reply.get("previous") or reply.get("binding_changed"):
                undo.append((pc, peer, {"action": "activation_rollback", "pid": pid,
                                        "target_request_id": act_req["request_id"], "request_id": secrets.token_hex(16)}))
        if native is not None:
            if control is None:
                raise ValueError("현재 엔진에서 전문가 배치를 복원할 수 없습니다.")
            control.execute(native.process, dict(activation("local"), pid=native.process.pid), native.segments)
    except (OSError, ValueError, RuntimeError, EOFError, StageError) as exc:
        failures = []
        for pc, peer, request in reversed(undo):
            try:
                _reply(peer.call({"op": "placement", "request": request}), pc)
            except (OSError, ValueError, RuntimeError, EOFError, StageError) as rb_exc:
                failures.append(f"{pc} ({rb_exc})")
        if failures:
            raise ValueError(f"{exc} · 이전 배치·정책 복원 실패 PC: {', '.join(failures)}") from exc
        raise
    remote = tuple(ep[:3] for ep in endpoints.values())
    if native is None and endpoints and hasattr(session, "set_resident_split"):
        session.set_resident_split(("remote", route), None, ExitStack(), model_id=plan.model, arch=plan.arch,
                                   context=plan.context, kv=plan.kv_cache, remote_peers=remote, route=route,
                                   placement_peers=endpoints)
    elif native is not None:
        with session._lock:
            entry = session._split_resident
            if entry and entry["native"] is native:
                entry.update(route=route, placement_peers=endpoints)
                if len(endpoints) == len(peers):
                    entry["remote_peers"] = remote


@contextmanager
def _reserve(session):
    if not session._gen_lock.acquire(blocking=False):
        raise ValueError("추론 또는 모델 적재가 진행 중입니다. 끝난 뒤 다시 시도하십시오.")
    try:
        yield
    finally:
        session._gen_lock.release()


def _between_steps(call, req):
    # Speculative rows can span a VERIFY/COMMIT pair. Release the transport
    # between attempts so the owner can commit before the next request.
    deadline = time.monotonic() + 5
    while True:
        try:
            return call(req)
        except (ValueError, StageError) as exc:
            if not str(exc).endswith("stage busy") or time.monotonic() >= deadline:
                raise
            time.sleep(.025)


def _targets(controller):
    """Return stable, PID-bound calls for this load. Never accept a host or a key from HTTP."""
    session = controller.session
    calls = {}
    with session._lock:
        proc, activity = session._proc, session._expert_activity
        entry = session._split_resident
        native = (entry or {}).get("native")
        if proc is not None and proc.poll() is None and activity and activity.control.ready.is_set():
            calls["local"] = (proc.pid, lambda req: activity.control.execute(proc, req, binary=False))
        elif native is not None and not native.broken and native.process.poll() is None:
            control = native.expert_activity.control
            if control.ready.is_set():
                calls["local"] = (native.process.pid, lambda req: native.execute_placement(req, native.segments))
        if entry and (native is None or "local" in calls):
            for pc, ep in entry.get("placement_peers", {}).items():
                calls[pc] = (ep[3], lambda req, pc=pc, ep=ep: _remote(pc, ep, req))
    worker = getattr(controller, "native_worker", None)
    if worker is not None and "local" not in calls:
        rear, _ = worker._ready_native()
        if rear is not None and rear.expert_activity.control.ready.is_set():
            calls["local"] = (rear.process.pid, lambda req: _reply(worker.link.handle(
                {"op": "placement", "request": req}), "local"))
    return {pc: (pid, lambda req, fn=fn: _between_steps(fn, req)) for pc, (pid, fn) in calls.items()}


def dispatch(controller, action, body):
    if action == "policy" and not body:
        return {"ok": True, **current_policy()}
    if action != "policy":
        pc = body.get("pc") or "local"
        if not isinstance(pc, str) or type(body.get("pid")) is not int or body["pid"] <= 0:
            raise ValueError("현재 엔진과 PC를 선택하십시오.")
    with controller.session.placement_lock:
        calls = _targets(controller)
        if action != "policy":
            if pc not in calls or body["pid"] != calls[pc][0]:
                raise ValueError("선택한 PC의 엔진이 바뀌었거나 연결되지 않았습니다. 새로고침 후 확인하십시오.")
            return calls[pc][1](dict(body, action=action))
        values = policy({**current_policy(), **body})
        attempts = []
        uncertain_id = None
        try:
            for pc, (pid, call) in calls.items():
                req_id = secrets.token_hex(16)
                attempts.append((pc, pid, call, req_id))
                uncertain_id = req_id
                call({"action": "policy", "pid": pid, "request_id": req_id, **values})
                uncertain_id = None
            save_policy(values)
        except (OSError, RuntimeError, ValueError, EOFError) as exc:
            rollback_errors = []
            for pc, pid, call, target_id in reversed(attempts):
                try:
                    call({"action": "policy_rollback", "pid": pid, "target_request_id": target_id,
                          "request_id": secrets.token_hex(16)})
                except (OSError, RuntimeError, ValueError, EOFError) as rb_exc:
                    note = "응답 유실·복구 미확정: " if target_id == uncertain_id else ""
                    rollback_errors.append(f"{pc} ({note}{rb_exc})")
            if rollback_errors:
                raise ValueError(f"{exc} · 이전 정책 복원 실패: {', '.join(rollback_errors)}") from exc
            raise
        return {"ok": True, "applied_live": bool(attempts), **values}


def save_current(controller, name):
    name = str(name or "").strip()
    if not 1 <= len(name) <= 100:
        raise ValueError("프리셋 이름은 1~100자여야 합니다.")
    session = controller.session
    with session.placement_lock:
        if controller.presets.get(name):
            raise ValueError("같은 이름의 프리셋이 있습니다. 새 이름을 입력하십시오.")
        st = session.status()
        if not st.get("loaded"):
            raise ValueError("적재된 모델이 없습니다.")
        route = st.get("split_route")
        if route:
            prior = controller.presets.get(route.removeprefix("saved-preset/"))
            if not prior or prior["model_id"] != st["model"] or not prior.get("layout_rows"):
                raise ValueError("사용 중인 분산 프리셋을 확인할 수 없습니다.")
            payload = dict(prior, id=None, expert_snapshot=None)
        else:
            # Labels can be duplicated, and the settings editor may already point at the next load.
            with session._lock:
                modules = dict(session.state.module_ids) if session.state else {}
            payload = {"model_id": st["model"], "spec_mode": st.get("spec_mode") or "off", "modules": modules}
        payload.update(name=name, context=st["context"], kv=st["kv"])
        snapshot = {}
        if (controller.catalog.get(st["model"]) or {}).get("expert_count"):
            calls = _targets(controller)
            for pc, (pid, call) in calls.items():
                snapshot[pc] = call({"action": "snapshot", "pid": pid})["layers"]
            layout = payload.get("layout_rows") or [dict(pc="local", start=0, end=controller.catalog.get(st["model"])["layers"])]
            expected = {}
            for row in layout:
                expected.setdefault(row["pc"], set()).update(str(l) for l in range(row["start"], row["end"]))
            if {pc: set(layers) for pc, layers in snapshot.items()} != expected:
                raise ValueError("모든 PC의 레이어를 확인할 수 없어 배치를 저장하지 않았습니다.")
            payload["expert_snapshot"] = snapshot
        latest = session.status()
        if any(latest.get(key) != st.get(key) for key in ("loaded", "model", "context", "kv", "split_route")):
            raise ValueError("저장 중 모델이 변경되었습니다. 적재 상태를 확인하십시오.")
        record = controller.presets.save(payload)
        captured = sum(len(entry["tiers"]) for layers in snapshot.values() for entry in layers.values())
    return {"ok": True, "preset": record, "experts_captured": captured}


def load_solo(session, preset, **options):
    saved = preset.get("expert_snapshot")
    if not saved:
        return session.load(preset["model_id"], **options)
    if set(saved) != {"local"}:
        raise ValueError("분산 프리셋의 실행 구간을 확인하십시오.")
    with _reserve(session), session.placement_lock:
        status = session.load(preset["model_id"], **options)
        proc, activity = session._proc, session._expert_activity
        if not activity or not activity.control.ready.is_set():
            raise ValueError("현재 엔진에서 전문가 배치를 복원할 수 없습니다.")
        activity.control.execute(proc, {"action": "restore", "pid": proc.pid, "layers": saved["local"]}, binary=False)
        return status
