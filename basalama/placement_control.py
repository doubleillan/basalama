"""Expert placement commands, serialized with the owning engine's decode loop."""
from __future__ import annotations

import copy
import json
import secrets
import threading
import time
from pathlib import Path

from .config import LOCAL_DIR

TIERS = ("gpu", "ram", "file")
EMPTY = dict.fromkeys(TIERS)
DEFAULT = {"win": 4, "min_miss": 2, "cpu_first": True}
POLICY = LOCAL_DIR / "expert_policy.json"


def policy(values):
    win, misses, first = (values.get(key) for key in DEFAULT)
    if type(win) is not int or not 1 <= win <= 4096 or type(misses) is not int or not 1 <= misses <= 16 or type(first) is not bool:
        raise ValueError("토큰 창은 1~4096, Miss 횟수는 1~16이어야 합니다.")
    return {"win": win, "min_miss": misses, "cpu_first": first}


def has_saved_policy() -> bool:
    try:
        if not POLICY.is_file():
            return False
        policy(json.loads(POLICY.read_text("utf8")))
        return True
    except (OSError, ValueError, AttributeError):
        return False


def current_policy():
    try:
        return policy(json.loads(POLICY.read_text("utf8")))
    except (OSError, ValueError, AttributeError):
        return DEFAULT.copy()


def save_policy(values):
    POLICY.parent.mkdir(parents=True, exist_ok=True)
    path = POLICY.with_suffix("." + secrets.token_hex(8) + ".tmp")
    try:
        path.write_text(json.dumps(policy(values)), "utf8")
        path.replace(POLICY)
    finally:
        path.unlink(missing_ok=True)


def limits(values, width):
    if not isinstance(values, dict) or values.keys() != EMPTY.keys():
        raise ValueError("VRAM, RAM, SSD 상한을 확인하십시오.")
    result = dict(values)
    if any(v is not None and (type(v) is not int or not 0 <= v <= width) for v in result.values()):
        raise ValueError("슬롯 상한은 비워 두거나 레이어의 전문가 수 이하로 입력하십시오.")
    if sum(width if v is None else v for v in result.values()) < width:
        raise ValueError("VRAM·RAM·SSD 상한의 합이 레이어의 전문가 수보다 작습니다.")
    return result


def counts(tiers):
    return dict(gpu=tiers.count(0) + tiers.count(3), ram=tiers.count(1), file=tiers.count(2))


def plan_job(row, job, caps, pins):
    tiers = list(row["tier"])
    pins = set(pins)
    if "limits" in job:
        caps = limits(job["limits"], len(tiers))
        if caps == EMPTY:
            pins.clear()
        for tier, key in enumerate(TIERS[:2]):
            if caps[key] is None:
                continue
            drop = max(0, counts(tiers)[key] - caps[key])
            ordered = sorted((i for i, t in enumerate(tiers) if t == tier), key=lambda i: (i in pins, row["freq"][i]))
            if drop > len(ordered):
                raise ValueError("Peer GPU의 슬롯은 이 PC에서 변경할 수 없습니다.")
            for e in ordered[:drop]:
                tiers[e] = 2
                pins.discard(e)
        if caps["file"] is not None and tiers.count(2) > caps["file"]:
            raise ValueError("먼저 전문가 위치를 조정하십시오. SSD 상한이 너무 작습니다.")
    else:
        ids = job.get("experts")
        if not isinstance(ids, list) or not 1 <= len(ids) <= 1024 or any(
                type(i) is not int or not 0 <= i < len(tiers) or tiers[i] == 3 for i in ids):
            raise ValueError("현재 PC의 전문가 번호를 확인하십시오.")
        target = job.get("target")
        target = "file" if target == "ssd" else target
        if target not in TIERS:
            raise ValueError("이동 대상은 VRAM, RAM, SSD 중 하나여야 합니다.")
        for e in ids:
            tiers[e] = TIERS.index(target)
            pins.add(e)
        # Match illama's manual override. A promotion can evict a cold
        # expert to the next tier, so release downstream ceilings as well.
        caps = dict(caps)
        if caps[target] is not None:
            caps[target] = max(caps[target], counts(tiers)[target])
        for key in TIERS[TIERS.index(target) + 1:]:
            caps[key] = None
    return {"tiers": "".join(map(str, tiers)), "limits": caps, "pins": sorted(pins)}


def exchange_for_space(row, record, shortage, requested):
    """If the physical pool is full, exchange with the coldest unselected slots."""
    tiers, caps, pins = validate_entry(record, len(row["tier"]))
    tiers = list(map(int, tiers))
    candidates = sorted((i for i, old in enumerate(row["tier"]) if old == tiers[i] == 0 and i not in requested),
                        key=lambda i: (i in pins, row["freq"][i], i))
    if not 0 < shortage <= len(candidates):
        raise ValueError("교체 가능한 VRAM 슬롯이 부족합니다.")
    freed_ram = sum(old == 1 and tiers[i] == 0 for i, old in enumerate(row["tier"]))
    for i in candidates[:shortage]:
        counts_now = counts(tiers)
        ram_room = caps["ram"] is None or counts_now["ram"] < caps["ram"]
        file_room = caps["file"] is None or counts_now["file"] < caps["file"]
        if ram_room and (freed_ram or not file_room):
            tiers[i] = 1
            freed_ram = max(0, freed_ram - 1)
        elif file_room:
            tiers[i] = 2
        else:
            raise ValueError("가중치 교체가 레이어 슬롯 상한을 초과합니다.")
        pins.discard(i)
    return {"tiers": "".join(map(str, tiers)), "limits": caps, "pins": sorted(pins)}


def validate_entry(entry, width):
    if not isinstance(entry, dict):
        raise ValueError("배치 기록 오류")
    pattern = entry.get("tiers")
    pins = entry.get("pins", [])
    if not isinstance(pattern, str) or len(pattern) != width or set(pattern) - set("0123"):
        raise ValueError("저장된 전문가 수가 현재 모델과 다릅니다.")
    if not isinstance(pins, list) or any(type(e) is not int or not 0 <= e < width for e in pins):
        raise ValueError("저장된 전문가 번호 오류")
    caps = limits(entry.get("limits", EMPTY), width)
    for key, number in counts(list(map(int, pattern))).items():
        if caps[key] is not None and number > caps[key]:
            raise ValueError("저장된 배치가 슬롯 상한을 초과합니다.")
    return pattern, caps, set(pins)


class Control:
    """One per child. The stdout reader delivers only replies matching the pending command."""
    def __init__(self, activity):
        self.activity = activity
        self.ready = threading.Event()
        self.done = threading.Event()
        self.lock = threading.RLock()
        self.write_lock = threading.RLock()
        self.confirm_layer = None
        self.confirmed = None
        self.serial = None
        self.error = None
        self.caps = {}
        self.defaults = {}
        self.pins = {}
        self.policy = current_policy()
        self.policy_explicit = has_saved_policy()
        self.bound = None
        self._recent_replies = {}
        self._state_seq = 0

    @staticmethod
    def _request_signature(request):
        normalized = {k: v for k, v in request.items() if k != "request_id"}
        return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def has_cached_reply(self, req_id):
        if not (isinstance(req_id, str) and req_id):
            return False
        entry = self._recent_replies.get(req_id)
        return entry is not None and entry.get("reply") is not None

    def _remember(self, req_id, sig, result, *, rollback_meta=None):
        if isinstance(req_id, str) and req_id:
            self._recent_replies[req_id] = {
                "sig": sig,
                "reply": copy.deepcopy(result),
                "meta": copy.deepcopy(rollback_meta) if rollback_meta is not None else None,
            }
            while len(self._recent_replies) > 64:
                self._recent_replies.pop(next(iter(self._recent_replies)))
        return result

    def _policy_state_desc(self):
        if self.policy_explicit:
            return "명시적 POLICY {win} {min_miss} {cpu_first:d}".format(**self.policy)
        return "자동 모드(POLICY AUTO)"

    def reply(self, line):
        fields = line.split(" ", 2)
        if len(fields) != 3:
            return
        _, serial, result = fields
        if serial == self.serial:
            self.error = None if result == "OK" else result
            if self.confirm_layer is not None and not self.error:
                self.confirmed = self.activity.layer_tiers(self.confirm_layer)
            self.done.set()

    def _send(self, proc, cmd, binary):
        if not self.ready.wait(3) or proc.poll() is not None or proc.stdin is None:
            raise ValueError("실행 중인 엔진의 배치 제어를 확인하십시오.")
        self.serial = secrets.token_hex(8)
        self.done.clear()
        text = f"PLACEMENT {self.serial} {cmd}\n"
        self.confirm_layer = int(cmd.split()[1]) if cmd.startswith("SET ") else None
        self.confirmed = None
        with self.write_lock:
            proc.stdin.write(text.encode("ascii") if binary else text)
            proc.stdin.flush()
        deadline = time.monotonic() + 60
        while not self.done.wait(.1):
            if proc.poll() is not None or time.monotonic() >= deadline:
                raise ValueError("배치 변경 응답을 받지 못했습니다. 새로고침 후 확인하십시오.")
        if self.error:
            raise ValueError(self.error)

    def _apply(self, proc, layer, row, record, binary):
        pattern, caps, pins = validate_entry(record, len(row["tier"]))
        mask = "".join("1" if e in pins else "0" for e in range(len(pattern)))
        args = " ".join(str(-1 if caps[k] is None else caps[k]) for k in TIERS)
        self._send(proc, f"SET {layer} {args} {pattern} {mask}", binary)
        if self.confirmed != list(map(int, pattern)):
            raise ValueError("엔진에서 보고한 배치와 요청이 다릅니다.")
        self.caps[layer], self.pins[layer] = caps, pins

    def execute(self, proc, request, spans=(), *, binary=True):
        with self.lock:
            if not isinstance(request, dict) or type(request.get("pid")) is not int or request["pid"] != proc.pid:
                raise ValueError("실행 중인 엔진 PID가 달라졌습니다.")
            req_id = request.get("request_id")
            sig = self._request_signature(request) if isinstance(req_id, str) and req_id else None
            if isinstance(req_id, str) and req_id and req_id in self._recent_replies:
                cached = self._recent_replies[req_id]
                if cached["sig"] != sig:
                    raise ValueError("요청 ID와 요청 내용이 일치하지 않습니다.")
                if cached["reply"] is not None:
                    return copy.deepcopy(cached["reply"])
            action = request.get("action")
            if action in ("policy_rollback", "activation_rollback"):
                target_id = request.get("target_request_id")
                rec_entry = self._recent_replies.get(target_id) if isinstance(target_id, str) and target_id else None
                if rec_entry is None or rec_entry.get("meta") is None:
                    raise ValueError("복구 대상 요청 정보를 찾을 수 없습니다(만료되었거나 적용 여부 불확실).")
                meta = rec_entry["meta"]
                if meta.get("after_seq") != self._state_seq:
                    raise ValueError("이후 새로운 배치·정책 변경이 적용되어 지연된 복구를 중단했습니다.")
                restored_layers = False
                restored_policy = False
                if action == "activation_rollback" and meta.get("previous_layers"):
                    self.execute(proc, {"action": "restore", "layers": meta["previous_layers"], "pid": proc.pid},
                                 spans, binary=binary)
                    restored_layers = True
                if action == "activation_rollback" and "previous_bound" in meta:
                    self.bound = copy.deepcopy(meta["previous_bound"])
                if meta.get("policy_changed") and "previous_explicit" in meta:
                    prev_explicit = bool(meta["previous_explicit"])
                    prev_policy = policy(meta.get("previous_policy") or DEFAULT)
                    if prev_explicit:
                        self._send(proc, "POLICY {win} {min_miss} {cpu_first:d}".format(**prev_policy), binary)
                        self.policy = prev_policy
                        self.policy_explicit = True
                    else:
                        self._send(proc, "POLICY AUTO", binary)
                        self.policy = DEFAULT.copy()
                        self.policy_explicit = False
                    restored_policy = True
                if restored_layers or restored_policy or (action == "activation_rollback" and "previous_bound" in meta):
                    self._state_seq += 1
                return self._remember(req_id, sig, {
                    "ok": True,
                    "rolled_back": restored_layers or restored_policy,
                    "restored_layers": restored_layers,
                    "restored_policy": restored_policy,
                    "policy_explicit": self.policy_explicit,
                    **self.policy,
                })
            if action == "activate":
                # A cached stage must keep edits and LRU history across successive chat turns.
                marker = (request.get("route"), request.get("layers"))
                explicit = bool(request.get("explicit_policy", False))
                values = policy(request)
                prev_policy = dict(self.policy)
                prev_explicit = self.policy_explicit
                prev_bound = copy.deepcopy(self.bound)
                policy_changed = False
                if explicit:
                    if not self.policy_explicit or values != self.policy:
                        self.execute(proc, {"action": "policy", "pid": proc.pid, **values}, spans, binary=binary)
                        policy_changed = True
                elif self.policy_explicit:
                    self.execute(proc, {"action": "policy_auto", "pid": proc.pid}, spans, binary=binary)
                    policy_changed = True
                result = {
                    "ok": True, "pid": proc.pid,
                    "policy_changed": policy_changed,
                    "binding_changed": self.bound != marker,
                    "previous_policy": prev_policy,
                    "previous_explicit": prev_explicit,
                }
                prev_layers = None
                if self.bound != marker or request.get("force") is True:
                    if marker[1] is not None:
                        try:
                            response = self.execute(proc, {"action": "restore", "layers": marker[1], "pid": proc.pid},
                                                    spans, binary=binary)
                        except Exception as exc:
                            if policy_changed:
                                try:
                                    if prev_explicit:
                                        self._send(proc, "POLICY {win} {min_miss} {cpu_first:d}".format(**prev_policy), binary)
                                        self.policy = prev_policy
                                        self.policy_explicit = True
                                    else:
                                        self._send(proc, "POLICY AUTO", binary)
                                        self.policy = DEFAULT.copy()
                                        self.policy_explicit = False
                                    self._state_seq += 1
                                except Exception as rb_exc:
                                    if isinstance(req_id, str) and req_id:
                                        self._recent_replies[req_id] = {
                                            "sig": sig,
                                            "reply": None,
                                            "meta": {
                                                "policy_changed": True,
                                                "previous_policy": copy.deepcopy(prev_policy),
                                                "previous_explicit": prev_explicit,
                                                "previous_bound": copy.deepcopy(prev_bound),
                                                "previous_layers": None,
                                                "after_seq": self._state_seq,
                                            },
                                        }
                                    raise ValueError(
                                        f"레이어 복원 실패: {exc} · 정책 롤백 실패: {rb_exc} · 현재 정책 상태: {self._policy_state_desc()}"
                                    ) from exc
                            raise
                        if response["completed"]:
                            prev_layers = response["previous"]
                            result["previous"] = prev_layers
                    self.bound = marker
                    self._state_seq += 1
                return self._remember(req_id, sig, result, rollback_meta={
                    "policy_changed": policy_changed,
                    "previous_policy": prev_policy,
                    "previous_explicit": prev_explicit,
                    "previous_bound": prev_bound,
                    "previous_layers": prev_layers,
                    "after_seq": self._state_seq,
                })
            if action == "policy":
                values = policy(request)
                prev_policy = dict(self.policy)
                prev_explicit = self.policy_explicit
                self._send(proc, "POLICY {win} {min_miss} {cpu_first:d}".format(**values), binary)
                self.policy = values
                self.policy_explicit = True
                self._state_seq += 1
                return self._remember(req_id, sig, {
                    "ok": True, **values, "policy_explicit": True, "applied_live": True,
                    "previous_policy": prev_policy, "previous_explicit": prev_explicit,
                }, rollback_meta={
                    "policy_changed": True,
                    "previous_policy": prev_policy,
                    "previous_explicit": prev_explicit,
                    "after_seq": self._state_seq,
                })
            if action == "policy_auto":
                prev_policy = dict(self.policy)
                prev_explicit = self.policy_explicit
                self._send(proc, "POLICY AUTO", binary)
                self.policy = DEFAULT.copy()
                self.policy_explicit = False
                self._state_seq += 1
                return self._remember(req_id, sig, {
                    "ok": True, **self.policy, "policy_explicit": False, "applied_live": True,
                    "previous_policy": prev_policy, "previous_explicit": prev_explicit,
                }, rollback_meta={
                    "policy_changed": True,
                    "previous_policy": prev_policy,
                    "previous_explicit": prev_explicit,
                    "after_seq": self._state_seq,
                })
            if not (action == "limits" and "limits" not in request and "jobs" not in request):
                self._send(proc, "SYNC", binary)
            rows = {row["layer"]: row for row in self.activity.view()["layers"]
                    if not spans or any(lo <= row["layer"] < hi for lo, hi in spans)}
            if not rows:
                raise ValueError("전문가 배치가 아직 준비되지 않았습니다.")
            def entry(l):
                return {"tiers": "".join(map(str, rows[l]["tier"])), "limits": dict(self.caps.get(l, EMPTY)),
                        "pins": sorted(self.pins.get(l, ()))}
            for l, row in rows.items():
                self.defaults.setdefault(l, counts(row["tier"]))
            if action == "snapshot":
                return {"layers": {str(l): entry(l) for l in rows}, "policy": self.policy.copy(),
                        "policy_explicit": self.policy_explicit}
            changes = {}
            requested = {}
            if action == "restore":
                saved = request.get("layers")
                if not isinstance(saved, dict) or set(saved) != {str(l) for l in rows}:
                    raise ValueError("저장된 레이어 범위와 현재 실행 구간이 다릅니다.")
                for l in rows:
                    validate_entry(saved[str(l)], len(rows[l]["tier"]))
                    if saved[str(l)] != entry(l):
                        changes[l] = saved[str(l)]
                # Free capacity before restoring layers with more VRAM slots.
                changes = dict(sorted(changes.items(), key=lambda x: x[1]["tiers"].count("0") - rows[x[0]]["tier"].count(0)))
            elif action in ("move", "limits"):
                jobs = request.get("jobs", [request])
                if not isinstance(jobs, list) or not 1 <= len(jobs) <= 512:
                    raise ValueError("한 번에 최대 512개 레이어를 이동할 수 있습니다.")
                for job in jobs:
                    l = job.get("layer") if isinstance(job, dict) else None
                    if type(l) is not int or l not in rows or l in changes:
                        raise ValueError("현재 엔진의 레이어 번호를 확인하십시오.")
                    defaults = self.defaults[l]
                    if action == "limits" and "limits" not in job:
                        return {"ok": True, "supported": True, "writable": True,
                                "limits": dict(self.caps.get(l, EMPTY)), "defaults": dict(defaults)}
                    if (action == "move") == ("limits" in job):
                        raise ValueError("이동 대상이나 슬롯 상한을 확인하십시오.")
                    if action == "move":
                        requested[l] = job.get("experts")
                    changes[l] = plan_job(rows[l], job, self.caps.get(l, EMPTY), self.pins.get(l, ()))
            else:
                raise ValueError("알 수 없는 배치 요청")
            original = {l: entry(l) for l in changes}
            completed = []
            for l, record in changes.items():
                try:
                    try:
                        self._apply(proc, l, rows[l], record, binary)
                    except ValueError as exc:
                        if not str(exc).startswith("VRAM_SHORT "):
                            raise
                        if action != "move":
                            raise ValueError("저장된 배치를 복원할 VRAM 슬롯이 부족합니다.") from exc
                        fallback = exchange_for_space(rows[l], record, int(str(exc).split()[1]), set(requested[l]))
                        self._apply(proc, l, rows[l], fallback, binary)
                except ValueError as exc:
                    if action == "restore" and completed:
                        for done in reversed(completed):
                            self._apply(proc, done, rows[done], original[done], binary)
                        completed.clear()
                    raise ValueError(f"{len(completed)}/{len(changes)}개 완료 · 레이어 {l}: {exc}") from exc
                # A later job can fail after an earlier layer is already live.
                self._state_seq += 1
                completed.append(l)
            result = {"ok": True, "completed": completed}
            if action == "restore":
                self.bound = None
                if completed:
                    result["previous"] = {str(l): original[l] if l in original else entry(l) for l in rows}
            if "jobs" not in request and action in ("limits", "move"):
                layer = request["layer"]
                result.update(layer=layer, limits=dict(self.caps[layer]), defaults=dict(self.defaults[layer]),
                              supported=True, writable=True)
                if action == "move":
                    result.update(target=request["target"], moved=list(dict.fromkeys(request["experts"])))
            return self._remember(req_id, sig, result)
