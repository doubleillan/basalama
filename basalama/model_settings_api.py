"""A narrow, authenticated bridge to the model settings used by the native chat.

Only the public controls below can be changed. In particular, model paths, PC
addresses, saved profiles, and arbitrary launcher flags never cross this API.
"""
import hashlib
import json
import math
from pathlib import PureWindowsPath
import threading

_LOCK = threading.Lock()
_MEMORY = "컨텍스트 · KV 캐시"
_BATCH = "배치 · 프리필"
_DRAFT = "추측 디코딩"
_MODULE = "보조 모듈 · 비전"
_DRAFTERS = ("mtp-module", "dflash-module", "dspark-module")
_LABELS = {"mtp": "MTP 모듈", "dflash": "DFlash 모듈", "dspark": "DSpark 모듈",
           "mmproj": "이미지 모듈", "engram": "Engram 모듈", "rank": "전문가 랭크"}


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _basename(value):
    return PureWindowsPath(str(value)).name[:180]


class Controls:
    def __init__(self, engine, model, view):
        self.engine = engine
        self.model = model
        self.view = view
        self.saved = view.get("saved") or {}
        self.settings = view.get("settings") or {}
        self.controls = view.get("controls") or {}
        self.preset = view.get("preset_settings") or {}
        self.distributed = bool(self.preset.get("distributed"))
        self.fields = {}
        self.modules = {}
        self.targets = {}
        self._execution()
        self._attachments()
        self.revision = _digest([engine, model, view.get("preset_id"), self.saved, self.fields, self.targets])

    def public(self):
        return dict(engine=self.engine, model=self.model, revision=self.revision,
                    loaded=bool(self.view.get("loaded")), distributed=self.distributed,
                    fields=list(self.fields.values()))

    def _add(self, section, key, label, kind, **attrs):
        if self.controls.get(key.replace("-", "_")) is False:
            return
        value = self.saved.get(key)
        if key == "prefill-mode" and value is None and "prefill-async" in self.saved:
            value = "async-chunk" if self.saved["prefill-async"] else "sync-chunk"
        if key == "moe-tier":
            value = {"tier": "moe", "vram": "dense"}.get(value, value)
        if value == "":
            value = None
        self.fields[key] = dict(section=section, key=key, label=label, type=kind,
                                value=value, reset=True, **attrs)

    def _number(self, group, key, label, lo, hi, step=1):
        hint = self.settings.get(key)
        self._add(group, key, label, "number", min=lo, max=hi, step=step,
                  hint=hint if type(hint) in (int, float) else None)

    def _choice(self, group, key, label, values, fallback=None):
        if not values:
            return
        options = [dict(value=v, label=values[v] if isinstance(values, dict) else v) for v in values]
        hint = self.settings.get(key) or fallback
        self._add(group, key, label, "select", options=options, hint=hint if hint in values else None)

    def _execution(self):
        v = self.view
        illama = self.engine == "illama"
        split = self.distributed and not illama
        moe = illama and v.get("engine_kind") == "moe"
        native = v.get("native") and not split
        if not self.preset.get("locked_engine"):
            if not split:
                limit = v.get("context_length")
                hi = min(1048576, limit) if not illama and type(limit) is int and limit > 0 else 1048576
                self._number(_MEMORY, "context", "모델 기본 컨텍스트", 1024 if moe else 512, hi, 256 if moe else 1)
            separate = v.get("kv_v") is not False and not native
            self._choice(_MEMORY, "kv-cache", "KV 캐시 (K)" if separate else "KV 캐시", v.get("kv_types"))
            if split and "kv-cache" in self.fields:
                self.fields["kv-cache"]["reset"] = False
            if separate:
                self._choice(_MEMORY, "kv-cache-v", "KV 캐시 (V)", v.get("kv_types"))
            if self.controls.get("cache_storage"):
                self._choice(_MEMORY, "cache-storage", "프롬프트 저장본 위치", v.get("cache_storage_types"))
                for name in ("ram", "vram"):
                    self._add(_MEMORY, name + "-margin", name.upper() + " 여유 공간 확보", "boolean")
                    self._number(_MEMORY, name + "-margin-gib", name.upper() + " 여유 (GiB)", 0.1, 256, 0.1)
            if illama and not (native or moe or v.get("preset") or self.distributed):
                self._number(_MEMORY, "parallel-slots", "동시 추론 슬롯", 1, 8)
            if self.controls.get("chat_template"):
                self._choice(_BATCH, "chat-template", "채팅 템플릿", {"native": "Basalt", "gguf": "모델 내장 GGUF"}, "native")
            self._number(_BATCH, "batch", "배치 크기 (-b)" if illama else "프리필 청크", 1, 512 if moe else 4096)
            self._number(_BATCH, "ubatch", "마이크로배치 (-ub)", 1, 4096)
            self._add(_BATCH, "batch-auto", "자동 배치", "boolean")
            self._choice(_BATCH, "prefill-mode", "프리필 방식", {
                "async-chunk": "비동기 청크", "sync-chunk": "동기 청크 · 저메모리", "layer-rotate": "레이어 로테이션"})
            if illama or split:
                self._choice(_BATCH, "moe-tier", "가중치 관리 방식",
                             {"auto": "자동", "moe": "MoE · VRAM/RAM/SSD", "dense": "Dense · VRAM 우선"}, "auto")
            if not (self.distributed and illama):
                self._number(_BATCH, "threads", "CPU 스레드", 1, 1024 if moe else 256)
            if v.get("expert_prediction"):
                self._add(_BATCH, "expert-prediction", "전문가 예측 · 실험", "boolean")
        if v.get("draft") and not native:
            label = "내장 DFlash 2" if v.get("dflash_embedded") else ("MTP · Lookup" if v.get("mtp") else "Lookup")
            self._add(_DRAFT, "draft", "추측 디코딩 · " + label, "boolean")
        if v.get("dspark"):
            self._add(_DRAFT, "dspark", "DSpark", "boolean")
        if v.get("draft") or v.get("dspark"):
            minimum = 2 if native or (not illama and (v.get("dspark") or v.get("dflash_embedded"))) else 1
            self._number(_DRAFT, "draft-max", "추측 토큰 수", minimum, v.get("draft_max") or 16)

    def _module(self, kind, rows, current, default, target=None, index=None):
        target = target or {}
        key = kind + "-module"
        label = _LABELS[kind]
        if index is not None:
            key += "-" + str(index)
        if target:
            label += " · " + _basename(target.get("pc_name") or "PC") + " " + str(target.get("layer_label") or "")[:60]
        choices = {} if target.get("allow_none") is False else {"none": "없음"}
        unavailable = False
        for row in rows:
            item = row.get("id")
            if not isinstance(item, str) or not item or item == "missing":
                continue
            compatibility = row.get("compatibility")
            unchecked = self.engine == "illama" and compatibility == "unchecked"
            if compatibility not in (None, "compatible") and not unchecked:
                continue
            choices[item] = _basename(row.get("label") or item) + (" · 호환 미확인" if unchecked else "")
        if current and current not in choices:
            # Keep stale selections visible until the user explicitly clears or replaces them.
            unavailable = current not in ("none", "auto", "embedded", "profile")
            choices[current] = "기존 선택 · 파일과 호환성 확인 필요" if unavailable else "기존 선택"
        # Resolve only inventory entries from THIS server, re-read for every apply.
        handles = {(x if x in ("none", "auto", "embedded") else "item-" + _digest(x)[:24]): x for x in choices}
        reverse = {x: handle for handle, x in handles.items()}
        self.modules[key] = handles
        scoped = self.distributed and not self.preset.get("unified_modules")
        if scoped:
            self.targets[key] = (kind, target.get("pc") if index is not None else None)
        options = [dict(value=handle, label=choices[x], disabled=unavailable and x == current)
                   for handle, x in handles.items()]
        locked = bool(target.get("disabled") or target.get("offline"))
        if target.get("offline"):
            label += " · 오프라인"
        self.fields[key] = dict(section=_MODULE, key=key, label=label.strip(), type="select", options=options,
                                value=reverse.get(current), hint=reverse.get(default), reset=not scoped,
                                disabled=locked, unavailable=unavailable)

    def _attachments(self):
        m = self.view.get("modules") or {}
        scoped = self.distributed and not self.preset.get("unified_modules")
        for kind in _LABELS:
            if scoped and kind in ("rank", "engram"):
                for i, t in enumerate(m.get(kind + "_targets") or []):
                    self._module(kind, t.get("options") or [], t.get("current"), None, t, i)
                continue
            if not isinstance(m.get(kind), list) or m.get(kind + "_supported") is False:
                continue
            default = m.get("default_" + kind, "none")
            current = m.get("current_" + kind + "_id", default) if scoped else self.saved.get(kind + "-module")
            if not m[kind] and not current and default in ("none", "auto"):
                continue
            self._module(kind, m[kind], current, default, m.get(kind + "_target"))
        if m.get("mmproj_supported") is not False:
            self._choice(_MODULE, "mmproj-device", "이미지 인코딩", m.get("mmproj_devices"), m.get("default_mmproj_device"))
            self._choice(_MODULE, "mmproj-load-mode", "이미지 적재 방식", m.get("mmproj_load_modes"), m.get("default_mmproj_load_mode"))

    def _checked(self, key, value):
        f = self.fields.get(key)
        if not f or f.get("disabled"):
            raise ValueError("unsupported")
        if value is None and f["reset"]:
            return None
        if f["type"] == "boolean" and type(value) is bool:
            return value
        if f["type"] == "number" and type(value) in (int, float) and f["min"] <= value <= f["max"]:
            if f["step"] < 1 and math.isfinite(value):
                return value
            if type(value) is int and (value - f["min"]) % f["step"] == 0:
                return value
        if f["type"] == "select" and isinstance(value, str) and any(
                o["value"] == value and not o.get("disabled") for o in f["options"]):
            return self.modules[key][value] if key in self.modules else value
        raise ValueError("invalid control")

    def patch(self, changes):
        # illama replaces the whole model profile. basalama merges a partial patch.
        merged = dict(self.saved) if self.engine == "illama" else {}
        checked = {k: self._checked(k, v) for k, v in changes.items()}
        active = [k for k in _DRAFTERS if checked.get(k) not in (None, "none")]
        if len(active) > 1:
            raise ValueError("multiple drafters")
        if "prefill-mode" in checked:
            merged.pop("prefill-async", None)
        for key, value in checked.items():
            if key in self.targets:
                group = merged.setdefault("distributed_modules", {})
                kind, pc = self.targets[key]
                if pc is None:
                    group[kind] = value
                else:
                    group.setdefault(kind, {})[pc] = value
            elif value is None and self.engine == "illama":
                merged.pop(key, None)
            else:
                merged[key] = value
        return merged


def _error(status, code, message):
    return status, {"error": {"type": "model_settings_error", "code": code, "message": message}}


def process(engine, body, read, save):
    if not isinstance(body, dict) or set(body) not in ({"model"}, {"model", "revision", "changes"}):
        return _error(400, "invalid_body", "모델과 변경할 실행 설정을 확인하세요.")
    model = body["model"]
    if not isinstance(model, str) or not 1 <= len(model) <= 512 or model != model.strip():
        return _error(400, "invalid_model", "목록에 등록된 모델을 선택하세요.")
    if not _LOCK.acquire(blocking=False):
        return _error(409, "settings_busy", "다른 설정 요청을 처리하고 있습니다. 잠시 후 다시 시도하세요.")
    try:
        try:
            controls = Controls(engine, model, read(model))
        except Exception:
            return _error(404, "model_unavailable", "이 모델의 실행 설정을 읽을 수 없습니다. 서버의 모델 목록을 확인하세요.")
        if "changes" not in body:
            return 200, controls.public()
        if body["revision"] != controls.revision:
            return _error(409, "settings_changed", "서버 설정이 변경됐습니다. 다시 불러온 뒤 적용하세요.")
        changes = body["changes"]
        if not isinstance(changes, dict) or not changes:
            return _error(400, "invalid_changes", "변경 항목을 확인하세요.")
        try:
            settings = controls.patch(changes)
        except ValueError:
            return _error(400, "invalid_control", "모델에서 지원하는 항목과 입력 범위를 확인하세요.")
        try:
            result = save(model, settings)
            current = Controls(engine, model, read(model)).public()
        except Exception:
            # Controller diagnostics may contain local paths or details about other PCs.
            return _error(422, "apply_failed", "서버에서 설정 적용을 완료하지 못했습니다. 저장 상태를 다시 불러오고 모듈 조합과 서버 로그를 확인하세요.")
        current.update(reload=bool(result.get("reload")), reload_pending=bool(result.get("reload_pending")),
                       module_error=bool(result.get("module_error")))
        return 200, current
    finally:
        _LOCK.release()


def handle(handler, engine, read, save):
    handler.close_connection = True
    if handler.headers.get_content_type() != "application/json":
        return _error(415, "invalid_type", "JSON 요청이 필요합니다.")
    sizes = handler.headers.get_all("Content-Length", [])
    if "Transfer-Encoding" in handler.headers or len(sizes) != 1 or not sizes[0].isdigit() or len(sizes[0]) > 5:
        return _error(400, "invalid_length", "요청 크기를 확인하세요.")
    try:
        size = int(sizes[0])
        if size > 32768:
            return _error(413, "too_large", "설정 요청이 너무 큽니다.")
        body = json.loads(handler.rfile.read(size).decode("utf-8"))
    except (ValueError, RecursionError):
        return _error(400, "invalid_body", "요청 형식을 확인하세요.")
    return process(engine, body, read, save)
