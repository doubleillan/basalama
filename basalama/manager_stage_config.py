"""Local Manager configuration for the already authenticated stage transport."""
import json
import os
import tempfile

from .managed_worker import configured_key, rear_config
from .manager_native_split import NativeSplitSettings
from .stage_link import read_settings
from .stage_model import validate_stage_selection

_FIELDS = {"host", "port", "front_host", "model", "cut", "context", "kv_cache", "allow_prepare"}

def settings_path(local_dir, role):
    filename = {"front": "native_front.json", "rear": "native_worker.json"}.get(role)
    if filename is None:
        raise ValueError("올바른 작업기 역할을 선택하세요.")
    return local_dir / filename

def read_view(local_dir, role):
    try:
        row = read_settings(settings_path(local_dir, role))
    except FileNotFoundError:
        row = {}
    if not isinstance(row, dict):
        raise ValueError("저장된 작업기 설정 형식이 올바르지 않습니다.")
    return {k: row[k] for k in _FIELDS if k in row}

def save_config(local_dir, role, row, catalog):
    path = settings_path(local_dir, role)
    expected = {"host", "port", "model", "cut", "context", "kv_cache", "allow_prepare"}
    if role == "rear":
        expected.add("front_host")
    if not isinstance(row, dict) or row.keys() != expected or type(row["allow_prepare"]) is not bool:
        raise ValueError("분산 작업기 설정 항목을 확인하세요.")
    cfg = dict(row)
    if not isinstance(cfg["model"], str):
        raise ValueError("모델을 선택하세요.")
    model = cfg["model"]
    if model:
        entry = catalog.get(model)
        if not isinstance(entry, dict):
            raise ValueError("이 PC에 등록된 모델을 선택하세요.")
    else:
        if cfg["allow_prepare"] and role == "rear":
            raise ValueError("후단에서 추론 준비를 허용하려면 고정 모델을 선택하세요.")
        for field in ("model", "cut", "context", "kv_cache"):
            cfg.pop(field)
        if not cfg["allow_prepare"]:
            cfg.pop("allow_prepare")
    try:
        previous = read_settings(path)
    except FileNotFoundError:
        previous = {}
    # Keep advanced local settings only for the same pinned topology.
    if model and isinstance(previous, dict) and all(
        previous.get(k, "fp16" if k == "kv_cache" else None) == cfg[k]
        for k in ("model", "cut", "context", "kv_cache")
    ):
        for k in ("resident_budget_gib", "stage_pair", "expert_profile", "load_model_on_start"):
            if k in previous and (k != "load_model_on_start" or role == "rear"):
                cfg[k] = previous[k]
    key = configured_key(local_dir)
    if model:
        # Validate the same pinned topology as the runtime, without opening a
        # model, fingerprinting, or starting the worker.
        parsed = NativeSplitSettings.parse(
            {k: v for k, v in cfg.items() if k not in {"front_host", "load_model_on_start"}}, key,
        )
        validate_stage_selection(entry, parsed, rear=role == "rear")
    local_dir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".stage-manager-", suffix=".json", dir=local_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
            f.write("\n")
        if role == "rear":
            rear_config(path.with_name(os.path.basename(name)), key)
        else:
            NativeSplitSettings.parse(cfg, key)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return read_view(local_dir, role)
