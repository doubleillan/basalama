"""Local configuration, models directory, and modules (attachments) directory resolution.

Models root resolution order:
1. Explicit CLI argument (`--models-dir`)
2. Environment variable `BASALAMA_MODELS_DIR`
3. Git-excluded local config (`.local/local_config.json` -> `models_dir`)
4. Project's own `models/` directory

Modules (attachments) root resolution order:
1. Explicit CLI argument (`--modules-dir`)
2. Environment variable `BASALAMA_MODULES_DIR`
3. Git-excluded local config (`.local/local_config.json` -> `modules_dir`)
4. Default `<models_dir>/attachments`
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_DIR = REPO_ROOT / ".local"
LOCAL_CONFIG_PATH = LOCAL_DIR / "local_config.json"
DEFAULT_CACHE_DIR = LOCAL_DIR / "cache"
DEFAULT_MODELS_DIR = REPO_ROOT / "models"


@dataclass(frozen=True)
class BasalamaConfig:
    repo_root: Path
    models_dir: Path
    models_dir_source: str
    modules_dir: Path
    modules_dir_source: str
    cache_dir: Path
    readonly_mmproj_bindings: Optional[Path]
    default_engine_exe: Optional[Path]
    default_engine_source: str


def load_local_config(path: Path = LOCAL_CONFIG_PATH) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_local_config(updates: dict[str, Optional[str]], path: Path = LOCAL_CONFIG_PATH) -> dict:
    """Atomically update `.local/local_config.json`. Passing None removes a key."""
    current = load_local_config(path)
    for k, v in updates.items():
        if v is None:
            current.pop(k, None)
        else:
            current[k] = str(v)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return current


def resolve_config(
    models_dir_arg: Optional[str | Path] = None,
    modules_dir_arg: Optional[str | Path] = None,
    engine_arg: Optional[str | Path] = None,
    local_config_path: Path = LOCAL_CONFIG_PATH,
) -> BasalamaConfig:
    local = load_local_config(local_config_path)

    if models_dir_arg:
        models_dir = Path(models_dir_arg).expanduser()
        models_source = "cli"
    elif os.environ.get("BASALAMA_MODELS_DIR"):
        models_dir = Path(os.environ["BASALAMA_MODELS_DIR"]).expanduser()
        models_source = "env:BASALAMA_MODELS_DIR"
    elif local.get("models_dir"):
        models_dir = Path(local["models_dir"]).expanduser()
        models_source = "local_config"
    else:
        models_dir = DEFAULT_MODELS_DIR
        models_source = "project_default"

    if modules_dir_arg:
        modules_dir = Path(modules_dir_arg).expanduser()
        modules_source = "cli"
    elif os.environ.get("BASALAMA_MODULES_DIR"):
        modules_dir = Path(os.environ["BASALAMA_MODULES_DIR"]).expanduser()
        modules_source = "env:BASALAMA_MODULES_DIR"
    elif local.get("modules_dir"):
        modules_dir = Path(local["modules_dir"]).expanduser()
        modules_source = "local_config"
    else:
        modules_dir = models_dir / "attachments"
        modules_source = "models_dir/attachments"

    cache_dir = Path(local["cache_dir"]).expanduser() if local.get("cache_dir") else DEFAULT_CACHE_DIR

    bindings_path: Optional[Path] = None
    if local.get("readonly_mmproj_bindings"):
        candidate = Path(local["readonly_mmproj_bindings"]).expanduser()
        if candidate.is_file():
            bindings_path = candidate

    # Engine resolution: explicit CLI arg -> built binary in repo -> local_config reference binary
    engine_exe: Optional[Path] = None
    engine_source = "none"
    if engine_arg:
        engine_exe = Path(engine_arg).expanduser().resolve()
        engine_source = "cli"
    else:
        built_candidates = [
            REPO_ROOT / "bin" / "basalt.exe",
            REPO_ROOT / "build" / "qwen4exp-release" / "basalt.exe",
            REPO_ROOT / "build" / "release" / "basalt.exe",
            REPO_ROOT / "build" / "basalt.exe",
        ]
        for cand in built_candidates:
            if cand.is_file():
                engine_exe = cand.resolve()
                engine_source = "local_build"
                break
        if engine_exe is None and local.get("reference_engine_exe"):
            ref = Path(local["reference_engine_exe"]).expanduser()
            if ref.is_file():
                engine_exe = ref.resolve()
                engine_source = "reference_binary"

    return BasalamaConfig(
        repo_root=REPO_ROOT,
        models_dir=models_dir,
        models_dir_source=models_source,
        modules_dir=modules_dir,
        modules_dir_source=modules_source,
        cache_dir=cache_dir,
        readonly_mmproj_bindings=bindings_path,
        default_engine_exe=engine_exe,
        default_engine_source=engine_source,
    )
