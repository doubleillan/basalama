"""Local configuration, models directories, and modules (attachments) directory resolution.

Primary models root resolution order:
1. Explicit CLI argument (`--models-dir`)
2. Environment variable `BASALAMA_MODELS_DIR`
3. Git-excluded local config (`.local/local_config.json` -> `models_dir`)
4. Project's own `./models` directory

Additional external models roots (`extra_models_dirs`) configured in `.local/local_config.json`
or `BASALAMA_EXTRA_MODELS_DIRS` are scanned **alongside** the primary `models/` directory
(never replacing `./models`).

Modules (attachments) root resolution order:
1. Explicit CLI argument (`--modules-dir`)
2. Environment variable `BASALAMA_MODULES_DIR`
3. Git-excluded local config (`.local/local_config.json` -> `modules_dir`)
4. Default `<models_dir>/attachments` (+ `<extra_models_dir>/attachments` for each extra root)
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_DIR = REPO_ROOT / ".local"
LOCAL_CONFIG_PATH = LOCAL_DIR / "local_config.json"
DEFAULT_CACHE_DIR = LOCAL_DIR / "cache"
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
MODULE_SUBDIRS = ("engram", "mmproj", "mtp", "dflash", "dspark", "rank")


def ensure_model_layout(models_dir: Path, modules_dir: Path) -> dict[str, str]:
    """Create standalone `models/` and `modules_dir/<kind>/` directories if missing."""
    models_dir.mkdir(parents=True, exist_ok=True)
    modules_dir.mkdir(parents=True, exist_ok=True)
    created: dict[str, str] = {
        "models_dir": str(models_dir),
        "modules_dir": str(modules_dir),
    }
    for sub in MODULE_SUBDIRS:
        sub_path = modules_dir / sub
        sub_path.mkdir(parents=True, exist_ok=True)
        created[sub] = str(sub_path)
    return created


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
    extra_models_dirs: tuple[Path, ...] = ()
    extra_modules_dirs: tuple[Path, ...] = ()

    @property
    def all_models_dirs(self) -> tuple[Path, ...]:
        seen: set[str] = set()
        out: list[Path] = []
        for p in (self.models_dir, *self.extra_models_dirs):
            key = os.path.normcase(os.path.abspath(str(p)))
            if key not in seen:
                seen.add(key)
                out.append(p)
        return tuple(out)

    @property
    def all_modules_dirs(self) -> tuple[Path, ...]:
        seen: set[str] = set()
        out: list[Path] = []
        candidates = [self.modules_dir]
        for extra_models in self.extra_models_dirs:
            candidates.append(extra_models / "attachments")
        candidates.extend(self.extra_modules_dirs)
        for p in candidates:
            key = os.path.normcase(os.path.abspath(str(p)))
            if key not in seen:
                seen.add(key)
                out.append(p)
        return tuple(out)


def load_local_config(path: Path = LOCAL_CONFIG_PATH) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_local_config(updates: dict[str, Any], path: Path = LOCAL_CONFIG_PATH) -> dict:
    """Atomically update `.local/local_config.json`. Passing None removes a key."""
    current = load_local_config(path)
    for k, v in updates.items():
        if v is None:
            current.pop(k, None)
        elif isinstance(v, list):
            current[k] = [str(item) for item in v]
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


def _parse_extra_dirs(raw_list: Any, env_name: str) -> tuple[Path, ...]:
    items: list[Path] = []
    seen: set[str] = set()
    sources: list[str] = []
    if isinstance(raw_list, list):
        sources.extend(str(x).strip() for x in raw_list if isinstance(x, str) and x.strip())
    elif isinstance(raw_list, str) and raw_list.strip():
        sources.append(raw_list.strip())
    env_val = os.environ.get(env_name, "").strip()
    if env_val:
        for part in env_val.split(os.pathsep):
            if part.strip():
                sources.append(part.strip())
    for s in sources:
        p = Path(s).expanduser()
        key = os.path.normcase(os.path.abspath(str(p)))
        if key not in seen:
            seen.add(key)
            items.append(p)
    return tuple(items)


def resolve_config(
    models_dir_arg: Optional[str | Path] = None,
    modules_dir_arg: Optional[str | Path] = None,
    engine_arg: Optional[str | Path] = None,
    local_config_path: Optional[Path] = None,
) -> BasalamaConfig:
    cfg_path = local_config_path if local_config_path is not None else LOCAL_CONFIG_PATH
    local = load_local_config(cfg_path)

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

    extra_models = list(_parse_extra_dirs(local.get("extra_models_dirs"), "BASALAMA_EXTRA_MODELS_DIRS"))
    extra_modules = list(_parse_extra_dirs(local.get("extra_modules_dirs"), "BASALAMA_EXTRA_MODULES_DIRS"))

    # When running with the real local config and a custom external `models_dir` is set,
    # keep the project's own `./models` included alongside it if it exists.
    if (
        cfg_path == LOCAL_CONFIG_PATH
        and not models_dir_arg
        and not os.environ.get("BASALAMA_MODELS_DIR")
        and models_source == "local_config"
        and DEFAULT_MODELS_DIR.is_dir()
    ):
        primary_key = os.path.normcase(os.path.abspath(str(models_dir)))
        default_key = os.path.normcase(os.path.abspath(str(DEFAULT_MODELS_DIR)))
        if primary_key != default_key:
            extra_models = [DEFAULT_MODELS_DIR, *extra_models]

    # Deduplicate extra dirs against primary dir
    primary_m_key = os.path.normcase(os.path.abspath(str(models_dir)))
    dedup_extra_models: list[Path] = []
    seen_m = {primary_m_key}
    for p in extra_models:
        k = os.path.normcase(os.path.abspath(str(p)))
        if k not in seen_m:
            seen_m.add(k)
            dedup_extra_models.append(p)

    primary_mod_key = os.path.normcase(os.path.abspath(str(modules_dir)))
    dedup_extra_modules: list[Path] = []
    seen_mod = {primary_mod_key}
    for p in extra_modules:
        k = os.path.normcase(os.path.abspath(str(p)))
        if k not in seen_mod:
            seen_mod.add(k)
            dedup_extra_modules.append(p)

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
        extra_models_dirs=tuple(dedup_extra_models),
        extra_modules_dirs=tuple(dedup_extra_modules),
    )
