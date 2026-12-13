"""Unified controller connecting basalama's config, catalog, modules, and Basalt engine session."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .catalog import ModelCatalog
from .cluster import ClusterCoordinator
from .config import LOCAL_CONFIG_PATH, BasalamaConfig, resolve_config, save_local_config
from .engine_session import BasalamaEngineSession
from .modules import validate_selection, view as view_modules
from .monitor import collect_telemetry
from .presets import PresetStore


class BasalamaController:
    def __init__(
        self,
        models_dir_arg: Optional[str | Path] = None,
        modules_dir_arg: Optional[str | Path] = None,
        engine_arg: Optional[str | Path] = None,
    ):
        self._models_arg = models_dir_arg
        self._modules_arg = modules_dir_arg
        self._engine_arg = engine_arg
        self.config: BasalamaConfig = resolve_config(models_dir_arg, modules_dir_arg, engine_arg)
        self.catalog: ModelCatalog = ModelCatalog(self.config)
        self.session: BasalamaEngineSession = BasalamaEngineSession(self.config, self.catalog)
        self.presets: PresetStore = PresetStore()
        self.cluster: ClusterCoordinator = ClusterCoordinator()

    def telemetry(self) -> dict[str, Any]:
        return collect_telemetry(self.config.models_dir, self.config.cache_dir, self.session.status())

    def reload_paths(
        self,
        *,
        models_dir: Optional[str] = None,
        modules_dir: Optional[str] = None,
        reset_models_dir: bool = False,
        reset_modules_dir: bool = False,
    ) -> dict[str, Any]:
        updates: dict[str, Optional[str]] = {}
        if models_dir is not None:
            p = Path(models_dir).expanduser().resolve()
            if not p.is_dir():
                raise ValueError(f"모델 폴더가 존재하지 않습니다: {p}")
            updates["models_dir"] = p.as_posix()
        elif reset_models_dir:
            updates["models_dir"] = None

        if modules_dir is not None:
            p = Path(modules_dir).expanduser().resolve()
            if not p.is_dir():
                raise ValueError(f"모듈 폴더가 존재하지 않습니다: {p}")
            updates["modules_dir"] = p.as_posix()
        elif reset_modules_dir:
            updates["modules_dir"] = None

        if updates:
            save_local_config(updates, LOCAL_CONFIG_PATH)

        self.config = resolve_config(self._models_arg, self._modules_arg, self._engine_arg)
        self.catalog = ModelCatalog(self.config)
        self.catalog.refresh()
        self.session.reload_config(self.config, self.catalog)
        return self.paths_info()

    def paths_info(self) -> dict[str, Any]:
        return {
            "local_config_path": str(LOCAL_CONFIG_PATH),
            "models_dir": str(self.config.models_dir),
            "models_dir_source": self.config.models_dir_source,
            "models_dir_exists": self.config.models_dir.is_dir(),
            "modules_dir": str(self.config.modules_dir),
            "modules_dir_source": self.config.modules_dir_source,
            "modules_dir_exists": self.config.modules_dir.is_dir(),
            "cache_dir": str(self.config.cache_dir),
            "engine_exe": str(self.config.default_engine_exe) if self.config.default_engine_exe else "",
            "engine_source": self.config.default_engine_source,
        }

    def local_model_view(self, model_id: str) -> dict[str, Any]:
        """Return model metadata + module library view for both /manager/ and in-chat model settings."""
        self.catalog.refresh()
        model = self.catalog.get(model_id)
        if not model:
            raise ValueError(f"모델을 찾을 수 없습니다: {model_id}")
        mv = view_modules(self.catalog, model)
        selected = dict(self.session.module_selections.get(model["id"], {}))
        default_engram = self.session.pick_default_engram(model) or "none"
        return {
            "model": model["id"],
            "info": model,
            "settings": {
                "engram-module": selected.get("engram-module", default_engram),
                "mmproj-module": selected.get("mmproj-module", "none"),
                "mtp-module": selected.get("mtp-module", "none"),
                "rank-module": selected.get("rank-module", "none"),
            },
            "modules": mv,
            "status": self.session.status(),
        }

    def application_model_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        model_id = str(payload.get("model") or "").removeprefix("illama/").removeprefix("basalama/")
        settings = payload.get("settings") or {}
        if not isinstance(settings, dict):
            raise ValueError("settings must be an object")
        self.catalog.refresh()
        model = self.catalog.get(model_id)
        if not model:
            raise ValueError(f"모델을 찾을 수 없습니다: {model_id}")

        clean_opts: dict[str, Optional[str]] = {}
        for key in ("engram-module", "mmproj-module", "mtp-module", "rank-module"):
            if key in settings and settings[key] not in (None, "", "none", "auto"):
                clean_opts[key] = str(settings[key])

        validate_selection(self.catalog, model, clean_opts, allow_unchecked=False)
        self.session.module_selections[model["id"]] = {k: v for k, v in clean_opts.items() if v}
        return self.local_model_view(model["id"])

    def close(self) -> None:
        self.session.unload()
