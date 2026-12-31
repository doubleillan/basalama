"""Unified controller connecting basalama's config, catalog, modules, presets, cluster, and Basalt engine session.

Implements the exact `local_model_view` / `application_model_settings` schema expected by
the ported illama chat GUI (`app/chat/illama_chat.py` + `web/inference-network.js`), so KV cache,
context, batch, threads, speculative drafting, and module pickers all render and persist cleanly.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Optional

from .catalog import ModelCatalog
from .chat_vision import PROJECTORS, vision_config
from .cluster import ClusterCoordinator
from .config import (
    DEFAULT_MODELS_DIR,
    LOCAL_CONFIG_PATH,
    LOCAL_DIR,
    BasalamaConfig,
    ensure_model_layout,
    resolve_config,
    save_local_config,
)
from .engine_session import BasalamaEngineSession, resolve_basalt_kv
from .modules import library as module_library, register_projector, validate_selection, view as view_modules
from .monitor import collect_telemetry
from .presets import PresetStore

MODEL_SETTINGS_PATH = LOCAL_DIR / "model_settings.json"
BASALT_KV_TYPES = ["fp16", "int8", "q5_1", "q4_0", "nvfp4", "fp8"]
BASALT_KV_TYPES_BY_ARCH = {
    "deepseek41": ["fp16", "fp8"],
    "gemma4": ["fp16", "fp8"],
    "museglimmer": ["fp16", "fp8", "int8", "nvfp4"],
    "qwen35": ["fp16", "int8", "q5_1", "nvfp4"],
    "qwen35moe": ["fp16", "int8", "q5_1", "nvfp4"],
    "qwen4exp": ["fp16", "int8", "q5_1", "q4_0", "nvfp4"],
}


def unsupported_controls(arch):
    keys = {"prefill-mode", "prefill-async", "ubatch"}
    if arch != "qwen4exp":
        keys.update(("batch", "batch-auto", "threads"))
    if arch not in PROJECTORS:
        keys.update(("mmproj-device", "mmproj-load-mode", "mmproj-threads"))
    return keys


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
        self.catalog.projector_registry = MODEL_SETTINGS_PATH.with_name("mmproj-bindings.json")
        self.session: BasalamaEngineSession = BasalamaEngineSession(self.config, self.catalog)
        self.session.saved_settings_getter = self.get_saved_model_settings
        self.presets: PresetStore = PresetStore()
        self.cluster: ClusterCoordinator = ClusterCoordinator()
        self._model_settings: dict[str, dict[str, Any]] = self._load_model_settings()

        # Sync any previously saved module selections into the session
        for mid, opts in self._model_settings.items():
            mods = {k: str(opts[k]) for k in ("engram-module", "mmproj-module", "mtp-module", "dflash-module", "dspark-module", "rank-module") if opts.get(k) not in (None, "", "none", "auto")}
            if mods:
                self.session.module_selections[mid] = mods

    def _load_model_settings(self) -> dict[str, dict[str, Any]]:
        if not MODEL_SETTINGS_PATH.is_file():
            return {}
        try:
            data = json.loads(MODEL_SETTINGS_PATH.read_text(encoding="utf-8-sig"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_model_settings(self) -> None:
        MODEL_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = MODEL_SETTINGS_PATH.with_name(f"{MODEL_SETTINGS_PATH.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps(self._model_settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(MODEL_SETTINGS_PATH)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def get_saved_model_settings(self, model_id: str) -> dict[str, Any]:
        return dict(self._model_settings.get(model_id, {}))

    def telemetry(self) -> dict[str, Any]:
        return collect_telemetry(self.config.models_dir, self.config.cache_dir, self.session.status())

    def reload_paths(
        self,
        *,
        models_dir: Optional[str] = None,
        modules_dir: Optional[str] = None,
        extra_models_dirs: Optional[list[str]] = None,
        extra_modules_dirs: Optional[list[str]] = None,
        reset_models_dir: bool = False,
        reset_modules_dir: bool = False,
        create_missing: bool = False,
    ) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        if models_dir is not None:
            p = Path(models_dir).expanduser().resolve()
            if not p.is_dir():
                if create_missing:
                    p.mkdir(parents=True, exist_ok=True)
                else:
                    raise ValueError(f"모델 폴더가 존재하지 않습니다: {p}")
            updates["models_dir"] = p.as_posix()
        elif reset_models_dir:
            updates["models_dir"] = None

        if modules_dir is not None:
            p = Path(modules_dir).expanduser().resolve()
            if not p.is_dir():
                if create_missing:
                    p.mkdir(parents=True, exist_ok=True)
                else:
                    raise ValueError(f"모듈 폴더가 존재하지 않습니다: {p}")
            updates["modules_dir"] = p.as_posix()
        elif reset_modules_dir:
            updates["modules_dir"] = None

        if extra_models_dirs is not None:
            if not isinstance(extra_models_dirs, list):
                raise ValueError("추가 모델 폴더 목록 형식이 올바르지 않습니다.")
            cleaned: list[str] = []
            seen: set[str] = set()
            for raw in extra_models_dirs:
                s = str(raw or "").strip()
                if not s:
                    continue
                p = Path(s).expanduser().resolve()
                if not p.is_dir():
                    if create_missing:
                        p.mkdir(parents=True, exist_ok=True)
                    else:
                        raise ValueError(f"추가 모델 폴더가 존재하지 않습니다: {p}")
                key = p.as_posix().lower()
                if key not in seen:
                    seen.add(key)
                    cleaned.append(p.as_posix())
            updates["extra_models_dirs"] = cleaned

        if extra_modules_dirs is not None:
            if not isinstance(extra_modules_dirs, list):
                raise ValueError("추가 모듈 폴더 목록 형식이 올바르지 않습니다.")
            cleaned_mod: list[str] = []
            seen_mod: set[str] = set()
            for raw in extra_modules_dirs:
                s = str(raw or "").strip()
                if not s:
                    continue
                p = Path(s).expanduser().resolve()
                if not p.is_dir():
                    if create_missing:
                        p.mkdir(parents=True, exist_ok=True)
                    else:
                        raise ValueError(f"추가 모듈 폴더가 존재하지 않습니다: {p}")
                key = p.as_posix().lower()
                if key not in seen_mod:
                    seen_mod.add(key)
                    cleaned_mod.append(p.as_posix())
            updates["extra_modules_dirs"] = cleaned_mod

        if updates:
            save_local_config(updates, LOCAL_CONFIG_PATH)

        self.config = resolve_config(self._models_arg, self._modules_arg, self._engine_arg)
        if create_missing:
            ensure_model_layout(self.config.models_dir, self.config.modules_dir)
        self.catalog = ModelCatalog(self.config)
        self.catalog.projector_registry = MODEL_SETTINGS_PATH.with_name("mmproj-bindings.json")
        self.catalog.refresh()
        module_library(self.catalog, refresh=True)
        self.session.reload_config(self.config, self.catalog)
        return self.paths_info()

    def init_standalone_layout(self, *, reset_to_default: bool = False) -> dict[str, Any]:
        """Create `./models` and its `attachments/` subfolders while preserving extra roots."""
        ensure_model_layout(DEFAULT_MODELS_DIR, DEFAULT_MODELS_DIR / "attachments")
        return self.reload_paths(
            reset_models_dir=reset_to_default,
            reset_modules_dir=reset_to_default,
            create_missing=True,
        )

    def paths_info(self) -> dict[str, Any]:
        return {
            "local_config_path": str(LOCAL_CONFIG_PATH),
            "default_models_dir": str(DEFAULT_MODELS_DIR),
            "models_dir": str(self.config.models_dir),
            "models_dir_source": self.config.models_dir_source,
            "models_dir_exists": self.config.models_dir.is_dir(),
            "extra_models_dirs": [str(p) for p in self.config.extra_models_dirs],
            "all_models_dirs": [str(p) for p in self.config.all_models_dirs],
            "modules_dir": str(self.config.modules_dir),
            "modules_dir_source": self.config.modules_dir_source,
            "modules_dir_exists": self.config.modules_dir.is_dir(),
            "extra_modules_dirs": [str(p) for p in self.config.extra_modules_dirs],
            "all_modules_dirs": [str(p) for p in self.config.all_modules_dirs],
            "cache_dir": str(self.config.cache_dir),
            "engine_exe": str(self.config.default_engine_exe) if self.config.default_engine_exe else "",
            "engine_source": self.config.default_engine_source,
        }

    def local_model_view(self, model_id: str) -> dict[str, Any]:
        """Return full illama-compatible model settings & module view for both chat dialog and /manager/."""
        model = self.catalog.get(model_id)
        if not model:
            self.catalog.refresh()
            model = self.catalog.get(model_id)
        if not model:
            raise ValueError(f"모델을 찾을 수 없습니다: {model_id}")

        mv = view_modules(self.catalog, model)
        own = dict(self._model_settings.get(model["id"], {}))
        default_engram_id = self.session.pick_default_engram(model) or ("embedded" if model.get("engram_embedded") else "none")
        default_engram_label = next((r["label"] for r in mv["engram"] if r["id"] == default_engram_id), "없음")
        muse = model.get("arch") == "museglimmer"
        native_pack = model.get("arch") in ("deepseek41", "museglimmer") and model.get("format") == "basalt-pack"
        embedded_dspark = native_pack and model.get("dspark_embedded") is True
        plain_lookup = not embedded_dspark and (model.get("arch") != "deepseek41" or native_pack)

        vision = model["arch"] in PROJECTORS
        chunked = model["arch"] == "qwen4exp"
        unsupported = unsupported_controls(model["arch"])
        projector = next((row for row in mv["mmproj"] if row["id"] == own.get("mmproj-module")), None)
        # Annotate modules dict with exact fields expected by illama's chat settings dialog
        rank_rows = [{"id": "auto", "label": "자동 / 기존 설정", "compatibility": "compatible", "reason": ""}] + list(mv["rank"])
        all_draft = list(mv["mtp"])
        mtp_rows = [r for r in all_draft if r.get("method") == "mtp"]
        dflash_rows = [r for r in all_draft if r.get("method") == "dflash"]
        if model.get("dflash_embedded"):
            dflash_rows = [{"id": "embedded", "label": "내장 DFlash 2 (본체 포함)", "method": "dflash",
                            "compatibility": "compatible", "reason": "본체에 내장된 DFlash 2 드래프터"}, *dflash_rows]
        dspark_rows = [r for r in all_draft if r.get("method") == "dspark"]
        if model.get("dspark_embedded"):
            dspark_rows = [{"id": "embedded", "label": "내장 DSpark (본체 포함)", "method": "dspark",
                            "compatibility": "compatible", "reason": "본체에 내장된 DSpark 드래프터"}, *dspark_rows]
        default_dflash = "embedded" if model.get("dflash_embedded") else "none"
        default_dspark = "embedded" if model.get("dspark_embedded") and own.get("dspark") is True else "none"
        modules_view = {
            **mv,
            "mtp": mtp_rows,
            "dflash": dflash_rows,
            "dspark": dspark_rows,
            "rank": rank_rows,
            "supported": True,
            "mtp_supported": not native_pack,
            "mmproj_supported": vision,
            "engram_supported": not native_pack,
            "note": "",
            "default_rank": "auto",
            "current_rank": "자동",
            "default_mtp": "none",
            "default_dflash": default_dflash,
            "default_dspark": default_dspark,
            "default_mmproj": "none",
            "default_engram": default_engram_id,
            "current_mtp": "내장 MTP" if model.get("mtp") else "없음",
            "current_mmproj": projector["label"] if projector else "없음",
            "current_engram": "내장 Engram" if native_pack and not muse else default_engram_label,
            "mmproj_registration_supported": vision,
            "mmproj_devices": (["cuda"] if model["arch"] == "gemma4" else ["cpu", "cuda"]) if vision else [],
            "default_mmproj_device": "cuda",
            "mmproj_threads_shared": False,
            "mmproj_load_modes": ["sequential", "resident"] if vision else [],
            "default_mmproj_load_mode": "sequential",
        }

        eff_kv = str(own.get("kv-cache") or "fp16")
        eff_kv_v = str(own.get("kv-cache-v") or "")
        eff_ctx = int(own.get("context") or 16384)
        eff_batch = int(own.get("batch") or 512)
        eff_settings = {
            "context": eff_ctx,
            "kv-cache": eff_kv,
            "kv-cache-v": eff_kv_v,
            **({"batch": eff_batch} if chunked else {}),
            "parallel-slots": 1,
            "cache-storage": str(own.get("cache-storage") or "ram"),
            "engram-module": own.get("engram-module", default_engram_id),
            "mmproj-module": own.get("mmproj-module", "none"),
            "mtp-module": own.get("mtp-module", "none"),
            "dflash-module": own.get("dflash-module", default_dflash),
            "dspark-module": own.get("dspark-module", default_dspark),
            "rank-module": own.get("rank-module", "auto"),
            **own,
        }

        arch_kv_types = list(BASALT_KV_TYPES_BY_ARCH.get(str(model.get("arch") or ""), BASALT_KV_TYPES))
        st = self.session.status()
        return {
            "engine_kind": "llama",
            "controls": {
                "context": True,
                "kv_cache": True,
                "kv_cache_v": True,
                "draft": True,
                "draft_max": True,
                "batch": chunked,
                "ubatch": False,
                "batch_auto": chunked,
                "prefill_async": False,
                "prefill_mode": False,
                "threads": chunked,
                "chat_template": model.get("format") != "basalt-pack" and model["arch"] != "deepseek41",
                "ram_margin": True,
                "cache_storage": True,
            },
            "cache_storage_types": ["ram", "vram"],
            "model": model["id"],
            "info": model,
            "saved": own,
            "unsupported_saved": sorted(unsupported.intersection(own)),
            "settings": eff_settings,
            "modules": modules_view,
            "native": False,
            "preset": False,
            "effective_threads": own.get("threads"),
            "draft": bool(model.get("dflash_embedded")) if muse else plain_lookup,
            "dflash_embedded": bool(model.get("dflash_embedded")),
            "mtp": bool(model.get("mtp")),
            "dspark": embedded_dspark,
            "draft_max": 8 if embedded_dspark else (model.get("dflash_block_size") or 16),
            "kv_v": str(model.get("arch") or "") not in ("deepseek41", "gemma4", "museglimmer"),
            "expert_prediction": model.get("arch") == "qwen4exp",
            "context_length": model.get("context_length"),
            "kv_types": arch_kv_types,
            "loaded": bool(st.get("loaded") and st.get("model") == model["id"]),
            "status": st,
        }

    def application_model_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        model_id = str(payload.get("model") or "").removeprefix("illama/").removeprefix("basalama/")
        settings = payload.get("settings") or {}
        if not isinstance(settings, dict):
            raise ValueError("settings must be an object")
        model = self.catalog.get(model_id)
        if not model:
            self.catalog.refresh()
            model = self.catalog.get(model_id)
        if not model:
            raise ValueError(f"모델을 찾을 수 없습니다: {model_id}")

        if "dspark" in settings and settings["dspark"] not in (None, ""):
            if type(settings["dspark"]) is not bool:
                raise ValueError("DSpark 설정은 켜기 또는 끄기여야 합니다.")
            if settings["dspark"] and not model.get("dspark_embedded"):
                raise ValueError("DSpark에는 드래프터가 내장된 DeepSeek .basalt 팩이 필요합니다.")

        # Enforce mutual exclusion across mtp-module / dflash-module / dspark-module
        draft_keys = ("mtp-module", "dflash-module", "dspark-module")
        active_draft_key = None
        prev_saved = self._model_settings.get(model["id"], {})
        for dk in draft_keys:
            if dk in settings and settings[dk] not in (None, "", "none") and settings[dk] != prev_saved.get(dk):
                active_draft_key = dk
        if active_draft_key is None:
            for dk in draft_keys:
                if dk in settings and settings[dk] not in (None, "", "none"):
                    active_draft_key = dk
                    break
        if active_draft_key is not None:
            settings = dict(settings)
            for dk in draft_keys:
                if dk != active_draft_key:
                    settings[dk] = "none"

        # Validate explicit module selections
        clean_mods: dict[str, Optional[str]] = {}
        for key in ("engram-module", "mmproj-module", "mtp-module", "rank-module"):
            if key in settings and settings[key] not in (None, "", "none", "auto"):
                clean_mods[key] = str(settings[key])
        for dk in ("dflash-module", "dspark-module"):
            val = settings.get(dk)
            if val not in (None, "", "none", "auto", "embedded"):
                clean_mods["mtp-module"] = str(val)

        selected = validate_selection(self.catalog, model, clean_mods, allow_unchecked=False)

        # Persist all execution settings (kv-cache, context, batch, threads, modules, etc.)
        merged = dict(self._model_settings.get(model["id"], {}))
        for k, v in settings.items():
            if v is None or v == "":
                merged.pop(k, None)
            else:
                merged[k] = v
        if model.get("arch") == "museglimmer":
            block = model.get("dflash_block_size") or 0
            ext_df = merged.get("dflash-module") not in (None, "", "none", "embedded")
            if merged.get("draft") is True and not block and not ext_df:
                raise ValueError("이 Muse 모델에는 내장 DFlash 2가 없습니다. 외부 DFlash 모듈을 선택하십시오.")
            cap = block or (16 if ext_df else 0)
            maximum = merged.get("draft-max", cap)
            if cap and (type(maximum) is not int or not 2 <= maximum <= cap):
                raise ValueError(f"Muse DFlash 2 검증 단계는 2~{cap} 사이 정수여야 합니다.")
        if model.get("dspark_embedded") and merged.get("dspark") is True:
            maximum = merged.get("draft-max", 4)
            if type(maximum) is not int or not 2 <= maximum <= 8:
                raise ValueError("내장 DSpark의 검증 단계는 2~8 사이 정수여야 합니다.")
        if merged.get("kv-cache") or merged.get("kv-cache-v"):
            resolve_basalt_kv(
                str(model.get("arch") or ""),
                str(merged.get("kv-cache") or "fp16"),
                str(merged.get("kv-cache-v") or "") or None,
            )
        mid = model["id"]
        previous = self._model_settings.get(mid, {})
        for key in unsupported_controls(model["arch"]):
            if key in merged and merged[key] != previous.get(key):
                raise ValueError(f"이 모델의 Basalt 단독 실행에서 지원하지 않는 설정입니다: {key}")
        for key, maximum in (("batch", 4096), ("threads", 256)):
            if key in merged and (type(merged[key]) is not int or not 1 <= merged[key] <= maximum):
                raise ValueError(f"{key}: 1~{maximum} 정수가 필요합니다.")
        from .named_cache import cache_options
        cache_options(merged)
        if type(merged.get("batch-auto", False)) is not bool:
            raise ValueError("자동 배치 설정은 켜기 또는 끄기여야 합니다.")
        if merged.get("chat-template", "native") not in ("native", "gguf") or (
                merged.get("chat-template") == "gguf" and model["arch"] == "deepseek41"):
            raise ValueError("지원하지 않는 채팅 템플릿입니다.")
        if model["arch"] in PROJECTORS:
            vision_config(model["arch"], merged.get("mmproj-module") or "none",
                          self.config.default_engine_exe or Path("basalt"), merged)
        registration = {}
        if "mmproj" in selected:
            binding = register_projector(self.catalog, model, selected["mmproj"])
            registration["module_registration"] = {"kind": "mmproj", **binding}
        if previous == merged:
            return {**self.local_model_view(mid), **registration, "reload": False,
                    "reload_pending": mid in self.session.pending_settings}
        self._model_settings[mid] = merged
        try:
            self._save_model_settings()
        except OSError:
            self._model_settings[mid] = previous
            raise

        self.session.module_selections[model["id"]] = {
            k: str(merged[k]) for k in ("engram-module", "mmproj-module", "mtp-module", "dflash-module", "dspark-module", "rank-module")
            if merged.get(k) not in (None, "", "none", "auto")
        }

        st = self.session.status()
        reload = False
        _RUNTIME_ONLY_KEYS = frozenset({"tps-limit"})
        prev_reload = {k: v for k, v in previous.items() if k not in _RUNTIME_ONLY_KEYS}
        curr_reload = {k: v for k, v in merged.items() if k not in _RUNTIME_ONLY_KEYS}
        if prev_reload != curr_reload and st.get("model") == mid and (st.get("loaded") or st.get("phase") == "loading"):
            reload = self.session.settings_changed(mid, payload.get("defer_reload"))
        result = self.local_model_view(mid)
        result.update(reload=reload, reload_pending=mid in self.session.pending_settings)
        result.update(registration)
        return result

    def close(self) -> None:
        self.session.unload()
