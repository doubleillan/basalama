"""Expose saved split settings through the shared chat settings contract."""
from . import modules, preset_chat, split_engram, split_rank, stage_model

_ALLOWED_ENGINE_KEYS = {
    "kv-cache", "kv-cache-v", "batch", "ubatch", "batch-auto", "prefill-mode", "moe-tier",
    "threads", "expert-prediction", "mmproj-device", "mmproj-load-mode",
    "mtp-module", "dflash-module", "dspark-module", "mmproj-module", "engram-module", "rank-module",
    "draft", "draft-max",
}


def _preset(app, route):
    if not route.startswith(preset_chat.PREFIX):
        raise ValueError("분산 프리셋을 선택하십시오.")
    key = route.removeprefix(preset_chat.PREFIX)
    preset = next((v for v in app.presets.list_presets() if v.get("id") == key), None)
    return preset, preset_chat.layout(app, preset)


def _engram_choices(app, plan):
    model = app.catalog.get(plan.model)
    out = []
    if isinstance(model, dict) and model.get("engram_embedded"):
        out.append({"id": "embedded", "label": "내장 Engram (본체 포함)"})
    out.extend(
        {"id": row["id"], "label": row["label"]}
        for row in modules.library(app.catalog).get("engram", [])
        if row.get("method") == "ple-gguf" and modules.check_engram_compatibility(model, row)[0] == "compatible"
    )
    return out


def _has_front_engram(app, plan):
    try:
        split_engram.selector({"engram": ["asset:" + "0" * 24]}, {}, app.catalog.get(plan.model), plan.cut)
    except split_engram.SplitEngramError:
        return False
    return True


def _has_front_rank(app, plan):
    try:
        split_rank.selector({"expert_rank": "rank:" + "0" * 24}, {}, app.catalog.get(plan.model))
    except split_rank.SplitRankError:
        return False
    return True


def _rank_choices(app, plan):
    model = app.catalog.get(plan.model)
    return [{"id": r["id"], "label": r["label"]} for r in modules.library(app.catalog).get("rank", [])
            if r.get("layers") == plan.layers and modules.check_rank_compatibility(model, r)[0] == "compatible"]


def _target(plan, options, current):
    choices = [{"id": "auto", "label": "자동"}, *options]
    if current not in {row["id"] for row in choices}:
        choices.append({"id": "missing", "label": "이전 선택 · 목록 확인 필요"})
        current = "missing"
    return dict(pc="local", pc_name="이 PC", layer_label=f"0–{plan.cut - 1}층",
                options=choices, current=current, allow_none=False)


def _strip_paths(rows):
    return [{k: v for k, v in r.items() if k != "path"} for r in rows]


def view(app, route):
    preset, plan = _preset(app, route)
    model = app.catalog.get(plan.model) or {}
    nodes = {n.get("id"): n.get("name") for n in app.cluster.list_nodes() if isinstance(n, dict)}
    first_row = preset["layout_rows"][0]
    first_pc_id = first_row.get("pc") or "local"
    first_pc = "이 PC" if first_pc_id == "local" else (nodes.get(first_pc_id) or first_pc_id)
    last_row = preset["layout_rows"][-1]
    last_pc_id = last_row.get("pc") or "local"
    last_pc = "이 PC" if last_pc_id == "local" else (nodes.get(last_pc_id) or "후단")
    local_rows = [r for r in preset["layout_rows"] if r.get("pc") == "local"]
    front = local_rows[0] if local_rows else first_row
    chosen_engram = (front.get("engram") or [None])[0]
    chosen_rank = front.get("expert_rank")

    remote_cache: dict[str, dict | None] = {}
    def _remote_mods(pid: str) -> dict | None:
        if pid == "local":
            return None
        if pid not in remote_cache:
            fn = getattr(app, "remote_module_assets", None)
            if callable(fn):
                try:
                    remote_cache[pid] = fn(pid)
                except Exception:
                    remote_cache[pid] = None
            else:
                remote_cache[pid] = None
        return remote_cache[pid]

    # Build module view querying the PC that actually owns the layer for each module.
    if hasattr(app, "local_model_view") and callable(app.local_model_view):
        solo = app.local_model_view(plan.model)
        solo_mods = dict(solo.get("modules") or {})
        saved_eng = preset.get("engine_settings") or {}
        saved_mtp = saved_eng.get("mtp-module") or "none"
        saved_dflash = saved_eng.get("dflash-module") or "none"
        saved_dspark = saved_eng.get("dspark-module") or "none"
        mtp_enabled = plan.arch == "qwen4exp"
        mtp_offline = False
        if last_pc_id == "local":
            mtp_rows = _strip_paths(solo_mods.get("mtp") or [])
            dflash_rows = _strip_paths(solo_mods.get("dflash") or [])
            dspark_rows = _strip_paths(solo_mods.get("dspark") or [])
        else:
            rmods = _remote_mods(last_pc_id)
            if isinstance(rmods, dict) and isinstance(rmods.get("mtp"), list):
                def _pick_draft(method_name: str):
                    out = []
                    for r in rmods["mtp"]:
                        if r.get("method") != method_name or not (r.get("filename") or r.get("id")):
                            continue
                        compat = "compatible"
                        reason = f"{last_pc} 보유"
                        if method_name == "mtp" and plan.arch == "qwen4exp":
                            r_arch = r.get("arch")
                            r_fmt = r.get("mtp_expert_format")
                            is_q2 = r_arch == "qwen4exp-mtp" and (not r_fmt or r_fmt == "q2_0")
                            is_q8 = r_arch == "qwen4exp" and int(r.get("mtp", 1) or 0) >= 1
                            if r_arch and not (is_q2 or is_q8):
                                compat = "incompatible"
                                reason = "Basalt Qwen4Exp MTP는 qwen4exp-mtp(Q2_0) 또는 qwen4exp(Q8_0) MTP만 지원합니다"
                        out.append({
                            "id": r.get("filename") or r.get("id") or "",
                            "label": r.get("label") or r.get("filename") or "",
                            "compatibility": compat,
                            "reason": reason,
                        })
                    return out
                mtp_rows = _pick_draft("mtp")
                dflash_rows = _pick_draft("dflash")
                dspark_rows = _pick_draft("dspark")
            else:
                mtp_offline = True
                mtp_rows, dflash_rows, dspark_rows = [], [], []
        if saved_mtp not in ("none", "", "auto") and not any(r.get("id") == saved_mtp for r in mtp_rows):
            mtp_rows = [*mtp_rows, {"id": saved_mtp, "label": saved_mtp, "compatibility": "compatible", "reason": ""}]
        if saved_dflash not in ("none", "", "auto") and not any(r.get("id") == saved_dflash for r in dflash_rows):
            dflash_rows = [*dflash_rows, {"id": saved_dflash, "label": saved_dflash, "compatibility": "compatible", "reason": ""}]
        if saved_dspark not in ("none", "", "auto") and not any(r.get("id") == saved_dspark for r in dspark_rows):
            dspark_rows = [*dspark_rows, {"id": saved_dspark, "label": saved_dspark, "compatibility": "compatible", "reason": ""}]

        mmproj_offline = False
        if first_pc_id == "local":
            mmproj_rows = _strip_paths(solo_mods.get("mmproj") or [])
        else:
            fmods = _remote_mods(first_pc_id)
            if isinstance(fmods, dict) and isinstance(fmods.get("mmproj"), list):
                mmproj_rows = [
                    {"id": r.get("filename") or r.get("id") or "", "label": r.get("label") or r.get("filename") or "",
                     "compatibility": "compatible", "reason": f"{first_pc} 보유"}
                    for r in fmods["mmproj"] if (r.get("filename") or r.get("id"))
                ]
            else:
                mmproj_offline = True
                mmproj_rows = []

        public = {
            "mtp": mtp_rows,
            "dflash": dflash_rows,
            "dspark": dspark_rows,
            "mmproj": mmproj_rows,
            "engram": _strip_paths(solo_mods.get("engram") or []),
            "rank": _strip_paths(solo_mods.get("rank") or []),
            "current_mtp_id": saved_mtp,
            "current_dflash_id": saved_dflash,
            "current_dspark_id": saved_dspark,
            "default_mtp": solo_mods.get("default_mtp", "none"),
            "default_dflash": "none",
            "default_dspark": "none",
            "default_mmproj": solo_mods.get("default_mmproj", "none"),
            "default_engram": chosen_engram or solo_mods.get("default_engram", "none"),
            "default_rank": chosen_rank or solo_mods.get("default_rank", "auto"),
            "mmproj_devices": solo_mods.get("mmproj_devices", ["cpu", "cuda"]),
            "default_mmproj_device": solo_mods.get("default_mmproj_device", "cuda"),
            "mmproj_load_modes": solo_mods.get("mmproj_load_modes", ["sequential", "resident"]),
            "default_mmproj_load_mode": solo_mods.get("default_mmproj_load_mode", "sequential"),
        }
        last_target_base = {"pc_name": last_pc, "layer_label": f"{last_row['start']}–{last_row['end'] - 1}층", "offline": mtp_offline}
        if mtp_enabled:
            public["mtp_target"] = {**last_target_base, "disabled": False}
        public["dflash_target"] = {**last_target_base, "disabled": True}
        public["dspark_target"] = {**last_target_base, "disabled": True}
        if mmproj_rows and not model.get("vision_embedded"):
            public["mmproj_target"] = {
                "pc_name": first_pc, "layer_label": f"{first_row['start']}–{first_row['end'] - 1}층",
                "disabled": True, "offline": mmproj_offline,
            }
        unified_modules = False
    else:
        public = {
            "mtp": [{"id": "none", "label": "분산 미지원"}],
            "mtp_target": {"pc_name": last_pc, "layer_label": f"{last_row['start']}–{last_row['end'] - 1}층", "disabled": True},
        }
        unified_modules = False

    if local_rows and local_rows[0].get("start") == 0 and _has_front_engram(app, plan):
        public["engram_targets"] = [_target(plan, _engram_choices(app, plan), chosen_engram or "auto")]
    if _has_front_rank(app, plan):
        local_rank_opts = _rank_choices(app, plan)
        seen_pcs = []
        pc_rows: dict[str, list[dict]] = {}
        for r in preset["layout_rows"]:
            pid = r.get("pc") or "local"
            if pid not in pc_rows:
                seen_pcs.append(pid)
                pc_rows[pid] = []
            pc_rows[pid].append(r)
        targets = []
        for pid in seen_pcs:
            rlist = pc_rows[pid]
            pc_name = "이 PC" if pid == "local" else (nodes.get(pid) or pid)
            layer_label = ", ".join(f"{r['start']}–{r['end'] - 1}층" for r in rlist)
            cur = next((r.get("expert_rank") for r in rlist if r.get("expert_rank")), None) or "auto"
            offline = False
            if pid == "local":
                opts_for_pc = local_rank_opts
            else:
                rmods = _remote_mods(pid)
                if isinstance(rmods, dict) and isinstance(rmods.get("rank"), list):
                    opts_for_pc = [{"id": r["id"], "label": r.get("label") or r["id"]}
                                   for r in rmods["rank"] if r.get("id")]
                else:
                    offline = True
                    opts_for_pc = []
            choices = [{"id": "auto", "label": "자동"}, *opts_for_pc]
            if cur not in {c["id"] for c in choices}:
                choices.append({"id": cur, "label": cur})
            targets.append(dict(pc=pid, pc_name=pc_name, layer_label=layer_label,
                                options=choices, current=cur, allow_none=False, offline=offline))
        public["rank_targets"] = targets

    kv = getattr(plan, "kv_cache", "fp16")
    kv_k, kv_v = stage_model.split_kv_cache(kv)
    kv_types = stage_model.kv_types_for_ui(model)
    if kv_k not in kv_types:
        kv_types = [kv_k, *kv_types]
    if kv_v and kv_v not in kv_types:
        kv_types = [*kv_types, kv_v]
    saved_engine = dict(preset.get("engine_settings") or {})
    if chosen_engram:
        saved_engine["engram-module"] = chosen_engram
    if chosen_rank:
        saved_engine["rank-module"] = chosen_rank
    kv_fields = {"kv-cache": kv_k}
    if kv_v:
        kv_fields["kv-cache-v"] = kv_v
    split_res = getattr(getattr(app, "session", None), "_split_resident", None)
    is_loaded = isinstance(split_res, dict) and split_res.get("model_id") == plan.model
    return {
        "route_model": route,
        "model": plan.model,
        "loaded": bool(is_loaded),
        "native": True,
        "draft": model.get("arch") == "qwen4exp",
        "draft_max": 15,
        "kv_v": stage_model.supports_split_kv(model),
        "expert_prediction": model.get("arch") == "qwen4exp",
        "kv_types": kv_types,
        "settings": {**kv_fields, **saved_engine},
        "saved": {**kv_fields, **saved_engine},
        "preset_settings": {"distributed": True, "locked_engine": False, "unified_modules": unified_modules},
        "modules": public,
    }


def save(app, route, settings):
    preset, plan = _preset(app, route)
    if not isinstance(settings, dict) or not settings:
        raise ValueError("이 분산 프리셋에서는 지원되는 설정만 변경할 수 있습니다.")
    unknown = set(settings) - (_ALLOWED_ENGINE_KEYS | {"distributed_modules"})
    if unknown:
        raise ValueError("이 분산 프리셋에서는 지원되는 설정만 변경할 수 있습니다.")
    model = app.catalog.get(plan.model)
    rows = [dict(row) for row in preset["layout_rows"]]
    local_idx = next((i for i, r in enumerate(rows) if r.get("pc") == "local"), 0)
    new_kv = preset.get("kv", "fp16")
    engine_settings = dict(preset.get("engine_settings") or {})

    if "kv-cache" in settings or "kv-cache-v" in settings:
        cur_k, cur_v = stage_model.split_kv_cache(new_kv)
        eff_k = settings["kv-cache"] if "kv-cache" in settings else cur_k
        eff_v = settings["kv-cache-v"] if "kv-cache-v" in settings else cur_v
        new_kv = stage_model.resolve_kv_cache(model, eff_k, eff_v or None)

    def _apply_engram(value):
        if value in ("auto", "none", "", "embedded"):
            rows[local_idx].pop("engram", None)
        else:
            split_engram.apply(app.catalog, model, value, plan.cut)
            rows[local_idx]["engram"] = [value]

    def _apply_rank(value):
        if value in ("auto", "none", ""):
            rows[local_idx].pop("expert_rank", None)
        else:
            if split_rank.resolve(app.catalog, model, value) is None:
                raise ValueError("호환되는 로컬 전문가 랭크를 선택하십시오.")
            rows[local_idx]["expert_rank"] = value

    if "engram-module" in settings:
        if not isinstance(settings["engram-module"], str):
            raise ValueError("앞단 Engram 선택을 확인하십시오.")
        _apply_engram(settings["engram-module"])
    if "rank-module" in settings:
        if not isinstance(settings["rank-module"], str):
            raise ValueError("앞단 전문가 랭크 선택을 확인하십시오.")
        _apply_rank(settings["rank-module"])

    if "distributed_modules" in settings:
        groups = settings["distributed_modules"]
        if not isinstance(groups, dict) or not groups or not set(groups) <= {"engram", "rank", "mtp", "dflash", "dspark", "mmproj"}:
            raise ValueError("이 분산 프리셋에서는 지원되는 모듈만 변경할 수 있습니다.")
        if "mmproj" in groups:
            mm_val = groups["mmproj"]
            if not isinstance(mm_val, str):
                raise ValueError("앞단 이미지 모듈 선택을 확인하십시오.")
            engine_settings["mmproj-module"] = "none" if mm_val in ("", "none", "auto") else mm_val
        for dk in ("mtp", "dflash", "dspark"):
            if dk in groups:
                val = groups[dk]
                if not isinstance(val, str):
                    raise ValueError(f"후단 {dk.upper()} 선택을 확인하십시오.")
                if val in ("", "none", "auto"):
                    engine_settings[f"{dk}-module"] = "none"
                else:
                    engine_settings[f"{dk}-module"] = val
                    for other in ("mtp", "dflash", "dspark"):
                        if other != dk:
                            engine_settings[f"{other}-module"] = "none"
        if "engram" in groups:
            choices = groups["engram"]
            if (not _has_front_engram(app, plan) or not isinstance(choices, dict) or set(choices) != {"local"}
                    or not isinstance(choices["local"], str)):
                raise ValueError("앞단 Engram 선택을 확인하십시오.")
            _apply_engram(choices["local"])
        if "rank" in groups:
            choices = groups["rank"]
            valid_pcs = {r.get("pc") or "local" for r in rows}
            if (not _has_front_rank(app, plan) or not isinstance(choices, dict)
                    or not set(choices) <= valid_pcs
                    or any(not isinstance(v, str) for v in choices.values())):
                raise ValueError("전문가 랭크 선택을 확인하십시오.")
            for pc_id, val in choices.items():
                if pc_id == "local":
                    _apply_rank(val)
                else:
                    for r in rows:
                        if r.get("pc") == pc_id:
                            if val in ("auto", "none", ""):
                                r.pop("expert_rank", None)
                            else:
                                r["expert_rank"] = val

    for key in _ALLOWED_ENGINE_KEYS - {"kv-cache", "kv-cache-v", "engram-module", "rank-module"}:
        if key in settings:
            val = settings[key]
            if val in (None, ""):
                engine_settings.pop(key, None)
            else:
                engine_settings[key] = val

    # An unchanged selection can be retained while the rear is offline. New
    # selections must be available on the PC that owns the output layer.
    mtp = engine_settings.get("mtp-module")
    if mtp not in (None, "", "auto", "none") and mtp != (preset.get("engine_settings") or {}).get("mtp-module"):
        choices = view(app, route)["modules"]
        target = choices.get("mtp_target") or {}
        if (not isinstance(mtp, str) or target.get("disabled", True) or target.get("offline")
                or not any(row.get("id") == mtp and row.get("compatibility") == "compatible"
                           for row in choices.get("mtp", []))):
            raise ValueError("출력 구간 PC에서 사용할 수 있는 MTP 모듈을 선택하십시오.")

    updated = {**preset, "kv": new_kv, "layout_rows": rows}
    if engine_settings:
        updated["engine_settings"] = engine_settings
    else:
        updated.pop("engine_settings", None)
    app.presets.save(updated)
    _RELOAD_ENG_KEYS = ("expert-prediction", "mtp-module", "dflash-module", "dspark-module", "mmproj-module")
    old_eng = preset.get("engine_settings") or {}
    new_eng = updated.get("engine_settings") or {}
    needs_reload = (
        preset.get("kv", "fp16") != new_kv
        or preset.get("layout_rows") != rows
        or any(old_eng.get(k) != new_eng.get(k) for k in _RELOAD_ENG_KEYS)
    )
    split_res = getattr(getattr(app, "session", None), "_split_resident", None)
    is_loaded = isinstance(split_res, dict) and split_res.get("model_id") == plan.model
    return {"reload": False, "reload_pending": bool(is_loaded and needs_reload)}
