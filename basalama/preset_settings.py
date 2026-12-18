"""Expose saved split settings through the shared chat settings contract."""
from . import modules, preset_chat, split_engram


def _preset(app, route):
    if not route.startswith(preset_chat.PREFIX):
        raise ValueError("분산 프리셋을 선택하십시오.")
    key = route.removeprefix(preset_chat.PREFIX)
    preset = next((v for v in app.presets.list_presets() if v.get("id") == key), None)
    return preset, preset_chat.layout(app, preset)


def _engram_choices(app, plan):
    model = app.catalog.get(plan.model)
    return [{"id": row["id"], "label": row["label"]} for row in modules.library(app.catalog).get("engram", [])
            if row.get("method") == "ple-gguf" and modules.check_engram_compatibility(model, row)[0] == "compatible"]


def _has_front_engram(app, plan):
    try:
        split_engram.selector({"engram": ["asset:" + "0" * 24]}, {}, app.catalog.get(plan.model), plan.cut)
    except split_engram.SplitEngramError:
        return False
    return True


def view(app, route):
    preset, plan = _preset(app, route)
    last_pc = next((n.get("name") for n in app.cluster.list_nodes() if n.get("id") == plan.peer), None)
    public = {
        "mtp": [{"id": "none", "label": "분산 미지원"}],
        "mtp_target": {"pc_name": last_pc or "후단", "layer_label": f"{plan.cut}–{plan.layers - 1}층", "disabled": True},
    }
    if _has_front_engram(app, plan):
        chosen = preset["layout_rows"][0].get("engram") or []
        choices = [{"id": "auto", "label": "자동"}, *_engram_choices(app, plan)]
        current = chosen[0] if chosen else "auto"
        if current not in {row["id"] for row in choices}:
            choices.append({"id": "missing", "label": "이전 선택 · 목록 확인 필요"})
            current = "missing"
        public["engram_targets"] = [dict(pc="local", pc_name="이 PC", layer_label=f"0–{plan.cut - 1}층",
                                       options=choices, current=current, allow_none=False)]
    return {"route_model": route, "model": plan.model, "native": True, "kv_v": False, "kv_types": ["fp16"],
            "settings": {"kv-cache": "fp16"}, "saved": {}, "preset_settings": {"distributed": True, "locked_engine": True},
            "modules": public}


def save(app, route, settings):
    preset, plan = _preset(app, route)
    if not isinstance(settings, dict) or set(settings) != {"distributed_modules"}:
        raise ValueError("이 분산 프리셋에서는 지원되는 모듈만 변경할 수 있습니다.")
    groups = settings["distributed_modules"]
    if not isinstance(groups, dict) or set(groups) != {"engram"} or not _has_front_engram(app, plan):
        raise ValueError("이 분산 프리셋에서는 앞단의 Engram만 변경할 수 있습니다.")
    choices = groups["engram"]
    if not isinstance(choices, dict) or set(choices) != {"local"} or not isinstance(choices["local"], str):
        raise ValueError("앞단 Engram 선택을 확인하십시오.")
    value = choices["local"]
    if value != "auto" and value not in {x["id"] for x in _engram_choices(app, plan)}:
        raise ValueError("호환되는 로컬 Engram 모듈을 선택하십시오.")
    rows = [dict(row) for row in preset["layout_rows"]]
    if value == "auto":
        rows[0].pop("engram", None)
    else:
        rows[0]["engram"] = [value]
    app.presets.save({**preset, "layout_rows": rows})
    return {"reload": False, "reload_pending": False}
