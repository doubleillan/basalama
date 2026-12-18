"""Expose saved split settings through the shared chat settings contract."""
from . import modules, preset_chat, split_engram, split_rank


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


def view(app, route):
    preset, plan = _preset(app, route)
    nodes = {n.get("id"): n.get("name") for n in app.cluster.list_nodes() if isinstance(n, dict)}
    last_row = preset["layout_rows"][-1]
    last_pc = "이 PC" if last_row.get("pc") == "local" else (nodes.get(last_row.get("pc")) or "후단")
    public = {
        "mtp": [{"id": "none", "label": "분산 미지원"}],
        "mtp_target": {"pc_name": last_pc, "layer_label": f"{last_row['start']}–{last_row['end'] - 1}층", "disabled": True},
    }
    local_rows = [r for r in preset["layout_rows"] if r.get("pc") == "local"]
    front = local_rows[0] if local_rows else preset["layout_rows"][0]
    if local_rows and local_rows[0].get("start") == 0 and _has_front_engram(app, plan):
        chosen = front.get("engram") or []
        public["engram_targets"] = [_target(plan, _engram_choices(app, plan), chosen[0] if chosen else "auto")]
    if local_rows and _has_front_rank(app, plan):
        public["rank_targets"] = [_target(plan, _rank_choices(app, plan), front.get("expert_rank") or "auto")]
    kv = getattr(plan, "kv_cache", "fp16")
    return {"route_model": route, "model": plan.model, "native": True, "kv_v": False, "kv_types": [kv],
            "settings": {"kv-cache": kv}, "saved": {}, "preset_settings": {"distributed": True, "locked_engine": True},
            "modules": public}


def save(app, route, settings):
    preset, plan = _preset(app, route)
    if not isinstance(settings, dict) or set(settings) != {"distributed_modules"}:
        raise ValueError("이 분산 프리셋에서는 지원되는 모듈만 변경할 수 있습니다.")
    groups = settings["distributed_modules"]
    if not isinstance(groups, dict) or not groups or not set(groups) <= {"engram", "rank"}:
        raise ValueError("이 분산 프리셋에서는 지원되는 앞단 모듈만 변경할 수 있습니다.")
    rows = [dict(row) for row in preset["layout_rows"]]
    if "engram" in groups:
        choices = groups["engram"]
        if (not _has_front_engram(app, plan) or not isinstance(choices, dict) or set(choices) != {"local"}
                or not isinstance(choices["local"], str)):
            raise ValueError("앞단 Engram 선택을 확인하십시오.")
        value = choices["local"]
        if value == "auto":
            rows[0].pop("engram", None)
        else:
            split_engram.apply(app.catalog, app.catalog.get(plan.model), value, plan.cut)
            rows[0]["engram"] = [value]
    if "rank" in groups:
        choices = groups["rank"]
        if (not _has_front_rank(app, plan) or not isinstance(choices, dict) or set(choices) != {"local"}
                or not isinstance(choices["local"], str)):
            raise ValueError("앞단 전문가 랭크 선택을 확인하십시오.")
        value = choices["local"]
        if value == "auto":
            rows[0].pop("expert_rank", None)
        else:
            if split_rank.resolve(app.catalog, app.catalog.get(plan.model), value) is None:
                raise ValueError("호환되는 로컬 전문가 랭크를 선택하십시오.")
            rows[0]["expert_rank"] = value
    app.presets.save({**preset, "layout_rows": rows})
    return {"reload": False, "reload_pending": False}
