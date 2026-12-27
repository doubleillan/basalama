"""Resolve the local front stage's optional expert placement rank."""

import re
import struct
from pathlib import Path

from . import modules


class SplitRankError(ValueError):
    """Expert-rank error safe to show to a chat client."""


def selector(front, rear, model):
    selected = front.get("expert_rank")
    if rear.get("expert_rank") not in (None, ""):
        raise SplitRankError("분산 전문가 순위는 앞단 PC에서만 선택하십시오.")
    if selected in (None, ""):
        return None
    if type(selected) is not str or not re.fullmatch(r"rank:[0-9a-f]{24}", selected):
        raise SplitRankError("앞단의 모듈 목록에서 전문가 순위 하나를 선택하십시오.")
    if (model.get("arch") not in ("qwen4exp", "deepseek41") or type(model.get("expert_count")) is not int
            or model["expert_count"] <= 0):
        raise SplitRankError("이 분산 모델은 전문가 순위 선택을 지원하지 않습니다.")
    return selected


def deepseek_default(model):
    """Prefer a single compatible full rank. Keep partial legacy profiles stage-local."""
    source = Path(model["path"]).resolve()
    complete, local = [], []
    for item in modules.deepseek_attachments(source, "rank", model.get("_modules_dir")):
        try:
            row = modules.inspect_rank_file(item)
        except (OSError, ValueError, struct.error):
            continue
        if (row["layers"], row["experts"]) != (model.get("layers"), model.get("expert_count")):
            continue
        if len(row["covered_layers"]) == row["layers"]:
            complete.append(item)
        elif item.parent == source.parent and row["format"] == "basalt":
            local.append(item)
    candidates = complete or local
    if len(candidates) > 1:
        raise SplitRankError("호환되는 DeepSeek 전문가 순위가 여러 개입니다. 사용할 순위를 직접 선택하십시오.")
    return candidates[0] if candidates else None


def resolve(catalog, model, asset_id):
    """Accept an exact local inventory ID with complete model geometry, never a path."""
    if selector({"expert_rank": asset_id}, {}, model) is None:
        return None
    try:
        row = next((row for row in modules.library(catalog).get("rank", [])
                    if row.get("id") == asset_id), None)
        if row is None:
            raise SplitRankError("선택한 전문가 순위를 앞단의 모듈 목록에서 찾을 수 없습니다.")
        if (row.get("layers") != model.get("layers") or
                modules.check_rank_compatibility(model, row)[0] != "compatible"):
            raise SplitRankError("선택한 전문가 순위의 레이어 또는 전문가 수가 모델과 일치하지 않습니다.")
        return Path(row["path"])
    except SplitRankError:
        raise
    except (OSError, ValueError, KeyError, struct.error):
        raise SplitRankError("선택한 전문가 순위 파일을 확인할 수 없습니다.") from None
