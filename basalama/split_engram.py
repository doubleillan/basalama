"""Resolve an explicitly selected, compatible Engram owned by the front stage."""

import re
import struct

from . import modules


class SplitEngramError(ValueError):
    """An Engram selection error that can be shown without disclosing local paths."""


def selector(front, rear, model, cut):
    selected = front.get("engram")
    rear_selected = rear.get("engram")
    if rear_selected is not None and rear_selected != []:
        raise SplitEngramError("분산 Engram은 앞단 PC에서만 선택하십시오.")
    if selected is None or selected == []:
        return None
    if (not isinstance(selected, list) or len(selected) != 1
            or type(selected[0]) is not str or not re.fullmatch(r"asset:[0-9a-f]{24}", selected[0])):
        raise SplitEngramError("앞단의 모듈 목록에서 Engram 하나를 선택하십시오.")
    ple = model.get("ple")
    layers = ple.get("layers") if isinstance(ple, dict) else None
    if model.get("arch") == "deepseek41":
        from .deepseek_handoff import STAGE_CUTS
        if type(cut) is int and cut in STAGE_CUTS and layers == [1, 14]:
            return selected[0]
    if (model.get("arch") != "qwen4exp" or type(cut) is not int or cut < 2
            or not isinstance(layers, list) or not layers
            or any(type(layer) is not int or not 0 <= layer < cut for layer in layers)):
        raise SplitEngramError("이 레이어 구성은 앞단 외부 Engram을 지원하지 않습니다.")
    return selected[0]


def apply(catalog, model, asset_id, cut):
    """An ID may select only an existing local GGUF asset, never a supplied path."""
    selector({"engram": [asset_id]}, {}, model, cut)
    try:
        row = next((row for row in modules.library(catalog).get("engram", [])
                    if row.get("id") == asset_id and row.get("method") == "ple-gguf"), None)
        if row is None:
            raise SplitEngramError("선택한 Engram을 앞단의 모듈 목록에서 찾을 수 없습니다.")
        compatibility, reason = modules.check_engram_compatibility(model, row)
    except SplitEngramError:
        raise
    except (OSError, ValueError, struct.error):
        raise SplitEngramError("선택한 Engram 모듈의 호환성을 확인할 수 없습니다.") from None
    if compatibility != "compatible":
        raise SplitEngramError("선택한 Engram이 본체와 호환되지 않습니다. 앞단 모듈을 다시 선택하십시오.")
    return dict(model, engram_path=row["path"], applied_modules={"engram": {
        "id": row["id"], "label": row["label"], "path": row["path"], "reason": reason,
    }})
