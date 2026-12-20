"""Thinking contract of the lightweight Basalama engine adapter."""

from __future__ import annotations

import re


# Only these native model families use the Qwen ChatML prompt supported by
# this adapter. The adapter can open or close the thought, not enforce a budget.
QWEN_PROMPT_ARCHES = frozenset(("qwen4exp", "qwen35", "qwen35moe"))
GEMMA4_ARCH = "gemma4"
DEEPSEEK_ARCH = "deepseek41"
MUSEGLIMMER_ARCH = "museglimmer"
PROMPT_TOGGLE_ARCHES = QWEN_PROMPT_ARCHES | {GEMMA4_ARCH, DEEPSEEK_ARCH}
DEEPSEEK_EFFORTS = {"low": 50, "medium": 75, "high": 75, "xhigh": 100, "max": 100}
DEEPSEEK_EFFORT_RANGE = {"min": 1, "max": 100, "initial": 75}
MUSEGLIMMER_EFFORTS = ("low", "medium", "high", "xhigh")
FLASH_EFFORTS = ("low", "medium", "xhigh")
_FLASH_ALIASES = {"high": "xhigh", "max": "xhigh"}
_HELP = "이 Basalama 실행 경로는 수치·단계 사고 강도와 사고 토큰 예산을 지원하지 않습니다."
_BUDGET_FIELDS = ("reasoning_budget", "reasoning_budget_tokens", "thinking_budget_tokens")


def local_model_id(value) -> str:
    return re.sub(r"^(?:illama|basalama|llama)/", "", str(value or ""), count=1)


def flash_effort_model(model) -> bool:
    # Qwen4-35B shares qwen4exp but has a different prompt dialect.
    return (isinstance(model, dict) and model.get("arch") == "qwen4exp"
            and model.get("layers") == 48 and model.get("expert_count") == 512)


def local_thinking_wire(body: dict, *, arch: str | None = None,
                        flash_effort: bool = False) -> bool | int | str | None:
    """Canonicalize a supported prompt setting, not a hard reasoning token budget."""
    if any(body.get(k) is not None for k in _BUDGET_FIELDS):
        raise ValueError(_HELP)
    values = [body.get(k) for k in ("reasoning_effort", "think", "enable_thinking")]
    for key, subkey in (("reasoning", "effort"), ("chat_template_kwargs", "enable_thinking"), ("thinking", "type")):
        obj = body.get(key)
        if obj is None:
            continue
        if not isinstance(obj, dict):
            if key == "thinking" and type(obj) is bool:
                values.append(obj)
                continue
            raise ValueError(_HELP)
        if obj.get("budget_tokens") is not None or any(obj.get(k) is not None for k in _BUDGET_FIELDS):
            raise ValueError(_HELP)
        values.append(obj.get(subkey))
        if key == "reasoning":
            values.append(obj.get("enabled"))
        elif key == "chat_template_kwargs":
            values.append(obj.get("reasoning_effort"))

    choices, efforts = set(), set()
    for value in values:
        if value is None:
            continue
        if type(value) is bool:
            choices.add(value)
        elif type(value) is int and arch == DEEPSEEK_ARCH and 1 <= value <= 100:
            efforts.add(value)
        elif isinstance(value, str):
            name = value.strip().lower()
            if name in ("default", "auto"):
                continue
            if arch == MUSEGLIMMER_ARCH and name in ("none", "minimal"):
                efforts.add("low")
            elif name in ("off", "none", "disabled"):
                choices.add(False)
            elif name in ("on", "enabled"):
                choices.add(True)
            elif flash_effort and _FLASH_ALIASES.get(name, name) in FLASH_EFFORTS:
                efforts.add(_FLASH_ALIASES.get(name, name))
            elif arch == DEEPSEEK_ARCH and name in DEEPSEEK_EFFORTS:
                efforts.add(DEEPSEEK_EFFORTS[name])
            elif arch == MUSEGLIMMER_ARCH and (name in MUSEGLIMMER_EFFORTS or name == "max"):
                efforts.add("xhigh" if name == "max" else name)
            elif arch == DEEPSEEK_ARCH and re.fullmatch(r"0*(?:[1-9][0-9]?|100)", name):
                # Avoid int() on unbounded client strings.
                efforts.add(int(name.lstrip("0")))
            else:
                raise ValueError(_HELP)
        else:
            raise ValueError(_HELP)
    if len(choices) > 1 or len(efforts) > 1 or (False in choices and efforts):
        raise ValueError("서로 충돌하는 사고 설정을 보내지 마십시오.")
    if False in choices:
        if arch is not None and arch not in PROMPT_TOGGLE_ARCHES:
            raise ValueError("이 모델의 Basalama 실행 경로는 사고 끄기를 지원하지 않습니다.")
        return False
    if True in choices and arch in (QWEN_PROMPT_ARCHES | {GEMMA4_ARCH}):
        return True
    # DeepSeek's default prompt already opens the thought.
    return next(iter(efforts), None)
