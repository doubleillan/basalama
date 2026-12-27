"""Resolve server-owned two-stage presets for text chat. Never use the status port for inference."""
from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit

from .native_stage import SAMPLER_UNAVAILABLE, StageError, split_sampling
from .native_thinking import GEMMA4_ARCH, QWEN_PROMPT_ARCHES, flash_effort_model, local_thinking_wire
from . import split_engram, split_rank, stage_model

PREFIX = "saved-preset/"


class PresetError(ValueError):
    """Messages safe to show in the chat."""


@dataclass(frozen=True)
class Layout:
    model: str
    arch: str
    layers: int
    cut: int
    context: int
    peer: str
    think: bool | str | None
    flash_effort: bool = False
    engram_id: str | None = None
    rank_id: str | None = None
    kv_cache: str = "fp16"
    steps: tuple[tuple[str, int, int, int], ...] = ()
    pc_segments: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = ()
    is_pipeline: bool = False
    remote_ranks: tuple[tuple[str, str], ...] = ()
    remote_models: tuple[tuple[str, str], ...] = ()
    expert_prediction: bool = False
    tps_limit: float | None = None
    spec_lookup: bool = True
    draft_target: int | None = None
    mtp_module: str | None = None
    route: str = ""
    expert_snapshot: dict | None = field(default=None, compare=False, repr=False)

    def segments_by_pc(self):
        return dict(self.pc_segments)


def _rate(value):
    if value is None:
        return None
    if type(value) not in (int, float) or (value != 0 and not 0.01 <= value <= 10000):
        raise PresetError("분산 TPS 제한은 0 또는 0.01~10000 사이의 수여야 합니다.")
    return float(value) or None


def layout(app, preset):
    if not isinstance(preset, dict) or not isinstance(preset.get("model_id"), str):
        raise PresetError("저장된 분산 프리셋을 찾을 수 없습니다. 모델 목록을 새로 고치세요.")
    rows = preset.get("layout_rows")
    if not isinstance(rows, list) or len(rows) < 2 or not all(isinstance(r, dict) for r in rows):
        raise PresetError("분산 채팅은 2개 이상의 레이어 구간이 필요합니다.")
    mid = preset["model_id"]
    if any(not isinstance(row.get("model"), str) or not row["model"].strip() for row in rows):
        raise PresetError("모든 구간의 모델 ID를 지정하세요.")
    if any(row.get("pc") == "local" and row.get("model") != mid for row in rows):
        raise PresetError("이 PC 구간의 모델 ID가 프리셋의 원본 모델과 일치해야 합니다.")
    if any(r.get("memory") != "gpu" or type(r.get("gpu")) is not int or r["gpu"] != 0
           or r.get("structure", "auto") != "auto" or r.get("expert_placement", True) is not True
           or any(r.get(k) for k in ("projector", "draft_model")) for r in rows):
        raise PresetError("분산 채팅은 각 PC의 GPU 0과 자동 배치, 기본 모듈만 지원합니다.")
    if preset.get("spec_mode") != "off" or preset.get("modules"):
        raise PresetError("분산 채팅은 기본 모듈과 추측 디코딩 끄기가 필요합니다.")
    rate = _rate(preset.get("tps_limit"))
    model = app.catalog.get(mid) or {}
    arch, layers = model.get("arch"), model.get("layers")
    if arch not in ("qwen4exp", "deepseek41") and not (arch in ("qwen35", "gemma4") and model.get("structure") == "dense"
                                    and not model.get("expert_count")):
        raise PresetError("이 모델 또는 구조는 저장 프리셋 분산 채팅에서 지원하지 않습니다.")
    try:
        kv_cache = stage_model.validate_kv_cache(model, preset.get("kv", "fp16"))
    except ValueError:
        raise PresetError("분산 KV는 기본 FP16이며, FP8은 Dense Gemma 4만 지원합니다.") from None
    context = preset.get("context")
    if type(layers) is not int or type(context) is not int or not 2 < layers <= 1024 or not 64 <= context <= 1048576:
        raise PresetError("저장된 레이어 구간이나 컨텍스트를 확인하세요.")
    # Validate contiguous layer coverage across all segments and group segments by PC
    # (so 1-2-3-1 or 1-2-1-3 binds all segments of the same PC into one engine process).
    cursor = 0
    grouped: dict[str, list[tuple[int, int]]] = {}
    steps: list[tuple[str, int, int, int]] = []
    for row in rows:
        pc = row.get("pc")
        lo, hi = row.get("start"), row.get("end")
        if not isinstance(pc, str) or not pc:
            raise PresetError("각 구간의 실행 PC를 지정하세요.")
        if type(lo) is not int or type(hi) is not int or lo != cursor or not lo < hi <= layers:
            raise PresetError("저장된 레이어 구간이나 컨텍스트를 확인하세요.")
        if arch == "qwen4exp" and lo == 1:
            raise PresetError("qwen4exp 분산 구간은 0~1층을 같은 구간에 두어야 합니다.")
        seg_list = grouped.setdefault(pc, [])
        seg_idx = len(seg_list)
        seg_list.append((lo, hi))
        steps.append((pc, seg_idx, lo, hi))
        cursor = hi
    if cursor != layers:
        raise PresetError("저장된 레이어 구간이나 컨텍스트를 확인하세요.")
    remote_pcs = [pc for pc in grouped if pc != "local"]
    if not remote_pcs:
        raise PresetError("분산 채팅에는 등록된 원격 PC가 1대 이상 포함되어야 합니다.")
    classic_two = (len(rows) == 2 and rows[0]["pc"] == "local" and rows[1]["pc"] != "local")
    if not classic_two and arch != "qwen4exp":
        raise PresetError("3개 이상 구간 또는 원격 우선 분산은 현재 qwen4exp 모델만 지원합니다.")
    cut = rows[0]["end"]
    if arch == "deepseek41":
        from .deepseek_handoff import STAGE_CUTS, MODEL_LAYERS, EMBEDDING_WIDTH
        if (layers != MODEL_LAYERS or model.get("embedding_length") != EMBEDDING_WIDTH or
                cut not in STAGE_CUTS or model.get("format") == "basalt-pack"):
            raise PresetError("DeepSeek 1214 분산 채팅에는 분할 1~39의 검증된 GGUF 구간이 필요합니다.")
    if classic_two and arch != "deepseek41" and not 2 <= cut < layers:
        raise PresetError("저장된 레이어 구간이나 컨텍스트를 확인하세요.")
    try:
        if classic_two:
            engram_id = split_engram.selector(rows[0], rows[1], model, cut)
            rank_id = split_rank.selector(rows[0], {}, model)
        else:
            local_rows = [r for r in rows if r["pc"] == "local"]
            first_local = local_rows[0] if local_rows and local_rows[0]["start"] == 0 else None
            engram_id = (split_engram.selector(first_local, {}, model, first_local["end"])
                         if first_local is not None else None)
            rank_id = split_rank.selector(local_rows[0], {}, model) if local_rows else None
    except (split_engram.SplitEngramError, split_rank.SplitRankError) as exc:
        raise PresetError(str(exc)) from None
    think = preset.get("think") if arch in (QWEN_PROMPT_ARCHES | {GEMMA4_ARCH, "deepseek41"}) else None
    flash = flash_effort_model(model)
    if think is not None and type(think) is not bool:
        try:
            think = local_thinking_wire({"think": think}, arch=arch, flash_effort=flash)
        except ValueError as exc:
            raise PresetError(str(exc)) from None
    pc_segments = tuple((pc, tuple(segs)) for pc, segs in grouped.items())
    remote_ranks_map: dict[str, str] = {}
    remote_models_map: dict[str, str] = {}
    for r in rows:
        pc_id = r.get("pc")
        row_model = r.get("model")
        if pc_id and pc_id != "local" and isinstance(row_model, str) and row_model.strip():
            if remote_models_map.setdefault(pc_id, row_model.strip()) != row_model.strip():
                raise PresetError("같은 작업기에 속한 구간에는 같은 모델을 지정하십시오.")
        asset = r.get("expert_rank")
        if pc_id and pc_id != "local" and asset not in (None, "", "auto", "none"):
            if not isinstance(asset, str) or len(asset) > 256:
                raise PresetError("작업기의 모듈 목록에서 전문가 순위 하나를 선택하십시오.")
            if remote_ranks_map.setdefault(pc_id, asset) != asset:
                raise PresetError("같은 작업기에 속한 구간에는 같은 전문가 순위를 지정하십시오.")
    eng_cfg = preset.get("engine_settings") or {}
    exp_pred = bool(eng_cfg.get("expert-prediction") is True and arch == "qwen4exp")
    spec_lookup = bool(arch == "qwen4exp" and eng_cfg.get("draft") is not False)
    raw_target = eng_cfg.get("draft-max")
    try:
        draft_target = max(1, min(15, int(raw_target))) if raw_target not in (None, "") else None
    except (TypeError, ValueError):
        draft_target = None
    raw_mtp = eng_cfg.get("mtp-module")
    mtp_module = None
    if arch == "qwen4exp" and isinstance(raw_mtp, str) and raw_mtp.strip() and raw_mtp not in ("none", "auto"):
        mtp_module = raw_mtp.strip()
        try:
            from . import modules as _mods
            for row in _mods.library(app.catalog).get("mtp", []):
                if row.get("id") == mtp_module and row.get("path"):
                    mtp_module = Path(str(row["path"])).name
                    break
        except Exception:
            pass
    return Layout(mid, arch, layers, cut, context, remote_pcs[0], think, flash, engram_id, rank_id, kv_cache,
                  steps=tuple(steps), pc_segments=pc_segments, is_pipeline=not classic_two,
                  remote_ranks=tuple(remote_ranks_map.items()),
                  remote_models=tuple(remote_models_map.items()),
                  expert_prediction=exp_pred, tps_limit=rate,
                  spec_lookup=spec_lookup, draft_target=draft_target, mtp_module=mtp_module,
                  expert_snapshot=preset.get("expert_snapshot"))


def resolve(app, route):
    if not isinstance(route, str) or not route.startswith(PREFIX) or route == PREFIX:
        raise PresetError("저장된 분산 프리셋을 찾을 수 없습니다. 모델 목록을 새로 고치세요.")
    pid = route.removeprefix(PREFIX)
    preset = next((p for p in app.presets.list_presets() if isinstance(p, dict) and p.get("id") == pid), None)
    return replace(layout(app, preset), route=route)


def prepare(app, plan):
    """Prepare the saved placement on all participating stages before the next chat."""
    if plan.is_pipeline and not plan.expert_snapshot:
        return None
    split = runtime(app, plan)
    try:
        if plan.engram_id:
            split_engram.apply(app.catalog, app.catalog.get(plan.model) or {}, plan.engram_id, plan.cut)
        if plan.rank_id:
            split_rank.resolve(app.catalog, app.catalog.get(plan.model) or {}, plan.rank_id)
    except (split_engram.SplitEngramError, split_rank.SplitRankError) as exc:
        raise PresetError(str(exc)) from None
    try:
        if plan.is_pipeline:
            return split.prepare_pipeline(plan, _peer_hosts(app, plan, split.settings.port))
        return split.prepare(plan)
    except StageError as exc:
        raise PresetError(str(exc)) from None


def _peer_hosts(app, plan, stage_port):
    from .stage_link import choose_reachable_host
    from .status_worker import registration_host
    nodes = {n.get("id"): n for n in app.cluster.list_nodes() if isinstance(n, dict) and n.get("id")}
    resolved = {}
    for pc_id, _ in plan.pc_segments:
        if pc_id == "local":
            continue
        node = nodes.get(pc_id)
        if not node:
            raise PresetError("저장된 원격 PC의 등록이 없습니다. Manager에서 PC 등록을 확인하세요.")
        url = node.get("url", "")
        try:
            if not isinstance(url, str):
                raise ValueError
            host, port = registration_host(url), urlsplit(url).port
        except ValueError:
            raise PresetError("등록된 원격 PC 주소를 확인하세요.") from None
        if port == stage_port:
            raise PresetError("원격 PC 추론 포트가 상태 조회 포트와 같습니다.")
        fb_host = None
        if isinstance(node.get("fallback_url"), str) and node["fallback_url"].strip():
            try:
                fb_host = registration_host(node["fallback_url"])
            except ValueError:
                fb_host = None
        host = choose_reachable_host(host, fb_host, stage_port)
        resolved[pc_id] = (host, stage_port)
    return resolved


def runtime(app, plan):
    split = getattr(app, "native_split", None)
    if not split:
        raise PresetError("분산 추론 작업기 미설정. PC 상태 조회가 되더라도 추론 작업기가 따로 연결돼야 합니다.")
    s = split.settings
    if plan.arch == "deepseek41" and s.model:
        if s.model != plan.model or s.cut != plan.cut:
            raise PresetError("DeepSeek 1214의 등록된 모델과 분할 경계를 확인하십시오.")
        try:
            stage_model.validate_stage_selection(app.catalog.get(plan.model), s)
        except ValueError as exc:
            raise PresetError(str(exc)) from None
    remote_rank_map = dict(plan.remote_ranks)
    remote_model_map = dict(plan.remote_models)
    rear_model = remote_model_map.get(plan.peer)
    if rear_model == plan.model:
        rear_model = None
    if plan.is_pipeline:
        if not s.allow_prepare:
            raise PresetError("앞단이 연결 확인 전용입니다. 작업기 설정에서 앞단 모드를 ‘저장된 프리셋 사용’으로 지정해야 합니다.")
        _peer_hosts(app, plan, s.port)
        from .manager_native_split import ManagerNativeSplit
        return ManagerNativeSplit(split.session, replace(
            s, model=plan.model, cut=plan.cut, context=plan.context, kv_cache=plan.kv_cache,
            expert_prediction=plan.expert_prediction, rear_rank=remote_rank_map.get(plan.peer),
            rear_mtp=plan.mtp_module, rear_model=rear_model))
    node = next((n for n in app.cluster.list_nodes() if n.get("id") == plan.peer), None)
    if not node:
        raise PresetError("저장된 후단 PC의 등록이 없습니다. Manager에서 PC 등록을 확인하세요.")
    from .status_worker import registration_host
    url = node.get("url", "")
    try:
        if not isinstance(url, str):
            raise ValueError
        host, port = registration_host(url), urlsplit(url).port
    except ValueError:
        raise PresetError("등록된 후단 PC 주소를 확인하세요.") from None
    if port == s.port:
        raise PresetError("등록된 후단 PC의 상태 조회 포트와 추론 포트가 같습니다.")
    if not s.model:
        if not s.allow_prepare:
            raise PresetError("앞단이 연결 확인 전용입니다. 작업기 설정에서 앞단 모드를 ‘저장된 프리셋 사용’으로 지정해야 합니다.")
        from .stage_link import choose_reachable_host
        fb_host = None
        if isinstance(node.get("fallback_url"), str) and node["fallback_url"].strip():
            try:
                fb_host = registration_host(node["fallback_url"])
            except ValueError:
                fb_host = None
        if not fb_host and s.host and s.host != host:
            fb_host = s.host
        chosen_host = choose_reachable_host(host, fb_host, s.port)
        from .manager_native_split import ManagerNativeSplit
        return ManagerNativeSplit(split.session, replace(
            s, host=chosen_host, model=plan.model, cut=plan.cut, context=plan.context, kv_cache=plan.kv_cache,
            auto_stage_pair=plan.arch == "deepseek41",
            expert_prediction=plan.expert_prediction, rear_rank=remote_rank_map.get(plan.peer),
            rear_mtp=plan.mtp_module, rear_model=rear_model))
    if host != s.host:
        raise PresetError("등록된 후단 PC와 추론 주소가 다르거나 상태 조회 포트를 지정했습니다.")
    if s.kv_cache != plan.kv_cache:
        raise PresetError(f"프리셋 KV 형식({plan.kv_cache.upper()})이 앞단 추론 설정({s.kv_cache.upper()})과 다릅니다.")
    if (s.model, s.cut, s.context) != (plan.model, plan.cut, plan.context):
        raise PresetError(f"추론 설정과 프리셋이 다릅니다. 원본 모델, 분할 {plan.cut}, 컨텍스트 {plan.context}를 확인하세요.")
    if plan.peer in remote_rank_map or plan.mtp_module or rear_model:
        if not s.allow_prepare:
            raise PresetError("후단 모델·전문가 순위나 MTP 모듈을 적용하려면 원격 모델 준비를 허용해야 합니다.")
        from .manager_native_split import ManagerNativeSplit
        return ManagerNativeSplit(split.session, replace(
            s, rear_rank=remote_rank_map.get(plan.peer), rear_mtp=plan.mtp_module, rear_model=rear_model))
    return split


def _text_messages(payload):
    if (payload.get("format") or payload.get("response_format") not in (None, {"type": "text"})
            or payload.get("illama_continue_reasoning") is not None
            or payload.get("continue_final_message") is not None):
        raise PresetError("분산 채팅은 일반 텍스트만 지원합니다. 출력 형식과 정확한 이어쓰기를 해제하세요.")
    if payload.get("tools") or payload.get("tool_choice") not in (None, "none"):
        raise PresetError("분산 채팅은 도구 호출을 지원하지 않습니다.")
    messages = payload.get("messages")
    if not messages or not isinstance(messages, list) or any(
            not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
            or not isinstance(m.get("content"), str) or m.get("images") or m.get("attachments")
            or m.get("tool_calls") or m.get("function_call")
            or any(m.get(k) is not None and not isinstance(m[k], str)
                   for k in ("thinking", "reasoning_content")) for m in messages):
        raise PresetError("분산 채팅은 첨부 파일 없는 텍스트 대화만 지원합니다.")
    if not any(m["content"].strip() or (m.get("reasoning_content") or m.get("thinking") or "").strip()
               for m in messages):
        raise PresetError("비어 있지 않은 텍스트 프롬프트가 필요합니다.")
    return messages


def stream(app, payload, cancel=None):
    if cancel:
        cancel()
    if not isinstance(payload, dict):
        raise PresetError("분산 채팅 요청은 JSON 객체여야 합니다.")
    messages = _text_messages(payload)
    plan = resolve(app, payload.get("model"))
    try:
        think = local_thinking_wire(payload, arch=plan.arch, flash_effort=plan.flash_effort)
    except ValueError as exc:
        raise PresetError(str(exc)) from None
    if think is None:
        think = plan.think
    if plan.flash_effort and (think is None or think is True):
        think = "xhigh"
    options = payload.get("options")
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise PresetError("분산 채팅 실행 옵션은 JSON 객체여야 합니다.")
    allowed_opts = {
        "num_ctx", "num_predict", "temperature", "top_p", "top_k", "min_p",
        "repeat_penalty", "presence_penalty", "frequency_penalty",
        "dry_multiplier", "dry_base", "dry_allowed_length", "seed",
    }
    if options.keys() - allowed_opts:
        raise PresetError("지원하지 않는 분산 채팅 실행 옵션이 포함되어 있습니다.")
    raw_sampling = {key: value for key, value in options.items() if key not in ("num_ctx", "num_predict")}
    sampling = None
    if raw_sampling:
        try:
            sampling = split_sampling(raw_sampling)
            if raw_sampling.keys() == {"temperature"} and sampling["temperature"] == 0:
                sampling = None
        except StageError as exc:
            raise PresetError(str(exc)) from None
    budget = options.get("num_ctx", plan.context)
    max_budget = max(plan.context, 1048576)
    if type(budget) is not int or not 64 <= budget <= max_budget:
        raise PresetError(f"컨텍스트는 64~{max_budget} 사이로 지정하세요.")
    count = options.get("num_predict", min(1024, budget // 2))
    if type(count) is not int or not 1 <= count < budget:
        raise PresetError("출력 토큰 수를 줄여 입력 공간을 남겨 주세요.")
    rate = _rate(payload.get("illama_tps_limit", plan.tps_limit))
    effective_plan = replace(plan, context=budget, tps_limit=rate)
    split = runtime(app, effective_plan)
    if cancel:
        cancel()
    try:
        if plan.engram_id:
            split_engram.apply(app.catalog, app.catalog.get(plan.model) or {}, plan.engram_id, plan.cut)
        if plan.rank_id:
            split_rank.resolve(app.catalog, app.catalog.get(plan.model) or {}, plan.rank_id)
    except (split_engram.SplitEngramError, split_rank.SplitRankError) as exc:
        raise PresetError(str(exc)) from None
    try:
        if effective_plan.is_pipeline:
            peer_hosts = _peer_hosts(app, effective_plan, split.settings.port)
            yield from split.stream_pipeline(
                messages, count, think=think, plan=effective_plan, peer_hosts=peer_hosts, budget=budget, cancel=cancel, sampling=sampling
            )
        else:
            yield from split.stream_chat(messages, count, think=think, plan=effective_plan, budget=budget, cancel=cancel,
                                         sampling=sampling)
    except StageError as exc:
        detail = str(exc)
        if detail == SAMPLER_UNAVAILABLE:
            reason = detail
        elif "모델 미준비" in detail:
            reason = "작업기는 연결됐지만 후단 모델이 준비되지 않았습니다."
        elif "MTP" in detail or detail in ("후단 모델 준비 실패", "후단 모델 준비 시간 초과",
                        "후단이 이 프리셋의 원격 준비를 허용하지 않습니다.", "후단 PC에서 다른 모델을 사용 중입니다.",
                        "분산 작업 종료를 확인하지 못했습니다."):
            reason = detail
        elif "일치하지" in detail or "mismatch" in detail:
            reason = "후단 모델·분할·컨텍스트·KV 형식 또는 프로토콜이 일치하지 않습니다."
        elif "authentication" in detail:
            reason = "작업기 인증에 실패했습니다. 양쪽 추론 전용 키를 확인하세요."
        elif "vram" in detail.lower() or "expert cache" in detail.lower():
            reason = "VRAM이 부족해 전문가 캐시를 확보할 수 없습니다. 컨텍스트를 줄이거나 KV 양자화(int8/q4_0/nvfp4)를 선택하고, GPU를 점유 중인 다른 프로세스를 확인하세요."
        elif "timed out" in detail.lower() or "timeout" in detail.lower():
            reason = "후단 작업기 연결 시간 초과. 양쪽 PC의 현재 LAN IP·네트워크 연결·방화벽을 확인하세요."
        elif "refused" in detail.lower() or "10061" in detail:
            reason = "후단 작업기 포트 연결이 거부됐습니다. 후단 PC에서 Basalama가 실행 중인지와 포트를 확인하세요."
        else:
            reason = "작업기 연결 또는 분산 단계 실행에 실패했습니다. 후단 상태와 추론 포트를 확인하세요."
        raise PresetError(reason) from None
    except (split_engram.SplitEngramError, split_rank.SplitRankError) as exc:
        raise PresetError(str(exc)) from None
    except InterruptedError:
        raise
    except (ValueError, RuntimeError, OSError, EOFError) as exc:
        if str(exc) in ("이 PC의 Basalama 엔진이 사용 중입니다.", "분산 테스트 전에 이 PC의 단독 실행 모델을 내려야 합니다.",
                        "입력과 출력 토큰이 설정된 컨텍스트를 초과합니다.", "앞단에 사용할 호환 Engram 모듈을 선택하십시오.",
                        "Basalt 엔진 실행 파일이 없습니다."):
            raise PresetError(str(exc)) from None
        raise PresetError("분산 추론을 시작하거나 계속할 수 없습니다. 작업기 연결과 로컬 모델·엔진 설정을 확인하세요.") from None
