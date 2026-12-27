"""Opt-in two-stage inference for the local Manager, separate from ordinary chat."""

from __future__ import annotations

import codecs
import hashlib
import math
import os
from socket import SocketType
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from .engine_session import _load_basalt_tokenizer, format_chatml_prompt, native_stop_ids, tokenize_chat_prompt
from .placement_manager import bind_split
from .modules import apply as apply_modules, basalt_expert_profile
from . import split_engram, split_rank
from .native_stage import (Coordinator, NativeStage, Peer, PipelineCoordinator, PipelinePeer,
                           StageError, validate_peer_description, validate_peer_segments)
from .reference_loader import open_model_reference
from .runner import default_expert_profile

from .stage_link import Endpoint, probe, read_settings
from .stage_trace import mark
from . import stage_model

_MAX_PROMPT_CHARS = 16000
_MAX_NEW = 128


def _paced_tokens(tokens, rate, cancel, count):
    """Hold the next stage dispatch until its deadline, without buffering the stream."""
    if not rate:
        yield from tokens
        return
    start = None
    for index, token in enumerate(tokens, 1):
        if start is None:
            start = time.monotonic()
        yield token
        if index == count:
            return
        while (left := start + index / rate - time.monotonic()) > 0:
            if cancel:
                cancel()
            time.sleep(min(left, 0.05))


def split_capabilities(row=None):
    """Advertise only confirmed rear capabilities. Manager diagnostic prompts remain greedy."""
    return {"decode": "sampled" if row and row.get("sampler") is True else "greedy", "stream": False, "speculative": False, "vision": False,
            "live_pause": False, "exact_resume": False, "live_input": False,
            "thinking_budget": False, "expert_telemetry": False,
            "batch_prefill": row.get("batch_prefill", 0) if row else 0}


def _integer(value, lo: int, hi: int, name: str) -> int:
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name}: {lo}~{hi} 범위의 정수가 필요합니다.")
    return value


@dataclass(frozen=True)
class NativeSplitSettings:
    model: str | None
    host: str
    port: int
    cut: int
    context: int
    key: bytes = field(repr=False)
    resident_budget_gib: float | None = None
    stage_pair: tuple[str, str] | None = None
    expert_profile: Path | None = None
    allow_prepare: bool = True
    kv_cache: str = "fp16"
    segments: tuple[tuple[int, int], ...] | None = None
    expert_prediction: bool = False
    rear_rank: str | None = None
    rear_mtp: str | None = None
    mtp_path: Path | None = None
    rear_model: str | None = None
    auto_stage_pair: bool = False  # ephemeral, only for an unpinned managed worker

    @classmethod
    def from_file(cls, path: Path) -> NativeSplitSettings:
        return cls.parse(read_settings(path), os.environ.get("BASALAMA_STAGE_KEY", ""))

    @classmethod
    def parse(cls, row, key: str) -> NativeSplitSettings:
        row = dict(row) if isinstance(row, dict) else row
        allow_prepare = row.pop("allow_prepare", True) if isinstance(row, dict) else True
        if type(allow_prepare) is not bool:
            raise ValueError("allow_prepare must be a boolean")
        if isinstance(row, dict) and row.keys() == {"host", "port"}:
            endpoint = Endpoint(row["host"], row["port"], key.encode())
            return cls(None, endpoint.host, endpoint.port, 0, 0, endpoint.key, allow_prepare=allow_prepare)
        required = {"model", "host", "port", "cut", "context"}
        if not isinstance(row, dict) or not required <= row.keys() or row.keys() - (required | {"resident_budget_gib", "stage_pair", "expert_profile", "kv_cache"}):
            raise ValueError("분산 실행 설정에 model, host, port, cut, context를 지정하십시오.")
        model = row["model"]
        if not isinstance(model, str) or not model.strip() or len(model) > 256:
            raise ValueError("분산 실행 모델 ID가 올바르지 않습니다.")
        endpoint = Endpoint(row["host"], row["port"], key.encode())
        budget = row.get("resident_budget_gib")
        if budget is not None and (type(budget) not in (int, float) or not 0 < budget <= 1024 or not math.isfinite(budget)):
            raise ValueError("resident_budget_gib는 0보다 크고 1024 이하이어야 합니다.")
        pair = row.get("stage_pair")
        if pair is not None and (not isinstance(pair, list) or len(pair) != 2 or
                not all(map(stage_model.is_stage_digest, pair))):
            raise ValueError("stage_pair requires two SHA-256 digests")
        profile = row.get("expert_profile")
        if profile is not None and (not isinstance(profile, str) or not profile.strip() or
                                    "\0" in profile or not Path(profile).is_absolute()):
            raise ValueError("expert_profile에 로컬 파일의 절대 경로를 지정하십시오.")
        return cls(model, endpoint.host, endpoint.port,
                   _integer(row["cut"], 1 if pair else 2, 1023, "cut"), _integer(row["context"], 64, 1048576, "context"),
                   endpoint.key, budget, tuple(pair) if pair else None,
                   Path(profile) if profile is not None else None, allow_prepare=allow_prepare,
                   kv_cache=stage_model.parse_kv_cache(row.get("kv_cache", "fp16")))


def _sampled_model_id(path: Path) -> str:
    """Match the native-stage client's existing size plus 25 sampled MiB identity."""
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        digest = hashlib.sha256(struct.pack("<Q", size))
        block = 1 << 20
        for i in range(25):
            stream.seek(max(0, (size - block) * i // 24))
            digest.update(stream.read(block))
    return digest.hexdigest()


def _stage_candidates(members, rear, cut):
    """A local DeepSeek file may contain more layers than its runtime role owns."""
    from .deepseek_handoff import MODEL_LAYERS
    begin, end = (cut, MODEL_LAYERS) if rear else (0, cut)
    candidates = []
    for item in members:
        bounds = item.get("stage")
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            continue
        low, high = bounds
        if (type(low) is int and type(high) is int and
                0 <= low <= begin < end <= high <= MODEL_LAYERS):
            candidates.append((high - low, item["path"]))
    return [path for _, path in sorted(candidates)]


def deepseek_pin(catalog, model_id, cut, *, rear, engram_id=None):
    """Authenticate only an unambiguous catalog source, including the front's external table."""
    from .deepseek_handoff import STAGE_CUTS
    if type(cut) is not int or cut not in STAGE_CUTS:
        raise ValueError("DeepSeek 1214 분할 경계가 올바르지 않습니다.")
    catalog.refresh()
    model = catalog.get(model_id)
    if not model or model.get("arch") != "deepseek41":
        raise ValueError("DeepSeek 1214 모델을 찾을 수 없습니다.")
    model = dict(model, _modules_dir=getattr(getattr(catalog, "config", None), "modules_dir", None))
    if not rear and engram_id:
        model = split_engram.apply(catalog, model, engram_id, cut)
    if model.get("stage_members"):
        paths = _stage_candidates(model["stage_members"], rear, cut)
        if len(paths) != 1:
            raise ValueError("DeepSeek 구간 파일을 하나로 특정할 수 없습니다. stage_pair를 지정하십시오.")
        model["path"] = paths[0]
    return stage_model._bind_deepseek(model, "rear" if rear else "front", cut=cut).pin()


def stage_engine_options(command, model, settings, layers, cache, *, legacy, rear):
    """Use local, validated expert ranks and preserve the existing Qwen path."""
    arch = model["arch"]
    experts = model.get("expert_count")
    if arch == "deepseek41" and not legacy:
        # Prompt batches do not enable a solo suffix drafter for distributed decode.
        command += ["--suffix-draft", "0"]
    if settings.expert_profile is not None and arch not in {"deepseek41", "qwen4exp"}:
        raise ValueError("이 분산 경로는 전문가 순위 파일을 사용하지 않습니다.")
    selected = settings.expert_profile
    if selected is None and arch == "deepseek41":
        selected = split_rank.deepseek_default(model)
    if selected is not None:
        profile = basalt_expert_profile(selected, cache, layers, experts or 0)
    elif arch == "deepseek41" or legacy:
        profile = default_expert_profile(arch, layers, experts)
    else:
        profile = None
    if profile is not None:
        if profile.is_file():
            command += ["--expert-profile", str(profile)]
            if legacy and "--resident-experts" not in command:
                command.append("--resident-experts")
        elif selected is not None:
            raise ValueError("지정한 전문가 순위 파일을 읽을 수 없습니다.")
    if settings.resident_budget_gib is not None:
        if legacy and "--resident-experts" not in command:
            command.append("--resident-experts")
        command += ["--resident-budget-gib", str(settings.resident_budget_gib)]
    if getattr(settings, "expert_prediction", False) and arch == "qwen4exp" and "--resident-experts" in command:
        command += ["--exp", "expert-prediction=1"]
    if "--kv-resident" not in command and not (arch == "qwen4exp" and bool(experts)):
        if settings.segments:
            span = settings.segments[-1][1] - settings.segments[0][0]
            frac = span / max(layers, 1)
        elif rear:
            frac = max(layers - settings.cut, 1) / max(layers, 1)
        else:
            frac = max(settings.cut, 1) / max(layers, 1)
        kv_res = stage_model.auto_kv_resident_cells(
            arch, settings.kv_cache, settings.context, rear=rear, layer_fraction=frac
        )
        if kv_res is not None:
            command += ["--kv-resident", str(kv_res)]


@contextmanager
def _close_stage_resource(resource, trace_phase):
    """Close on exit without replacing the request's original error."""
    try:
        yield resource
    except BaseException:
        try:
            resource.close()
        except Exception as exc:
            mark(trace_phase, "failed", error=exc)
        raise
    else:
        try:
            resource.close()
        except Exception as exc:
            mark(trace_phase, "failed", error=exc)
            raise StageError("분산 작업 종료를 확인하지 못했습니다.") from None


@contextmanager
def _split_session(native, peer, model_id, layers, cut):
    coordinator = Coordinator(native, peer, model_id, layers, cut)
    try:
        yield coordinator
    except BaseException:
        try:
            coordinator.reset(release=True)
        except Exception as exc:
            # Keep the original failure visible; worker ownership remains
            # protected by the lease if a release couldn't be confirmed.
            mark("peer_release", "failed", error=exc)
        raise
    else:
        coordinator.reset(release=True)


class ManagerNativeSplit:
    def __init__(self, session, settings: NativeSplitSettings):
        self.session = session
        self.settings = settings

    def _model(self, catalog, *, rear=False, engram_id=None):
        catalog.refresh()
        model = catalog.get(self.settings.model)
        if not model:
            raise ValueError("Configured stage model not found")
        if self.settings.auto_stage_pair and model["arch"] != "deepseek41":
            raise ValueError("DeepSeek stage model changed")
        if model["arch"] == "deepseek41":
            modules_dir = getattr(getattr(catalog, "config", None), "modules_dir", None)
            model = dict(model, _modules_dir=modules_dir)
            if not rear and engram_id:
                model = split_engram.apply(catalog, model, engram_id, self.settings.cut)
        if model.get("stage_members"):
            if model["arch"] != "deepseek41":
                raise ValueError("Unsupported segmented model")
            candidates = _stage_candidates(model["stage_members"], rear, self.settings.cut)
            if not candidates:
                raise ValueError("Missing local DeepSeek stage")
            for path in candidates:
                local = dict(model, path=path)
                try:
                    spec = stage_model.contract(local, self.settings, rear)
                except stage_model.StageSourceMismatch:
                    continue
                return local, spec.layers, spec.identity, spec
            raise stage_model.StageSourceMismatch("No local DeepSeek stage matches the pinned digest")
        if model["arch"] != "qwen4exp":
            spec = stage_model.contract(model, self.settings, rear)
            return model, spec.layers, spec.identity, spec
        stage_model.validate_kv_cache(model, self.settings.kv_cache)
        layers = _integer(model.get("layers"), self.settings.cut + 1, 1024, "layers")
        return model, layers, _sampled_model_id(Path(model["path"])), None

    def _peer(self, timeout=5):
        return Peer((self.settings.host, self.settings.port), self.settings.key, timeout=timeout)

    def connect(self):
        s = self.settings
        return probe(Endpoint(s.host, s.port, s.key))

    def _pinned_settings(self, plan, cancel=None):
        """Read both local sources concurrently, then let contract() recheck them at launch."""
        s = self.settings
        if not s.allow_prepare or s.kv_cache != "fp16" or s.segments:
            raise StageError("DeepSeek 1214 자동 분할에는 원격 준비와 FP16 KV가 필요합니다.")
        if cancel:
            cancel()
        with _close_stage_resource(self._peer(timeout=905), "pin_peer_close") as peer:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(peer.call, dict(op="deepseek_pin", model=s.rear_model or s.model, cut=s.cut))
                front = deepseek_pin(self.session.catalog, s.model, s.cut, rear=False,
                                     engram_id=getattr(plan, "engram_id", None))
                reply = future.result()
        if cancel:
            cancel()
        if reply.get("error") == "worker busy":
            raise StageError("후단 PC에서 다른 모델을 사용 중입니다.")
        if reply.keys() != {"pin"} or not stage_model.is_stage_digest(reply["pin"]):
            raise StageError("후단 DeepSeek 파일을 검증할 수 없습니다. 작업기 버전과 모델 구간을 확인하십시오.")
        return replace(s, stage_pair=(front, reply["pin"]))

    def _prepare_request(self):
        s = self.settings
        request = dict(op="prepare", model=s.rear_model or s.model, cut=s.cut, context=s.context)
        if s.auto_stage_pair and s.stage_pair:
            request["stage_pair"] = list(s.stage_pair)
        if s.kv_cache != "fp16":
            request["kv_cache"] = s.kv_cache
        if s.expert_prediction:
            request["expert_prediction"] = True
        if s.rear_rank:
            request["expert_rank"] = s.rear_rank
        if s.rear_mtp:
            request["mtp_module"] = s.rear_mtp
        return request

    @staticmethod
    def _check_prepare_reply(reply):
        status = reply.get("status")
        err = reply.get("error")
        if err == "model or topology mismatch":
            raise StageError("후단의 허용 모델·레이어 범위·컨텍스트가 일치하지 않습니다.")
        if err == "requested mtp module not found":
            raise StageError("요청한 MTP 모듈 파일을 후단 PC에서 찾을 수 없습니다.")
        if err == "unsupported mtp module":
            raise StageError("선택한 MTP 모듈은 Basalt에서 지원하지 않습니다. Qwen4Exp는 Q2_0 사이드카(예: qwen3.8-flash-next-q2.gguf)만 지원합니다.")
        if status == "model_failed":
            raise StageError("후단 모델 준비 실패")
        if status == "worker_busy":
            raise StageError("후단 PC에서 다른 모델을 사용 중입니다.")
        if status not in ("loading", "ready"):
            raise StageError("후단이 이 프리셋의 원격 준비를 허용하지 않습니다.")
        return status

    def _kick_prepare_peer(self, peer, *, cancel=None):
        if cancel:
            cancel()
        request = self._prepare_request()
        status = self._check_prepare_reply(peer.call(request))
        if status == "ready":
            row = peer.call({"op": "describe"})
            if row == {"error": "model not ready"}:
                raise StageError("후단 모델 준비 실패")
            return "ready", row
        return "loading", None

    def _prepare_peer(self, peer, *, cancel=None, wait_while=None, already_kicked=False):
        request = self._prepare_request()
        deadline = time.monotonic() + 905
        first = already_kicked
        prev_timeout = getattr(peer, "timeout", None)
        changed_timeout = isinstance(prev_timeout, (int, float)) and prev_timeout < 30
        if changed_timeout:
            peer.timeout = 30
        try:
            while True:
                if cancel:
                    cancel()
                if first:
                    first = False
                    status = "loading"
                else:
                    status = self._check_prepare_reply(peer.call(request))
                if time.monotonic() >= deadline:
                    raise StageError("후단 모델 준비 시간 초과")
                if status == "loading":
                    time.sleep(0.5)
                row = peer.call({"op": "describe"})
                if status == "ready":
                    if row == {"error": "model not ready"}:
                        raise StageError("후단 모델 준비 실패")
                    return row
                if row != {"error": "model not ready"} and (wait_while is None or not wait_while(row)):
                    return row
        finally:
            if changed_timeout:
                peer.timeout = prev_timeout

    def _preflight(self, resources, *, prepare_worker=False, before_prepare=None, cancel=None, wait_for_prepare=True):
        if self.settings.model is None:
            raise ValueError("연결 전용 설정입니다. 모델과 분할 설정이 필요합니다.")
        if cancel:
            cancel()
        peer = resources.enter_context(_close_stage_resource(self._peer(), "peer_close"))
        # A v1 describe also works on workers predating hello. Do this before
        # refreshing the catalog, fingerprinting the GGUF or reading the PLE.
        row = peer.call({"op": "describe"})
        if prepare_worker and self.settings.allow_prepare:
            # A ready rear may be probed without a local reservation. But never
            # ask it to load a model while this PC cannot run the front stage.
            was_ready = row != {"error": "model not ready"}
            if cancel:
                cancel()
            if before_prepare is not None:
                before_prepare()
            try:
                if not wait_for_prepare:
                    status, ready_row = self._kick_prepare_peer(peer, cancel=cancel)
                    if status == "loading":
                        return peer, None
                    row = ready_row
                else:
                    row = self._prepare_peer(peer, cancel=cancel)
            except StageError as prep_err:
                if was_ready and str(prep_err) == "후단이 이 프리셋의 원격 준비를 허용하지 않습니다.":
                    pass
                else:
                    raise
        if row == {"error": "model not ready"}:
            raise StageError("작업기 연결 및 인증 성공 · 모델 미준비")
        if type(row.get("protocol")) is not int or row["protocol"] != 1:
            raise StageError("작업기 프로토콜 버전이 일치하지 않습니다.")
        return peer, row

    def _describe(self, peer, layers, model_id, *, row=None, spec=None):
        s = self.settings
        if row is None:
            row = peer.call({"op": "describe"})
        try:
            validate_peer_description(row, model=model_id, layers=layers, cut=s.cut, context=s.context, width=spec.width if spec else None)
        except StageError as exc:
            raise StageError("후단 모델·레이어 범위·컨텍스트가 일치하지 않습니다.") from exc
        if s.rear_mtp and s.rear_mtp not in ("none", "auto") and not (isinstance(row.get("mtp_draft_max"), int) and row["mtp_draft_max"] > 0):
            raise StageError("후단 PC에 신경망 MTP가 적재되지 않았습니다. Basalt Qwen4Exp MTP는 Q2_0 사이드카(예: qwen3.8-flash-next-q2.gguf)만 지원합니다.")
        # Return only fields checked above; do not echo arbitrary worker data
        # or the stage authentication key to the Manager.
        return {"rear_ready": True, "model": s.model, "front": [0, s.cut],
                "rear": [s.cut, layers], "context": s.context, "executed_layers": False,
                "capabilities": split_capabilities(row)}

    def check(self):
        with ExitStack() as resources:
            peer, row = self._preflight(resources)
            _, catalog = resources.enter_context(self.session.reserve_idle_engine(require_unloaded=False))
            _, layers, model_id, spec = self._model(catalog)
            return self._describe(peer, layers, model_id, row=row, spec=spec)

    def prepare(self, plan):
        """Verify both classic stages and retain the front without running a prompt."""
        if plan.is_pipeline:
            raise ValueError("Preloading requires one local front and one remote rear stage.")
        with self._running(None, min(1024, plan.context // 2), None, plan, keep_resident=True) as result:
            return result[0]

    def generate(self, prompt, count):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > _MAX_PROMPT_CHARS:
            raise ValueError("비어 있지 않은 텍스트 프롬프트가 필요합니다 (최대 16,000자).")
        count = _integer(count, 1, _MAX_NEW, "출력 토큰")
        messages = [{"role": "user", "content": prompt}]
        with self._running(messages, count, False) as (ready, coordinator, tok, tokens, stop, _):
            begin = time.perf_counter()
            output = [token for token in coordinator.generate(tokens, count, stop) if token not in stop]
            return {**ready, "executed_layers": True, "executed_steps": coordinator.pos,
                    "prompt_tokens": len(tokens), "output_tokens": len(output),
                    "elapsed_s": round(time.perf_counter() - begin, 3), "text": tok.decode(output)}

    def stream_chat(self, messages, count, *, think, plan, budget=None, cancel=None, keep_resident=True, sampling=None):
        from .engine_session import _ThinkStreamSplitter
        if cancel:
            cancel()
        t_load_start = time.perf_counter_ns()
        with self._running(messages, count, think, plan, cancel, budget, keep_resident=keep_resident) as (_, coordinator, tok, tokens, stop, starts):
            load_ns = max(0, time.perf_counter_ns() - t_load_start)
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            splitter = _ThinkStreamSplitter(starts)
            generated = 0
            prompt_len = len(tokens)
            t_start = time.perf_counter_ns()
            t_first = None
            draft_stats: dict = {}
            gen_kwargs: dict = dict(check_cancel=cancel, sampling=sampling)
            if getattr(coordinator, "verify_capable", False) and getattr(plan, "spec_lookup", False):
                gen_kwargs.update(
                    spec_lookup=True,
                    draft_target=getattr(plan, "draft_target", 4),
                    draft_stats=draft_stats,
                )
            for tid in _paced_tokens(coordinator.generate(tokens, count, stop, **gen_kwargs), getattr(plan, "tps_limit", None), cancel, count):
                now_ns = time.perf_counter_ns()
                if t_first is None:
                    t_first = now_ns
                if tid in stop:
                    break
                generated += 1
                reason, content = splitter.feed(decoder.decode(tok.token_bytes(tid)))
                if reason or content:
                    yield {
                        "content": content,
                        "thinking": reason,
                        "load_duration": load_ns,
                        "prompt_eval_count": prompt_len,
                        "prompt_eval_duration": max(0, t_first - t_start),
                        "eval_count": generated,
                        "eval_duration": max(0, now_ns - t_first),
                        **draft_stats,
                    }
            t_end = time.perf_counter_ns()
            reason, content = splitter.feed(decoder.decode(b"", final=True))
            tail_reason, tail_content = splitter.flush()
            prompt_ns = max(0, (t_first if t_first is not None else t_end) - t_start)
            eval_ns = max(0, t_end - t_first) if t_first is not None else 0
            if reason or content or tail_reason or tail_content:
                yield {
                    "content": content + tail_content,
                    "thinking": reason + tail_reason,
                    "load_duration": load_ns,
                    "prompt_eval_count": prompt_len,
                    "prompt_eval_duration": prompt_ns,
                    "eval_count": generated,
                    "eval_duration": eval_ns,
                    **draft_stats,
                }
        # A terminal event also confirms RESET/release and child cleanup.
        yield {"done": True, "load_duration": load_ns, "prompt_eval_count": prompt_len, "eval_count": generated,
               "prompt_eval_duration": prompt_ns, "eval_duration": eval_ns,
               "done_reason": "length" if generated == count else "stop",
               **draft_stats}

    def _kick_segment_peer(self, peer, model, segments, context, kv_cache, *, cancel=None):
        if cancel:
            cancel()
        expected_segs = [[int(lo), int(hi)] for lo, hi in segments]
        row = peer.call({"op": "describe"})
        if (isinstance(row, dict) and row.get("protocol") == 2
                and row.get("segments") == expected_segs and row.get("context") == context):
            return "ready", row
        request = dict(op="prepare", model=model, context=context, segments=expected_segs)
        if kv_cache != "fp16":
            request["kv_cache"] = kv_cache
        status = self._check_prepare_reply(peer.call(request))
        if status == "ready":
            row = peer.call({"op": "describe"})
            if (isinstance(row, dict) and row.get("protocol") == 2
                    and row.get("segments") == expected_segs and row.get("context") == context):
                return "ready", row
            raise StageError("후단 모델 준비 실패")
        return "loading", None

    def _prepare_segment_peer(self, peer, model, segments, context, kv_cache, *, cancel=None, already_kicked=False):
        expected_segs = [[int(lo), int(hi)] for lo, hi in segments]
        request = dict(op="prepare", model=model, context=context, segments=expected_segs)
        if kv_cache != "fp16":
            request["kv_cache"] = kv_cache
        deadline = time.monotonic() + 905
        first = already_kicked
        while True:
            if cancel:
                cancel()
            if first:
                first = False
                time.sleep(0.5)
            row = peer.call({"op": "describe"})
            if (isinstance(row, dict) and row.get("protocol") == 2
                    and row.get("segments") == expected_segs and row.get("context") == context):
                return row
            status = self._check_prepare_reply(peer.call(request))
            if time.monotonic() >= deadline:
                raise StageError("후단 모델 준비 시간 초과")
            if status == "loading":
                time.sleep(0.5)
            else:
                row = peer.call({"op": "describe"})
                if (isinstance(row, dict) and row.get("protocol") == 2
                        and row.get("segments") == expected_segs and row.get("context") == context):
                    return row
                raise StageError("후단 모델 준비 실패")

    def prepare_pipeline(self, plan, peer_hosts):
        """Resolve and bind the same grouped stages as chat, without a decode lease."""
        (ready,) = self.stream_pipeline(None, min(1024, plan.context // 2), think=None, plan=plan,
                                        peer_hosts=peer_hosts)
        return ready

    def stream_pipeline(self, messages, count, *, think, plan, peer_hosts, budget=None, cancel=None, sampling=None):
        """Multi-PC / multi-segment pipeline (e.g. 1-2-3, 1-2-3-1, 1-2-1-3, 2-1) with grouped same-PC segments."""
        from .engine_session import _ThinkStreamSplitter
        if cancel:
            cancel()
        s = self.settings
        t_load_start = time.perf_counter_ns()
        with ExitStack() as resources:
            if hasattr(self.session, "unload_solo_if_idle"):
                self.session.unload_solo_if_idle()
            config, catalog = resources.enter_context(self.session.reserve_idle_engine())
            engine = config.default_engine_exe
            if engine is None or not engine.is_file():
                raise ValueError("Basalt 엔진 실행 파일이 없습니다.")
            model, layers, model_id, spec = self._model(catalog)
            if model["arch"] != "qwen4exp" or spec is not None:
                raise StageError("다수 PC·다중 구간 분산 추론은 현재 qwen4exp 모델만 지원합니다.")
            if (model["arch"], layers, s.model, s.context) != (plan.arch, plan.layers, plan.model, plan.context):
                raise StageError("saved layout mismatch")
            # 1. Kick off prepare on every unique remote PC concurrently so all PCs load in parallel.
            by_pc = plan.segments_by_pc()
            remote_model_map = dict(getattr(plan, "remote_models", ()))
            remote_peers = {}
            ready_rows = {}
            pending_peers = {}
            for pc_id, segs in by_pc.items():
                if pc_id == "local":
                    continue
                host, port = peer_hosts[pc_id]
                peer = resources.enter_context(
                    _close_stage_resource(Peer((host, port), s.key, timeout=5), f"peer_close_{pc_id}")
                )
                peer_model = remote_model_map.get(pc_id) or s.model
                status, row = self._kick_segment_peer(peer, peer_model, segs, s.context, s.kv_cache, cancel=cancel)
                remote_peers[pc_id] = (peer, segs, peer_model)
                if status == "ready":
                    ready_rows[pc_id] = row
                    if isinstance(getattr(peer, "sock", None), SocketType):
                        peer.close()
                else:
                    pending_peers[pc_id] = (peer, segs, peer_model)
            pool = resources.enter_context(ThreadPoolExecutor(max_workers=max(1, len(pending_peers)))) if pending_peers else None
            pending_futures = {
                pc_id: pool.submit(
                    self._prepare_segment_peer, peer, peer_model, segs, s.context, s.kv_cache,
                    cancel=cancel, already_kicked=True,
                )
                for pc_id, (peer, segs, peer_model) in pending_peers.items()
            }
            if cancel:
                cancel()
            arch = model["arch"]
            # 2. Explicit preload requires neither a tokenizer nor a synthetic prompt.
            if messages is not None:
                tok = _load_basalt_tokenizer(Path(model["path"]))
                endings = ("<|im_end|>", "<|endoftext|>")
                if isinstance(think, str):
                    tokens, starts = tokenize_chat_prompt(tok, messages, think=think, arch=arch)
                else:
                    plain = []
                    text = format_chatml_prompt(messages, think=think, arch=arch, plain_spans=plain)
                    starts = text.rstrip().endswith("<think>")
                    tokens = tok.encode(text, parse_special=True, plain=plain)
                stop = set()
                for word in endings:
                    eos = tok.encode(word, parse_special=True)
                    if len(eos) == 1:
                        stop.add(eos[0])
                if not tokens or len(tokens) + count > (budget if budget is not None else s.context + 1):
                    raise ValueError("입력과 출력 토큰이 설정된 컨텍스트를 초과합니다.")
            # 3. Reuse resident local NativeStage or launch ONE grouped local NativeStage concurrently.
            local_native = None
            local_segs = by_pc.get("local")
            can_cache_local = hasattr(self.session, "get_resident_split") and hasattr(self.session, "set_resident_split")
            if local_segs:
                cache = config.cache_dir / "native-manager"
                needs_engram = local_segs[0][0] == 0
                applied, engram = model, None
                if needs_engram:
                    if plan.engram_id:
                        applied = split_engram.apply(catalog, model, plan.engram_id, local_segs[0][1])
                    else:
                        applied = apply_modules(catalog, model,
                                                {"engram-module": self.session.pick_default_engram(model, catalog=catalog)},
                                                allow_unchecked=False)
                    engram = applied.get("engram_path")
                    if not engram:
                        raise ValueError("앞단에 사용할 호환 Engram 모듈을 선택하십시오.")
                selected_rank = getattr(plan, "rank_id", None)
                rank_settings = s
                if selected_rank is not None:
                    rank_path = split_rank.resolve(catalog, model, selected_rank)
                    rank_settings = replace(s, expert_profile=rank_path)
                local_key = ("v2", model_id, tuple(local_segs), s.context, s.kv_cache,
                             str(engram or ""), str(rank_settings.expert_profile or ""),
                             bool(s.expert_prediction))
                local_native = self.session.get_resident_split(local_key) if can_cache_local else None
                if local_native is None:
                    if can_cache_local:
                        self.session.unload_split(remote=False)
                    front_stack = ExitStack()
                    try:
                        if needs_engram:
                            ref = open_model_reference({**applied, "stage_segments": local_segs}, engram, cache)
                        else:
                            ref = open_model_reference({**model, "stage_segments": local_segs}, None, cache,
                                                       rear_stage_cut=local_segs[0][0])
                        engine_options = []
                        stage_engine_options(engine_options, model, rank_settings, layers, cache,
                                             legacy=True, rear=not needs_engram)
                        ref_obj = front_stack.enter_context(ref)
                        manifest = ref_obj.manifest_path
                        cmd = stage_model.command(engine, manifest, s, not needs_engram, count,
                                                  legacy=True, segments=local_segs, spec_window=16) + engine_options
                        if cancel:
                            cancel()
                        local_native = front_stack.enter_context(
                            _close_stage_resource(NativeStage(cmd, 3, timeout=900), "local_pipeline_close")
                        )
                        if hasattr(ref_obj, "release_ram_mappings"):
                            ref_obj.release_ram_mappings()
                    except BaseException:
                        front_stack.close()
                        raise
                    if can_cache_local:
                        remote_eps = tuple(
                            (peer.address[0], peer.address[1], peer.key)
                            for peer, _, _ in remote_peers.values()
                            if hasattr(peer, "address") and hasattr(peer, "key")
                        )
                        self.session.set_resident_split(
                            local_key, local_native, front_stack,
                            model_id=s.model, arch=arch, context=s.context, kv=s.kv_cache,
                            remote_peers=remote_eps, route=getattr(plan, "route", ""),
                        )
                    else:
                        resources.callback(front_stack.close)
            # Wait for all remote PCs that were loading in parallel, then validate shapes.
            width = local_native.shape["width"] if local_native is not None else None
            for pc_id, fut in pending_futures.items():
                ready_rows[pc_id] = fut.result()
                peer = remote_peers[pc_id][0]
                if isinstance(getattr(peer, "sock", None), SocketType):
                    peer.close()
            for pc_id, (peer, segs, peer_model) in remote_peers.items():
                row = ready_rows[pc_id]
                validate_peer_segments(row, model=None, layers=layers, segments=segs,
                                       context=s.context, width=width)
                if width is None:
                    width = row["width"]
                elif local_native is not None and local_native.shape["width"] != width:
                    raise StageError("로컬 구간과 원격 구간의 히든 크기가 일치하지 않습니다.")
            bind_split(self.session, local_native, plan, {pc: item[0] for pc, item in remote_peers.items()},
                       force=messages is None)
            if messages is None:
                yield {"ready": True, "model": s.model, "context": s.context, "layers": layers}
                return
            # 4. Open remote sessions and wire PipelineCoordinator in exact plan.steps order.
            endpoints = {}
            if local_native is not None:
                endpoints["local"] = local_native
            for pc_id, (peer, segs, peer_model) in remote_peers.items():
                peer.timeout = 130
                endpoints[pc_id] = PipelinePeer(peer, None, layers, segs, s.context, width=width)
            ordered_steps = [(endpoints[pc_id], seg_idx, lo, hi) for pc_id, seg_idx, lo, hi in plan.steps]
            coordinator = PipelineCoordinator(ordered_steps, layers, s.context, width)
            load_ns = max(0, time.perf_counter_ns() - t_load_start)
            prompt_len = len(tokens)
            try:
                decoder = codecs.getincrementaldecoder("utf-8")("replace")
                splitter = _ThinkStreamSplitter(starts)
                generated = 0
                t_start = time.perf_counter_ns()
                t_first = None
                draft_stats: dict = {}
                gen_kwargs: dict = dict(check_cancel=cancel, sampling=sampling)
                if getattr(coordinator, "verify_capable", False) and getattr(plan, "spec_lookup", False):
                    gen_kwargs.update(
                        spec_lookup=True,
                        draft_target=getattr(plan, "draft_target", 4),
                        draft_stats=draft_stats,
                    )
                for tid in _paced_tokens(coordinator.generate(tokens, count, stop, **gen_kwargs), getattr(plan, "tps_limit", None), cancel, count):
                    now_ns = time.perf_counter_ns()
                    if t_first is None:
                        t_first = now_ns
                    if tid in stop:
                        break
                    generated += 1
                    reason, content = splitter.feed(decoder.decode(tok.token_bytes(tid)))
                    if reason or content:
                        yield {
                            "content": content,
                            "thinking": reason,
                            "load_duration": load_ns,
                            "prompt_eval_count": prompt_len,
                            "prompt_eval_duration": max(0, t_first - t_start),
                            "eval_count": generated,
                            "eval_duration": max(0, now_ns - t_first),
                            **draft_stats,
                        }
                t_end = time.perf_counter_ns()
                reason, content = splitter.feed(decoder.decode(b"", final=True))
                tail_reason, tail_content = splitter.flush()
                prompt_ns = max(0, (t_first if t_first is not None else t_end) - t_start)
                eval_ns = max(0, t_end - t_first) if t_first is not None else 0
                if reason or content or tail_reason or tail_content:
                    yield {
                        "content": content + tail_content,
                        "thinking": reason + tail_reason,
                        "load_duration": load_ns,
                        "prompt_eval_count": prompt_len,
                        "prompt_eval_duration": prompt_ns,
                        "eval_count": generated,
                        "eval_duration": eval_ns,
                        **draft_stats,
                    }
            except BaseException:
                try:
                    coordinator.reset(release=True)
                except Exception as exc:
                    mark("pipeline_release", "failed", error=exc)
                if local_native is not None and getattr(local_native, "broken", False) and can_cache_local:
                    self.session.unload_split()
                raise
            else:
                coordinator.reset(release=True)
                if local_native is not None and getattr(local_native, "broken", False) and can_cache_local:
                    self.session.unload_split()
        yield {"done": True, "load_duration": load_ns, "prompt_eval_count": prompt_len, "eval_count": generated,
               "prompt_eval_duration": prompt_ns, "eval_duration": eval_ns,
               "done_reason": "length" if generated == count else "stop",
               **draft_stats}

    @contextmanager
    def _running(self, messages, count, think, plan=None, cancel=None, budget=None, *, keep_resident=False):
        s = self.settings
        if s.auto_stage_pair and s.stage_pair is None:
            pinned = ManagerNativeSplit(self.session, self._pinned_settings(plan, cancel))
            with pinned._running(messages, count, think, plan, cancel, budget, keep_resident=keep_resident) as result:
                yield result
            return
        t_load_start = time.perf_counter_ns()
        with ExitStack() as resources:
            local = None

            def reserve_front():
                nonlocal local
                if cancel:
                    cancel()
                if hasattr(self.session, "unload_solo_if_idle"):
                    self.session.unload_solo_if_idle()
                config, catalog = resources.enter_context(self.session.reserve_idle_engine())
                engine = config.default_engine_exe
                if engine is None or not engine.is_file():
                    raise ValueError("Basalt 엔진 실행 파일이 없습니다.")
                local = (config, catalog, engine)

            # Kick off rear preparation without blocking so front and rear load
            # their weights and engines simultaneously.
            peer, row = self._preflight(
                resources, prepare_worker=True, before_prepare=reserve_front,
                cancel=cancel, wait_for_prepare=False,
            )
            if local is None:
                reserve_front()
            if cancel:
                cancel()
            config, catalog, engine = local
            model, layers, model_id, spec = self._model(catalog, engram_id=getattr(plan, "engram_id", None))
            peer_model_id = None if (spec is None and (plan is not None or (s.rear_model and s.rear_model != s.model))) else model_id
            if plan and (model["arch"], layers, s.model, s.cut, s.context) != (
                    plan.arch, plan.layers, plan.model, plan.cut, plan.context):
                raise StageError("saved layout mismatch")
            ready = None
            rear_future = None
            if row is None:
                # Rear accepted op="prepare" and is loading concurrently.
                pool = resources.enter_context(ThreadPoolExecutor(max_workers=1))
                rear_future = pool.submit(self._prepare_peer, peer, cancel=cancel, already_kicked=True)
            else:
                try:
                    ready = self._describe(peer, layers, peer_model_id, row=row, spec=spec)
                except StageError as mismatch:
                    if not s.allow_prepare:
                        raise
                    stale = row
                    try:
                        status, ready_row = self._kick_prepare_peer(peer, cancel=cancel)
                    except StageError as prep_err:
                        if str(prep_err) == "후단이 이 프리셋의 원격 준비를 허용하지 않습니다.":
                            raise mismatch from None
                        raise
                    if status == "ready":
                        ready = self._describe(peer, layers, peer_model_id, row=ready_row, spec=spec)
                    else:
                        pool = resources.enter_context(ThreadPoolExecutor(max_workers=1))
                        rear_future = pool.submit(
                            self._prepare_peer, peer, cancel=cancel,
                            wait_while=lambda cur: cur == stale, already_kicked=True,
                        )
            # Release the idle preflight TCP connection if rear is already ready
            # so it does not time out while front loads.
            if rear_future is None and isinstance(getattr(peer, "sock", None), SocketType):
                peer.close()
            if cancel:
                cancel()
            applied, engram = model, None
            if spec is not None and model["arch"] == "deepseek41":
                engram = getattr(spec.deepseek_source.plan, "external_engram", None)
            if spec is None:
                if plan is not None and plan.engram_id:
                    applied = split_engram.apply(catalog, model, plan.engram_id, s.cut)
                else:
                    applied = apply_modules(catalog, model,
                                            {"engram-module": self.session.pick_default_engram(model, catalog=catalog)},
                                            allow_unchecked=False)
                engram = applied.get("engram_path")
                if not engram:
                    raise ValueError("앞단에 사용할 호환 Engram 모듈을 선택하십시오.")
            arch = model["arch"]
            if messages is not None:
                tok = _load_basalt_tokenizer(Path(applied["path"]))
                if arch == "deepseek41":
                    tokens, starts = tokenize_chat_prompt(tok, messages, think=think, arch=arch)
                    stop = native_stop_ids(tok, arch)
                    if not stop:
                        raise ValueError("DeepSeek 토크나이저에 EOS가 없습니다.")
                else:
                    endings = ("<turn|>", "<eos>") if arch == "gemma4" else ("<|im_end|>", "<|endoftext|>")
                    if arch == "qwen4exp" and isinstance(think, str):
                        tokens, starts = tokenize_chat_prompt(tok, messages, think=think, arch=arch)
                    else:
                        plain = []
                        text = format_chatml_prompt(messages, think=think, arch=arch, plain_spans=plain)
                        starts = text.rstrip().endswith("<think>")
                        tokens = tok.encode(text, parse_special=True, plain=plain)
                    stop = set()
                    for word in endings:
                        eos = tok.encode(word, parse_special=True)
                        if len(eos) == 1:
                            stop.add(eos[0])
                if not tokens or len(tokens) + count > (budget if budget is not None else s.context + 1):
                    raise ValueError("입력과 출력 토큰이 설정된 컨텍스트를 초과합니다.")
            cache = config.cache_dir / "native-manager"
            selected_rank = getattr(plan, "rank_id", None)
            rank_settings = s
            if selected_rank is not None:
                rank_path = split_rank.resolve(catalog, model, selected_rank)
                rank_settings = replace(s, expert_profile=rank_path)
            engine_options = []
            try:
                stage_engine_options(engine_options, model, rank_settings, layers, cache, legacy=spec is None, rear=False)
            except (ValueError, OSError, struct.error):
                if selected_rank is None:
                    raise
                raise split_rank.SplitRankError("선택한 전문가 순위 파일을 앞단 엔진에 적용할 수 없습니다.") from None
            can_cache_front = (keep_resident and hasattr(self.session, "get_resident_split")
                               and hasattr(self.session, "set_resident_split"))
            front_key = ("v1", model_id, s.cut, s.context, s.kv_cache,
                         str(engram or ""), str(rank_settings.expert_profile or ""),
                         bool(s.expert_prediction), spec.identity if spec else "")
            native = self.session.get_resident_split(front_key) if can_cache_front else None
            candidate = None
            if native is None:
                if can_cache_front:
                    self.session.unload_split(remote=False)
                front_stack = resources.enter_context(ExitStack())
                ref_obj = None
                if arch == "deepseek41":
                    manifest = front_stack.enter_context(stage_model.deepseek_manifest(model, cache, False, spec=spec))
                else:
                    ref_obj = front_stack.enter_context(
                        open_model_reference({**applied, "stage_segments": [(0, s.cut)]}, engram, cache)
                    )
                    manifest = ref_obj.manifest_path
                cmd = stage_model.command(engine, manifest, s, False, count, legacy=spec is None,
                                          spec_window=16 if spec is None else 1)
                cmd += engine_options
                if cancel:
                    cancel()
                native = front_stack.enter_context(
                    _close_stage_resource(NativeStage(cmd, 1, timeout=900), "front_close")
                )
                if ref_obj is not None and hasattr(ref_obj, "release_ram_mappings"):
                    ref_obj.release_ram_mappings()
                if spec:
                    stage_model.check_shape(native, s, spec, False)
                if can_cache_front:
                    candidate = front_stack
            if rear_future is not None:
                rear_row = rear_future.result()
                ready = self._describe(peer, layers, peer_model_id, row=rear_row, spec=spec)
                if isinstance(getattr(peer, "sock", None), SocketType):
                    peer.close()
            if candidate is not None:
                self.session.set_resident_split(
                    front_key, native, candidate.pop_all(),
                    model_id=s.model, arch=arch, context=s.context, kv=s.kv_cache,
                    remote_peers=((s.host, s.port, s.key),),
                    route=getattr(plan, "route", ""),
                )
            if can_cache_front and plan is not None:
                bind_split(self.session, native, plan, {getattr(plan, "peer", ""): peer}, force=messages is None)
            if messages is None:
                yield ready, None, None, (), set(), False
                return
            peer.timeout = 130
            try:
                coordinator = resources.enter_context(_split_session(native, peer, peer_model_id, layers, s.cut))
                if arch == "deepseek41":
                    coordinator.overlap_prefill = True
                yield ready, coordinator, tok, tokens, stop, starts
            finally:
                if can_cache_front and getattr(native, "broken", False):
                    self.session.unload_split()
