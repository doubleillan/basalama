"""Opt-in two-stage inference for the local Manager, separate from ordinary chat."""

from __future__ import annotations

import hashlib
import math
import os
import struct
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from .engine_session import _load_basalt_tokenizer, format_chatml_prompt
from .modules import apply as apply_modules
from .native_stage import Coordinator, NativeStage, Peer, StageError, validate_peer_description
from .reference_loader import open_model_reference
from .runner import default_expert_profile

from .stage_link import Endpoint, probe, read_settings

_MAX_PROMPT_CHARS = 16000
_MAX_NEW = 128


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

    @classmethod
    def from_file(cls, path: Path) -> NativeSplitSettings:
        return cls.parse(read_settings(path), os.environ.get("BASALAMA_STAGE_KEY", ""))

    @classmethod
    def parse(cls, row, key: str) -> NativeSplitSettings:
        if isinstance(row, dict) and row.keys() == {"host", "port"}:
            endpoint = Endpoint(row["host"], row["port"], key.encode())
            return cls(None, endpoint.host, endpoint.port, 0, 0, endpoint.key)
        required = {"model", "host", "port", "cut", "context"}
        if not isinstance(row, dict) or not required <= row.keys() or row.keys() - (required | {"resident_budget_gib"}):
            raise ValueError("분산 실행 설정에 model, host, port, cut, context를 지정하십시오.")
        model = row["model"]
        if not isinstance(model, str) or not model.strip() or len(model) > 256:
            raise ValueError("분산 실행 모델 ID가 올바르지 않습니다.")
        endpoint = Endpoint(row["host"], row["port"], key.encode())
        budget = row.get("resident_budget_gib")
        if budget is not None and (type(budget) not in (int, float) or not 0 < budget <= 1024 or not math.isfinite(budget)):
            raise ValueError("resident_budget_gib는 0보다 크고 1024 이하이어야 합니다.")
        return cls(model, endpoint.host, endpoint.port,
                   _integer(row["cut"], 2, 1023, "cut"), _integer(row["context"], 64, 131072, "context"),
                   endpoint.key, budget)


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


class ManagerNativeSplit:
    def __init__(self, session, settings: NativeSplitSettings):
        self.session = session
        self.settings = settings

    def _model(self, catalog):
        catalog.refresh()
        model = catalog.get(self.settings.model)
        if not model or model.get("arch") != "qwen4exp" or model.get("stage_members"):
            raise ValueError("이 테스트에는 전체 Qwen4Exp GGUF 모델이 필요합니다.")
        layers = _integer(model.get("layers"), self.settings.cut + 1, 1024, "layers")
        return model, layers, _sampled_model_id(Path(model["path"]))

    def _peer(self, timeout=5):
        return Peer((self.settings.host, self.settings.port), self.settings.key, timeout=timeout)

    def connect(self):
        s = self.settings
        return probe(Endpoint(s.host, s.port, s.key))

    def _preflight(self, resources):
        if self.settings.model is None:
            raise ValueError("연결 전용 설정입니다. 모델과 분할 설정이 필요합니다.")
        peer = self._peer()
        resources.callback(peer.close)
        # A v1 describe also works on workers predating hello. Do this before
        # refreshing the catalog, fingerprinting the GGUF or reading the PLE.
        row = peer.call({"op": "describe"})
        if row == {"error": "model not ready"}:
            raise StageError("작업기 연결 및 인증 성공 · 모델 미준비")
        if type(row.get("protocol")) is not int or row["protocol"] != 1:
            raise StageError("작업기 프로토콜 버전이 일치하지 않습니다.")
        return peer, row

    def _describe(self, peer, layers, model_id, *, row=None):
        s = self.settings
        if row is None:
            row = peer.call({"op": "describe"})
        try:
            validate_peer_description(row, model=model_id, layers=layers, cut=s.cut, context=s.context)
        except StageError as exc:
            raise StageError("후단 모델·레이어 범위·컨텍스트가 일치하지 않습니다.") from exc
        # Return only fields checked above; do not echo arbitrary worker data
        # or the stage authentication key to the Manager.
        return {"rear_ready": True, "model": s.model, "front": [0, s.cut],
                "rear": [s.cut, layers], "context": s.context}

    def check(self):
        with ExitStack() as resources:
            peer, row = self._preflight(resources)
            _, catalog = resources.enter_context(self.session.reserve_idle_engine(require_unloaded=False))
            _, layers, model_id = self._model(catalog)
            return self._describe(peer, layers, model_id, row=row)

    def generate(self, prompt, count):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > _MAX_PROMPT_CHARS:
            raise ValueError("비어 있지 않은 텍스트 프롬프트가 필요합니다 (최대 16,000자).")
        count = _integer(count, 1, _MAX_NEW, "출력 토큰")
        s = self.settings
        with ExitStack() as resources:
            peer, row = self._preflight(resources)
            config, catalog = resources.enter_context(self.session.reserve_idle_engine())
            model, layers, model_id = self._model(catalog)
            ready = self._describe(peer, layers, model_id, row=row)
            applied = apply_modules(catalog, model,
                                    {"engram-module": self.session.pick_default_engram(model, catalog=catalog)},
                                    allow_unchecked=False)
            engram = applied.get("engram_path")
            if not engram:
                raise ValueError("앞단에 사용할 호환 Engram 모듈을 선택하십시오.")
            engine = config.default_engine_exe
            if engine is None or not engine.is_file():
                raise ValueError("Basalt 엔진 실행 파일이 없습니다.")
            tok = _load_basalt_tokenizer(Path(applied["path"]))
            prefix = "<|im_start|>user\n"
            text = format_chatml_prompt([{"role": "user", "content": prompt}], think=False, arch=model["arch"])
            tokens = tok.encode(text, parse_special=True, plain=[(len(prefix), len(prefix) + len(prompt))])
            if not tokens or len(tokens) + count - 1 > s.context:
                raise ValueError("입력과 출력 토큰이 설정된 컨텍스트를 초과합니다.")
            stop = set()
            for word in ("<|im_end|>", "<|endoftext|>"):
                eos = tok.encode(word, parse_special=True)
                if len(eos) == 1:
                    stop.add(eos[0])
            ref = resources.enter_context(open_model_reference(applied, engram, config.cache_dir / "native-manager"))
            cmd = [str(engine.resolve()), "--model", str(ref.manifest_path), "--kv", "fp16", "--max-context", str(s.context),
                   "--max-new", str(count), "--serve", "--spec", "1", "--adapt-every", "0",
                   "--exp", "network-stage=1", "--exp", f"network-cut={s.cut}"]
            profile = default_expert_profile(model["arch"], layers, model.get("expert_count"))
            if profile and profile.is_file():
                cmd += ["--expert-profile", str(profile)]
            if s.resident_budget_gib is not None:
                cmd += ["--resident-experts", "--resident-budget-gib", str(s.resident_budget_gib)]
            native = NativeStage(cmd, 1, timeout=900)
            resources.callback(native.close)
            peer.timeout = 130
            coordinator = Coordinator(native, peer, model_id, layers, s.cut)
            resources.callback(coordinator.reset, release=True)
            begin = time.perf_counter()
            output = [token for token in coordinator.generate(tokens, count, stop) if token not in stop]
            return {**ready, "executed_layers": True, "prompt_tokens": len(tokens), "output_tokens": len(output),
                    "elapsed_s": round(time.perf_counter() - begin, 3), "text": tok.decode(output)}
