"""Request-time model contracts shared by Manager and native rear workers."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import struct
import tempfile

from .deepseek_stage_pins import BoundStageSource, bind_stage_source
from .native_stage import MAX_ROW, StageError


class StageSourceMismatch(ValueError):
    """A valid local candidate is not the operator's pinned stage source."""


@dataclass(frozen=True)
class Contract:
    layers: int
    identity: str
    width: int | None
    deepseek_source: BoundStageSource | None = field(default=None, compare=False, repr=False)


def _digest(paths):
    digest = hashlib.sha256()
    for path in paths:
        with Path(path).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


_KV_BY_ARCH = {
    "qwen4exp": ("fp16", "int8", "q4_0", "nvfp4", "k8v4", "k8v5"),
    "qwen35": ("fp16", "int8", "nvfp4", "k8v5"),
    "qwen35moe": ("fp16", "int8", "nvfp4", "k8v5"),
    "gemma4": ("fp16", "fp8"),
    "deepseek41": ("fp16", "fp8"),
    "museglimmer": ("fp16", "fp8", "int8", "nvfp4"),
}
_KV_TYPES_UI_BY_ARCH = {
    "qwen4exp": ("fp16", "int8", "q5_1", "q4_0", "nvfp4"),
    "qwen35": ("fp16", "int8", "q5_1", "nvfp4"),
    "qwen35moe": ("fp16", "int8", "q5_1", "nvfp4"),
    "gemma4": ("fp16", "fp8"),
    "deepseek41": ("fp16", "fp8"),
    "museglimmer": ("fp16", "fp8", "int8", "nvfp4"),
}
ALL_KV_MODES = frozenset(m for modes in _KV_BY_ARCH.values() for m in modes)


def parse_kv_cache(value):
    if type(value) is not str or value not in ALL_KV_MODES:
        raise ValueError("지원하지 않는 kv_cache 형식입니다.")
    return value


def allowed_kv_caches(model):
    arch = (model or {}).get("arch") or ""
    return list(_KV_BY_ARCH.get(arch, ("fp16",)))


def kv_types_for_ui(model):
    arch = (model or {}).get("arch") or ""
    return list(_KV_TYPES_UI_BY_ARCH.get(arch, ("fp16",)))


def supports_split_kv(model):
    arch = (model or {}).get("arch") or ""
    return arch in ("qwen4exp", "qwen35", "qwen35moe")


def split_kv_cache(mode):
    m = (mode or "fp16").strip().lower()
    if m == "k8v4":
        return "int8", "q4_0"
    if m == "k8v5":
        return "int8", "q5_1"
    return m, ""


def resolve_kv_cache(model, kv_k, kv_v=None):
    arch = (model or {}).get("arch") or ""
    k = (kv_k or "fp16").strip().lower() if isinstance(kv_k, str) else ""
    v_raw = (kv_v or "").strip().lower() if isinstance(kv_v, str) else ""
    if not v_raw and k in ("k8v4", "k8v5"):
        mode = k
    else:
        v = v_raw or k
        if k == v:
            mode = k
        elif k == "int8" and v == "q4_0":
            mode = "k8v4"
        elif k == "int8" and v == "q5_1":
            mode = "k8v5"
        else:
            raise ValueError(
                f"{arch or '이'} 모델은 K={k}, V={v} 비대칭 KV 조합을 지원하지 않습니다 "
                "(지원 비대칭 조합: K=int8+V=q4_0, K=int8+V=q5_1)."
            )
    return validate_kv_cache(model, mode)


def validate_kv_cache(model, value):
    mode = parse_kv_cache(value)
    allowed = allowed_kv_caches(model)
    if mode not in allowed:
        raise ValueError(f"이 모델({(model or {}).get('arch')})은 {', '.join(allowed)} KV 형식만 지원합니다.")
    return mode


_KV_BYTES_RATIO = {
    "fp16": 1.0,
    "fp8": 0.55,
    "int8": 0.55,
    "k8v5": 0.45,
    "k8v4": 0.40,
    "q4_0": 0.35,
    "nvfp4": 0.35,
}


def query_free_vram_mib() -> int | None:
    """Return free VRAM in MiB on GPU 0 via nvidia-smi, or None if unavailable."""
    import subprocess
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        )
        first = (out.splitlines() or [""])[0].strip()
        val = int(float(first))
        return val if val > 0 else None
    except Exception:
        return None


def auto_kv_resident_cells(arch: str, kv_mode: str, context: int, *, free_vram_mib: int | None = None,
                           rear: bool = False, layer_fraction: float = 1.0) -> int | None:
    """Guard against VRAM overflow by streaming excess KV cells from RAM when VRAM is tight.

    Returns a `--kv-resident` cell count when full KV would starve the expert cache,
    or None when full VRAM KV fits comfortably (or streaming is unsupported for this arch/kv).
    """
    if context <= 20480:
        return None
    frac = max(0.05, min(1.0, float(layer_fraction)))
    if arch == "qwen4exp":
        if kv_mode == "k8v4":
            return None
        min_cells = 20480
        # Reference: qwen4exp 48-layer fp16 session is ~3450 MiB at 131072 tokens;
        # scale by owned layer fraction now that network stages carve KV to owned layers.
        fixed_mib = 5200.0 if rear else 5800.0
        kv_mib_at_128k = 3450.0 * _KV_BYTES_RATIO.get(kv_mode, 1.0) * frac
    elif arch in ("qwen35", "qwen35moe"):
        if kv_mode not in ("fp16", "int8"):
            return None
        min_cells = 20480
        fixed_mib = 4500.0
        kv_mib_at_128k = 3000.0 * _KV_BYTES_RATIO.get(kv_mode, 1.0) * frac
    else:
        return None

    free_mib = query_free_vram_mib() if free_vram_mib is None else free_vram_mib
    if free_mib is None:
        return None
    est_kv_mib = (context / 131072.0) * kv_mib_at_128k
    headroom_mib = 2048.0  # keep at least 2 GiB for expert cache + prefill scratch
    avail_for_kv = free_mib - fixed_mib - headroom_mib
    if avail_for_kv >= est_kv_mib:
        return None
    # Clamp resident cells into [min_cells, context - 4096], aligned to 256.
    if avail_for_kv <= 0:
        safe = min_cells
    else:
        ratio = avail_for_kv / max(est_kv_mib, 1.0)
        safe = int((context * ratio) // 256) * 256
        safe = max(min_cells, min(safe, context - 4096))
    return safe if safe < context else None


def _covers(bounds, begin, end, total):
    return (isinstance(bounds, (tuple, list)) and len(bounds) == 2
            and all(type(i) is int for i in bounds)
            and 0 <= bounds[0] <= begin < end <= bounds[1] <= total)


def validate_stage_selection(model, settings, *, rear=False):
    """Reject impossible stage setups using catalog metadata only."""
    kv = validate_kv_cache(model, settings.kv_cache)
    arch, layers, cut = model.get("arch"), model.get("layers"), settings.cut
    if arch not in ("qwen4exp", "qwen35", "gemma4", "deepseek41"):
        raise ValueError("이 모델 아키텍처는 네이티브 분산 추론을 지원하지 않습니다.")
    if type(layers) is not int or type(cut) is not int or not 0 < cut < layers <= 1024:
        raise ValueError("분할 경계가 모델의 레이어 범위를 벗어났습니다.")
    members = model.get("stage_members")
    if members is not None and (
        not isinstance(members, (list, tuple)) or any(not isinstance(item, dict) for item in members)
    ):
        raise ValueError("모델 파일의 분할 구간 정보가 올바르지 않습니다.")
    if arch == "deepseek41":
        from .deepseek_handoff import CACHE_LAYER_CUT, EMBEDDING_WIDTH, LAYER_CUT, MODEL_LAYERS, DeepseekHandoff

        if layers != MODEL_LAYERS or model.get("embedding_length") != EMBEDDING_WIDTH:
            raise ValueError("DeepSeek 분산 추론은 1214의 모델 구성을 지원합니다.")
        if cut not in (LAYER_CUT, CACHE_LAYER_CUT):
            raise ValueError(f"DeepSeek 1214의 분할 경계는 {LAYER_CUT} 또는 {CACHE_LAYER_CUT}이어야 합니다.")
        handoff = DeepseekHandoff(0, 1, settings.context, cut)
        pins = settings.stage_pair
        if (not isinstance(pins, (list, tuple)) or len(pins) != 2
                or any(not isinstance(pin, str) or len(pin) != 64
                       or any(c not in "0123456789abcdef" for c in pin) for pin in pins)):
            raise ValueError("DeepSeek 1214는 해당 분할에 등록된 앞단·후단 파일 검증값(stage_pair)이 필요합니다.")
        begin, end = (cut, layers) if rear else (0, cut)
        spans = (item.get("stage") for item in members) if members else (model.get("stage"),)
        # The real catalog always supplies the stage field. Low-level callers
        # may omit it and defer extent validation to the GGUF planner.
        if (members or "stage" in model) and not any(_covers(bounds, begin, end, layers) for bounds in spans):
            raise ValueError(f"이 PC의 DeepSeek 1214 레이어 파일이 {begin}~{end - 1} 구간을 포함하지 않습니다.")
        return kv, handoff
    if arch in ("qwen35", "gemma4") and (model.get("expert_count") or model.get("structure") != "dense"):
        raise ValueError("Gemma 4와 Qwen35의 네이티브 분산 추론은 Dense 모델만 지원합니다.")
    bounds = model.get("stage")
    if members or (bounds is not None and not _covers(bounds, 0, layers, layers)):
        raise ValueError("이 분산 모델은 각 PC에 전체 모델 파일이 필요합니다.")
    return kv, None


def _bind_deepseek(model, role, **options):
    if role == "front":
        if model.get("engram_path"):
            options["engram"] = model["engram_path"]
        if model.get("_modules_dir"):
            options["modules_dir"] = model["_modules_dir"]
    return bind_stage_source(Path(model["path"]), role, **options)


def contract(model, settings, rear=False):
    kv, handoff = validate_stage_selection(model, settings, rear=rear)
    arch = model["arch"]
    path = Path(model["path"])
    layers = model["layers"]
    width = model.get("embedding_length")
    if type(width) is not int or width <= 0:
        raise ValueError("Invalid stage geometry")
    bound = None
    if arch == "deepseek41":
        size = handoff.payload_bytes
        if not 0 < size <= MAX_ROW:
            raise ValueError("Invalid network payload width")
        bound = _bind_deepseek(model, "rear" if rear else "front", cut=settings.cut)
        if bound.pin() != settings.stage_pair[int(rear)]:
            raise StageSourceMismatch("DeepSeek stage source digest mismatch")
        source = settings.stage_pair
        layout = handoff.wire_layout
    elif arch in ("qwen35", "gemma4"):
        from .reference_loader import _ensure_basalt_tools_on_path
        _ensure_basalt_tools_on_path()
        from model_sections import GGUFFile
        gg = GGUFFile(path)
        if gg.metadata.get("general.architecture") != arch:
            raise ValueError("Catalog architecture changed")
        if gg.metadata.get("split.count", 1) != 1:
            raise ValueError("이 분산 모델은 한 개의 전체 GGUF 파일이 필요합니다.")
        if arch == "qwen35" and any(t.name == f"blk.{layers-1}.nextn.eh_proj.weight" for t in gg.tensors):
            layers -= 1
        size, layout = ((width * 4, "residual-f32le") if arch == "gemma4" else (width * 2, "residual-bf16le"))
        # Reject an impossible base-layer cut or row before hashing the full GGUF.
        if not 0 < settings.cut < layers or not 0 < size <= MAX_ROW:
            raise ValueError("Invalid network cut or payload width")
        source = _digest([path])
    else:
        raise ValueError("Unsupported native stage architecture")
    # Bind source bytes (including quantization), geometry and representation
    # in the existing v1 identity field. No new fields on the wire.
    data = [arch, source, layers, settings.cut, layout, size, f"kv-{kv}"]
    identity = hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()
    return Contract(layers, identity, size, bound)


@contextmanager
def deepseek_manifest(model, cache, rear, *, spec=None):
    from tools.model_file import ModelWriter

    role = "rear" if rear else "front"
    bound = _bind_deepseek(model, role) if spec is None else spec.deepseek_source
    if bound is None or bound.role != role or Path(model["path"]).resolve(strict=True) != bound.path:
        raise ValueError("DeepSeek manifest source does not match the verified stage contract")
    bound.check()
    plan = bound.plan
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        path = Path(folder) / "network.basalt"
        writer = ModelWriter(str(path), exclusive=True)
        try:
            meta = {"format": "basalt", "version": 2, "arch": "deepseek41",
                    "gguf_kv": {"general.architecture": "deepseek41", "deepseek41.context_length": model["context_length"]},
                    "geometry": {"expert_used_count": 6}, "stage_source": str(plan.shards[0][0])}
            if external := getattr(plan, "external_engram", None):
                meta["stage_engram_source"] = str(external)
            writer.add_bytes("meta", json.dumps(meta).encode())
            writer.add_bytes("stage.recipe", json.dumps(plan.native_descriptor(), separators=(",", ":")).encode())
            if plan.engram:
                writer.add_bytes("stage.token_map", struct.pack("<129280i", *plan.engram.token_map))
            writer.close()
        finally:
            writer.f.close()
        bound.check()
        yield path


def command(engine, manifest, settings, rear, count, *, legacy=False, segments=None, spec_window=1):
    role = 2 if rear else 1
    mode = parse_kv_cache(settings.kv_cache)
    spec_n = max(1, min(16, int(spec_window or 1)))
    cmd = [str(engine.resolve()), "--model", str(manifest), "--kv", mode, "--max-context",
           str(settings.context), "--max-new", str(count), "--serve", "--spec", str(spec_n)]
    if segments:
        spec = ",".join(f"{int(lo)}:{int(hi)}" for lo, hi in segments)
        if legacy:
            return cmd + ["--adapt-every", "4", "--prefill", "512", "--network-segments", spec]
        return cmd + ["--network-segments", spec]
    if legacy:
        return cmd + ["--adapt-every", "4", "--prefill", "512", "--exp", f"network-stage={role}", "--exp", f"network-cut={settings.cut}"]
    return cmd + ["--network-stage", str(role), "--network-cut", str(settings.cut)]


def check_shape(native, settings, spec, rear):
    lo, hi = (settings.cut, spec.layers) if rear else (0, settings.cut)
    if native.shape != dict(lo=lo, hi=hi, width=spec.width, context=settings.context):
        raise StageError("Native stage geometry does not match the request contract")
