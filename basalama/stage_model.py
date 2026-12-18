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


def parse_kv_cache(value):
    if type(value) is not str or value not in ("fp16", "fp8"):
        raise ValueError("kv_cache must be fp16 or fp8")
    return value


def validate_kv_cache(model, value):
    # Gemma4's native stage passes the KV format into LoadRequest; Qwen35
    # and DeepSeek stages are FP16-only, as is the legacy Qwen4Exp contract.
    mode = parse_kv_cache(value)
    if mode == "fp8" and (
        model.get("arch") != "gemma4" or model.get("structure") != "dense"
        or model.get("expert_count") or model.get("stage_members")
    ):
        raise ValueError("FP8 distributed KV is supported only on dense Gemma4")
    return mode


def contract(model, settings, rear=False):
    kv = validate_kv_cache(model, settings.kv_cache)
    arch = model["arch"]
    path = Path(model["path"])
    layers = model["layers"]
    width = model["embedding_length"]
    if type(width) is not int or type(layers) is not int or width <= 0:
        raise ValueError("Invalid stage geometry")
    bound = None
    if arch == "deepseek41":
        from .deepseek_handoff import DeepseekHandoff
        if layers != 40 or width != 5120 or not settings.stage_pair:
            raise ValueError("DeepSeek 1214 requires a pinned front/rear stage_pair")
        handoff = DeepseekHandoff(0, 1, settings.context, settings.cut)
        size = handoff.payload_bytes
        bound = bind_stage_source(path, "rear" if rear else "front", cut=settings.cut)
        if bound.pin() != settings.stage_pair[int(rear)]:
            raise StageSourceMismatch("DeepSeek stage source digest mismatch")
        source = settings.stage_pair
        layout = handoff.wire_layout
    elif arch in ("qwen35", "gemma4"):
        if model.get("expert_count") or model.get("structure") != "dense":
            raise ValueError("Only dense Gemma4 and Qwen35 are supported")
        from .reference_loader import _ensure_basalt_tools_on_path
        _ensure_basalt_tools_on_path()
        from model_sections import GGUFFile
        gg = GGUFFile(path)
        if gg.metadata.get("general.architecture") != arch:
            raise ValueError("Catalog architecture changed")
        if arch == "qwen35" and any(t.name == f"blk.{layers-1}.nextn.eh_proj.weight" for t in gg.tensors):
            layers -= 1
        size, layout = ((width * 4, "residual-f32le") if arch == "gemma4" else (width * 2, "residual-bf16le"))
        source = _digest([path])
    else:
        raise ValueError("Unsupported native stage architecture")
    if not 0 < settings.cut < layers or not 0 < size <= MAX_ROW:
        raise ValueError("Invalid network cut or payload width")
    # Bind source bytes (including quantization), geometry and representation
    # in the existing v1 identity field. No new fields on the wire.
    data = [arch, source, layers, settings.cut, layout, size, f"kv-{kv}"]
    identity = hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()
    return Contract(layers, identity, size, bound)


@contextmanager
def deepseek_manifest(model, cache, rear, *, spec=None):
    from tools.model_file import ModelWriter

    role = "rear" if rear else "front"
    bound = bind_stage_source(model["path"], role) if spec is None else spec.deepseek_source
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
            writer.add_bytes("meta", json.dumps(meta).encode())
            writer.add_bytes("stage.recipe", json.dumps(plan.native_descriptor(), separators=(",", ":")).encode())
            if plan.engram:
                writer.add_bytes("stage.token_map", struct.pack("<129280i", *plan.engram.token_map))
            writer.close()
        finally:
            writer.f.close()
        bound.check()
        yield path


def command(engine, manifest, settings, rear, count, *, legacy=False):
    role = 2 if rear else 1
    mode = parse_kv_cache(settings.kv_cache)
    if legacy and mode != "fp16":
        raise ValueError("Legacy stage requires FP16 KV")
    cmd = [str(engine.resolve()), "--model", str(manifest), "--kv", mode, "--max-context",
           str(settings.context), "--max-new", str(count), "--serve", "--spec", "1"]
    if legacy:
        return cmd + ["--adapt-every", "0", "--exp", f"network-stage={role}", "--exp", f"network-cut={settings.cut}"]
    return cmd + ["--network-stage", str(role), "--network-cut", str(settings.cut)]


def check_shape(native, settings, spec, rear):
    lo, hi = (settings.cut, spec.layers) if rear else (0, settings.cut)
    if native.shape != dict(lo=lo, hi=hi, width=spec.width, context=settings.context):
        raise StageError("Native stage geometry does not match the request contract")
