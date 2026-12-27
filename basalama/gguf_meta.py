"""Header-only GGUF metadata and tensor descriptor reader (never reads tensor payloads)."""

from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Any, Optional

HEADER_SCHEMA = 3  # DeepSeek gate weights alone do not contain the Engram lookup table.

# Standard GGML tensor type IDs relevant to model/module inspection
GGML_TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    39: "MXFP4",
    40: "NVFP4",
    45: "NVFP4_PLANES",
    46: "MXFP8",
}

_SCALAR_FMTS = {
    0: "B",
    1: "b",
    2: "H",
    3: "h",
    4: "I",
    5: "i",
    6: "f",
    7: "?",
    10: "Q",
    11: "q",
    12: "d",
}

_WANT_ARRAY_KEYS = {
    "qwen4exp.ple.layers",
    "qwen4exp.ple.head_vocab_sizes",
    "qwen4exp.ple.head_offsets",
}

_EXPERT_RE = re.compile(r"ffn_(?:up|down|gate|gate_up)_(?:ch)?exps")


def read_gguf_header(path: str | Path) -> Optional[dict[str, Any]]:
    """Read GGUF header metadata and key tensor descriptors without reading tensor data."""
    p = Path(path)
    with p.open("rb") as f:
        if f.read(4) != b"GGUF":
            return None

        def r(fmt: str):
            size = struct.calcsize("<" + fmt)
            buf = f.read(size)
            if len(buf) != size:
                raise struct.error("unexpected EOF in GGUF header")
            return struct.unpack("<" + fmt, buf)[0]

        def s() -> str:
            n = r("Q")
            buf = f.read(n)
            if len(buf) != n:
                raise struct.error("unexpected EOF in GGUF string")
            return buf.decode("utf-8", "replace")

        def read_val(t: int, key: str):
            if t == 8:
                return s()
            if t == 9:
                et = r("I")
                n = r("Q")
                keep = key in _WANT_ARRAY_KEYS or key.endswith(".ple.layers") or key.endswith(".ple.head_vocab_sizes") or key.endswith(".ple.head_offsets")
                if et == 8:
                    if keep and n <= 256:
                        return [s() for _ in range(n)]
                    for _ in range(n):
                        slen = r("Q")
                        f.seek(slen, 1)
                    return None
                fmt = _SCALAR_FMTS.get(et)
                if fmt is None:
                    raise struct.error(f"unknown GGUF array element type {et}")
                elem_size = struct.calcsize("<" + fmt)
                if keep and n <= 1024:
                    raw = f.read(n * elem_size)
                    return list(struct.unpack("<" + fmt * n, raw))
                if n:
                    f.seek(n * elem_size, 1)
                return None
            fmt = _SCALAR_FMTS.get(t)
            if fmt is None:
                raise struct.error(f"unknown GGUF scalar type {t}")
            return r(fmt)

        version = r("I")
        n_tensors = r("Q")
        n_kv = r("Q")
        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = s()
            vtype = r("I")
            val = read_val(vtype, key)
            if val is not None:
                meta[key] = val

        expert_tensor = False
        expert_type_ids: set[int] = set()
        engram_tensor: Optional[dict[str, Any]] = None
        engram_embedded = False

        for _ in range(n_tensors):
            tname = s()
            ndims = r("I")
            shape = [r("Q") for _ in range(ndims)]
            ttype = r("I")
            toffset = r("Q")
            if _EXPERT_RE.search(tname):
                expert_tensor = True
                expert_type_ids.add(ttype)
            if tname == "per_layer_token_embd.weight":
                engram_embedded = True
                engram_tensor = {
                    "name": tname,
                    "shape": shape,
                    "type_id": ttype,
                    "type_name": GGML_TYPES.get(ttype, f"TYPE_{ttype}"),
                    "offset": toffset,
                }
            elif meta.get("general.architecture") != "deepseek41" and "engram" in tname.lower():
                engram_embedded = True

        alignment = int(meta.get("general.alignment", 32) or 32)
        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment

    arch = meta.get("general.architecture")
    experts = meta.get(f"{arch}.expert_count", meta.get("deepseek41.n_routed_experts")) if arch else None
    structure = (
        "moe"
        if expert_tensor or (isinstance(experts, int) and experts > 0)
        else "dense"
        if n_tensors or experts == 0
        else "unknown"
    )
    stage = None
    if "illama.stage.lo" in meta and "illama.stage.hi" in meta:
        stage = [meta["illama.stage.lo"], meta["illama.stage.hi"]]
    first_key, last_key = "basalama.stage.first_layer", "basalama.stage.last_layer"
    if arch == "deepseek41" and (first_key in meta or last_key in meta):
        first, last = meta.get(first_key), meta.get(last_key)
        count = meta.get("deepseek41.block_count")
        if (type(first) is not int or type(last) is not int or not 0 <= first <= last or
                (type(count) is int and last >= count)):
            raise struct.error("invalid declared DeepSeek stage bounds")
        stage = [first, last + 1]  # Basalama GGUF metadata stores the last layer inclusively.
    ple_width = meta.get(f"{arch}.embedding_length_per_layer_input") if arch else None
    ple_layers = meta.get(f"{arch}.ple.layers") if arch else None
    ple_head_sizes = meta.get(f"{arch}.ple.head_vocab_sizes") if arch else None
    ple_head_offsets = meta.get(f"{arch}.ple.head_offsets") if arch else None

    return {
        "schema": HEADER_SCHEMA,
        "version": version,
        "n_tensors": n_tensors,
        "data_start": data_start,
        "arch": arch,
        "name": meta.get("general.name"),
        "size_label": meta.get("general.size_label"),
        "structure": structure,
        "expert_count": experts,
        "expert_types": sorted(GGML_TYPES.get(t, f"TYPE_{t}") for t in expert_type_ids),
        "layers": meta.get(f"{arch}.block_count") if arch else None,
        "ds_layers": meta.get("deepseek41.num_hidden_layers"),
        "embedding_length": meta.get(f"{arch}.embedding_length") if arch else None,
        "context_length": meta.get(f"{arch}.context_length") if arch else None,
        "mtp": meta.get(f"{arch}.nextn_predict_layers", 0) if arch else 0,
        "mtp_expert_format": meta.get("illama.mtp.expert_format"),
        "stage": stage,
        "engram_embedded": engram_embedded,
        "ple_tensor": engram_tensor,
        "ple": {
            "layers": ple_layers,
            "width": ple_width,
            "head_vocab_sizes": ple_head_sizes,
            "head_offsets": ple_head_offsets,
        }
        if ple_layers or ple_width
        else None,
        "clip": {
            "projector_type": meta.get("clip.projector_type") or meta.get("clip.vision.projector_type"),
            "projection_dim": meta.get("clip.vision.projection_dim"),
            "embedding_length": meta.get("clip.vision.embedding_length"),
            "heads": meta.get("clip.vision.attention.head_count"),
            "ffn": meta.get("clip.vision.feed_forward_length"),
            "patch": meta.get("clip.vision.patch_size"),
        }
        if arch == "clip" or meta.get("clip.projector_type")
        else None,
        "dflash": {
            "embedding_length": meta.get("dflash.embedding_length") or meta.get("museglimmer.embedding_length"),
            "markov_rank": meta.get("dflash.dspark.markov_rank"),
            "block_size": meta.get("museglimmer.dflash.block_size"),
        }
        if arch in ("dflash", "museglimmer-dflash")
        else None,
        "vision_embedded": bool(meta.get("museglimmer.vision.block_count")) if arch == "museglimmer" else False,
        "dflash_embedded": bool(meta.get("museglimmer.dflash.block_count")) if arch == "museglimmer" else False,
        "dflash_block_size": int(meta.get("museglimmer.dflash.block_size") or 0) if arch == "museglimmer" else 0,
    }
