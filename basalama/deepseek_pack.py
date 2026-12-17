"""Read-only inspection and direct solo use of full DeepSeek Basalt v2 packs."""
from __future__ import annotations

import json
from pathlib import Path
import struct

_FORMAT = "basalt-pack"
_META_LIMIT = 32 * (1 << 20)
_TOKENS = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json")


def open_deepseek_pack(path):
    from serve.engine.modelfile import ModelFile
    file = Path(path)
    try:
        pack = ModelFile(str(file))
    except (struct.error, UnicodeError) as exc:
        raise ValueError("Invalid native Basalt pack header.") from exc
    total = file.stat().st_size

    def section(name, limit=None, allow_empty=False):
        if name not in pack.sections:
            raise ValueError(f"Native pack is missing {name}.")
        off, length = pack.section(name)
        if off < (64 << 10) or (length == 0 and not allow_empty) or off + length > total or (
                limit is not None and length > limit):
            raise ValueError(f"Invalid length for native pack section {name}.")
        return off, length

    section("meta", _META_LIMIT)
    meta = json.loads(pack.read("meta"))
    if not isinstance(meta, dict):
        raise ValueError("Native pack metadata must be an object.")
    kv = meta.get("gguf_kv")
    if not isinstance(kv, dict) or kv.get("general.architecture") != "deepseek41":
        raise ValueError("This native pack path supports DeepSeek V4.1 only.")
    if ("stage.recipe" in pack.sections or "stage_source" in meta
            or any(k in kv for k in ("basalama.stage.first_layer", "basalama.stage.last_layer"))):
        raise ValueError("A stage manifest is not a full DeepSeek model.")
    geo = meta.get("geometry")
    if not isinstance(geo, dict):
        raise ValueError("DeepSeek pack is missing model geometry.")
    layers, width, experts = (geo.get(k) for k in ("block_count", "embedding_length", "expert_count"))
    if any(type(x) is not int or x <= 0 for x in (layers, width, experts)):
        raise ValueError("Invalid DeepSeek pack geometry.")
    # Fail closed on staged/truncated files. Detailed tensor ranges are checked by the native engine.
    for name in ("dense", "engram"):
        section(name)
    if "experts_gguf" not in meta:
        section("experts")
        section("experts.layout", _META_LIMIT)
    for name in _TOKENS:
        section("tokenizer/" + name, _META_LIMIT, allow_empty=(name == "merges.txt"))
    embedded = "dspark/gguf" in pack.sections
    if embedded:
        start, size = section("dspark/gguf")
        with file.open("rb") as reader:
            reader.seek(start)
            if size < 24 or reader.read(4) != b"GGUF":
                raise ValueError("Native pack contains an invalid embedded DSpark section.")
    return pack, {
        "arch": "deepseek41", "format": _FORMAT, "name": meta.get("name") or kv.get("general.name"),
        "structure": "moe", "layers": layers, "expert_count": experts, "embedding_length": width,
        "context_length": kv.get("deepseek41.context_length"), "engram_embedded": True,
        "dspark_embedded": embedded,
    }


def load_pack_tokenizer(path):
    from serve.server import tokenizer_of
    pack, _ = open_deepseek_pack(path)
    return tokenizer_of({name: pack.read("tokenizer/" + name) for name in _TOKENS})
