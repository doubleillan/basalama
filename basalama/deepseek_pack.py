"""Read-only inspection and direct solo use of full DeepSeek and Muse Glimmer Basalt v2 packs."""
from __future__ import annotations

import json
from pathlib import Path
import struct

_FORMAT = "basalt-pack"
_META_LIMIT = 32 * (1 << 20)
_TOKENS = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json")


def open_native_pack(path):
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
    arch = meta.get("arch") or (kv.get("general.architecture") if isinstance(kv, dict) else None)
    if not isinstance(kv, dict) or kv.get("general.architecture", arch) != arch:
        raise ValueError("Invalid native pack architecture.")
    if arch == "museglimmer":
        if meta.get("arch") != arch or "stage.recipe" in pack.sections or "stage_source" in meta or "illama_reference" in meta:
            raise ValueError("Muse Glimmer requires a full native pack.")
        layers, width = kv.get("museglimmer.block_count"), kv.get("museglimmer.embedding_length")
        if (layers, width) != (52, 6656):
            raise ValueError("Invalid Muse Glimmer 1.5 30B pack geometry.")
        _, size = section("gguf")
        for name in (*_TOKENS, "chat_template.jinja"):
            section("tokenizer/" + name, _META_LIMIT, allow_empty=(name == "merges.txt"))
        tensors = meta.get("tensors")
        if not isinstance(tensors, dict) or "token_embd.weight" not in tensors or "output.weight" not in tensors:
            raise ValueError("Missing Muse Glimmer weights.")
        for name, tensor in tensors.items():
            if not isinstance(tensor, dict) or tensor.get("section", "gguf") != "gguf":
                raise ValueError(f"Invalid Muse Glimmer tensor section: {name}")
            off, count = tensor.get("offset"), tensor.get("bytes")
            if type(off) is not int or type(count) is not int or off < 0 or count <= 0 or off + count > size:
                raise ValueError(f"Invalid Muse Glimmer tensor range: {name}")
        block = kv.get("museglimmer.dflash.block_size", 0)
        has_drafter = any(k.startswith("dflash.") for k in tensors)
        if type(block) is not int or (block != 0 and not 2 <= block <= 16) or bool(block) != has_drafter or bool(kv.get("museglimmer.dflash.block_count")) != has_drafter:
            raise ValueError("Inconsistent Muse Glimmer DFlash 2 metadata.")
        return pack, {
            "arch": "museglimmer", "format": _FORMAT,
            "name": meta.get("name") or kv.get("general.name") or file.stem,
            "structure": "dense", "layers": layers, "expert_count": 0, "embedding_length": width,
            "context_length": kv.get("museglimmer.context_length") or 131072,
            "engram_embedded": False,
            "dspark_embedded": False,
            "vision_embedded": bool(kv.get("museglimmer.vision.block_count")),
            "dflash_embedded": has_drafter, "dflash_block_size": block,
        }
    if not isinstance(kv, dict) or arch != "deepseek41":
        raise ValueError("This native pack path supports DeepSeek V4.1 and Muse Glimmer only.")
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


def open_deepseek_pack(path):
    pack, info = open_native_pack(path)
    if info["arch"] != "deepseek41":
        raise ValueError("Expected a DeepSeek V4.1 pack.")
    return pack, info


def _tokenizer_of(files: dict):
    import sys
    tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import tokenizer as ST

    vocab = json.loads(files["vocab.json"].decode("utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = [line for line in files["merges.txt"].decode("utf-8").splitlines() if line]
    types = json.loads(files["token_type.json"])
    pre = json.loads(files["tokenizer.json"].decode("utf-8")).get("pre", "qwen35") if "tokenizer.json" in files else "qwen35"
    return ST.Tokenizer(tokens, merges, types, pre=pre)


def load_pack_tokenizer(path):
    from serve.engine.modelfile import ModelFile
    pack = ModelFile(str(path))
    meta = json.loads(pack.read("meta")) if "meta" in pack.sections else {}
    if isinstance(meta, dict) and meta.get("arch") == "museglimmer" and "external_sources" in meta:
        tok = _tokenizer_of({name: pack.read("tokenizer/" + name) for name in _TOKENS})
        from serve.models.museglimmer import MuseGlimmer
        tok.muse_template = MuseGlimmer().template(pack.read("tokenizer/chat_template.jinja").decode("utf-8"))
        return tok
    pack, info = open_native_pack(path)
    tok = _tokenizer_of({name: pack.read("tokenizer/" + name) for name in _TOKENS})
    if info["arch"] == "museglimmer":
        from serve.models.museglimmer import MuseGlimmer
        tok.muse_template = MuseGlimmer().template(pack.read("tokenizer/chat_template.jinja").decode("utf-8"))
    return tok
