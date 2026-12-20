"""Split a monolithic Muse Glimmer .basalt pack into:
  1. Base GGUF (text + native vision v.* tensors, plus basalt.tokenizer.* metadata)
  2. Separate DFlash2 drafter GGUF (dflash.* tensors, general.architecture = museglimmer-dflash)
  3. Optional separate Vision GGUF (--split-vision, v.* tensors, general.architecture = museglimmer-vision)

Streams tensor payloads in 32 MiB chunks (low RAM footprint, zero re-quantization).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from model_file import ModelFile  # noqa: E402

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGN = 32
CHUNK = 32 * 1024 * 1024

# GGUF value type IDs
T_UINT32 = 4
T_INT32 = 5
T_FLOAT32 = 6
T_BOOL = 7
T_STRING = 8
T_ARRAY = 9


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(k: str, v) -> bytes | None:
    out = bytearray(_pack_str(k))
    if isinstance(v, bool):
        out += struct.pack("<I?", T_BOOL, v)
    elif isinstance(v, int):
        out += struct.pack("<Ii" if v < 0 else "<II", T_INT32 if v < 0 else T_UINT32, v)
    elif isinstance(v, float):
        out += struct.pack("<If", T_FLOAT32, v)
    elif isinstance(v, str):
        out += struct.pack("<I", T_STRING) + _pack_str(v)
    elif isinstance(v, list):
        if not v:
            return None
        first = v[0]
        if isinstance(first, bool):
            out += struct.pack("<IIQ", T_ARRAY, T_BOOL, len(v))
            for item in v:
                out += struct.pack("<?", bool(item))
        elif isinstance(first, int):
            et = T_INT32 if any(x < 0 for x in v) else T_UINT32
            fmt = "<i" if et == T_INT32 else "<I"
            out += struct.pack("<IIQ", T_ARRAY, et, len(v))
            for item in v:
                out += struct.pack(fmt, int(item))
        elif isinstance(first, float):
            out += struct.pack("<IIQ", T_ARRAY, T_FLOAT32, len(v))
            for item in v:
                out += struct.pack("<f", float(item))
        elif isinstance(first, str):
            out += struct.pack("<IIQ", T_ARRAY, T_STRING, len(v))
            for item in v:
                out += _pack_str(str(item))
        else:
            return None
    else:
        return None
    return bytes(out)


def _write_gguf(out_path: Path, src_f, gguf_sec_off: int, kv: dict, tensor_items: list[tuple[str, dict]]):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kv_blobs = []
    for k, v in kv.items():
        blob = _pack_kv(k, v)
        if blob is not None:
            kv_blobs.append(blob)

    # Compute relative tensor offsets (32-byte aligned)
    rel_offsets = []
    cur = 0
    for _, t in tensor_items:
        cur = (cur + ALIGN - 1) // ALIGN * ALIGN
        rel_offsets.append(cur)
        cur += int(t["bytes"])

    with out_path.open("wb") as wf:
        wf.write(GGUF_MAGIC)
        wf.write(struct.pack("<IQQ", GGUF_VERSION, len(tensor_items), len(kv_blobs)))
        for b in kv_blobs:
            wf.write(b)
        for (name, t), rel_off in zip(tensor_items, rel_offsets):
            wf.write(_pack_str(name))
            shape = [int(d) for d in t["shape"]]
            wf.write(struct.pack("<I", len(shape)))
            for d in shape:
                wf.write(struct.pack("<Q", d))
            wf.write(struct.pack("<IQ", int(t["type_id"]), rel_off))
        # Pad header to ALIGN
        pos = wf.tell()
        pad = (ALIGN - (pos % ALIGN)) % ALIGN
        if pad:
            wf.write(b"\x00" * pad)
        data_start = wf.tell()

        # Stream tensor bytes
        for (_, t), rel_off in zip(tensor_items, rel_offsets):
            target = data_start + rel_off
            if wf.tell() < target:
                wf.write(b"\x00" * (target - wf.tell()))
            src_off = gguf_sec_off + int(t["offset"])
            rem = int(t["bytes"])
            src_f.seek(src_off)
            while rem > 0:
                buf = src_f.read(min(CHUNK, rem))
                if not buf:
                    raise EOFError(f"Unexpected EOF reading tensor at {src_off}")
                wf.write(buf)
                rem -= len(buf)


def split_pack(src_path: Path, out_base: Path, out_dflash: Path | None, out_vision: Path | None):
    mf = ModelFile(str(src_path))
    meta = mf.meta
    if meta.get("arch") != "museglimmer":
        raise ValueError(f"{src_path} is not a museglimmer .basalt pack (arch={meta.get('arch')!r})")
    gguf_sec = mf.sections["gguf"]
    gguf_off = gguf_sec[0]
    kv_all = dict(meta.get("gguf_kv") or {})
    tensors_all = meta.get("tensors") or {}

    base_tensors, dflash_tensors, vision_tensors = [], [], []
    for name, t in tensors_all.items():
        if name.startswith("dflash."):
            dflash_tensors.append((name, t))
        elif name.startswith("v.") and out_vision is not None:
            vision_tensors.append((name, t))
        else:
            base_tensors.append((name, t))

    # Build base KV (preserve tokenizer sections in basalt.tokenizer.*)
    base_kv = {k: v for k, v in kv_all.items()
               if not k.startswith("museglimmer.dflash.")
               and not (out_vision is not None and k.startswith("museglimmer.vision."))}
    base_kv["general.architecture"] = "museglimmer"
    for sec_name in ("tokenizer/tokenizer.json", "tokenizer/vocab.json", "tokenizer/merges.txt",
                     "tokenizer/token_type.json", "tokenizer/chat_template.jinja"):
        if sec_name in mf.sections:
            off, sz = mf.sections[sec_name]
            with src_path.open("rb") as tf:
                tf.seek(off)
                raw_txt = tf.read(sz).decode("utf-8")
            base_kv["basalt." + sec_name.replace("/", ".")] = raw_txt

    with src_path.open("rb") as src_f:
        print(f"Writing base GGUF ({len(base_tensors)} tensors) -> {out_base}", flush=True)
        _write_gguf(out_base, src_f, gguf_off, base_kv, base_tensors)

        if out_dflash is not None and dflash_tensors:
            df_kv = {k: v for k, v in kv_all.items() if k.startswith("museglimmer.dflash.")}
            df_kv["general.architecture"] = "museglimmer-dflash"
            df_kv["general.name"] = f"{kv_all.get('general.name', 'Muse Glimmer')} DFlash2"
            if "museglimmer.embedding_length" in kv_all:
                df_kv["museglimmer.embedding_length"] = kv_all["museglimmer.embedding_length"]
            print(f"Writing DFlash2 GGUF ({len(dflash_tensors)} tensors) -> {out_dflash}", flush=True)
            _write_gguf(out_dflash, src_f, gguf_off, df_kv, dflash_tensors)

        if out_vision is not None and vision_tensors:
            vis_kv = {k: v for k, v in kv_all.items() if k.startswith("museglimmer.vision.")}
            vis_kv["general.architecture"] = "museglimmer-vision"
            vis_kv["general.name"] = f"{kv_all.get('general.name', 'Muse Glimmer')} Vision"
            print(f"Writing Vision GGUF ({len(vision_tensors)} tensors) -> {out_vision}", flush=True)
            _write_gguf(out_vision, src_f, gguf_off, vis_kv, vision_tensors)
    print("Done.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pack", type=Path, help="Source Muse Glimmer .basalt pack")
    p.add_argument("--out-base", type=Path, required=True, help="Output base .gguf path")
    p.add_argument("--out-dflash", type=Path, default=None, help="Output separate DFlash2 .gguf path")
    p.add_argument("--out-vision", type=Path, default=None, help="Optional separate Vision .gguf path (omit to keep native vision embedded)")
    args = p.parse_args()
    split_pack(args.pack, args.out_base, args.out_dflash, args.out_vision)


if __name__ == "__main__":
    main()
