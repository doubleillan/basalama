"""Inspect DeepSeek41 GGUF byte ranges without opening a tensor payload.

This is a descriptor, not a loadable .basalt pack. In a GGUF the expert roles
are separate arrays; the native pack ABI interleaves gate/up/down per expert.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_LAYER = re.compile(r"^blk\.(\d+)\.")
_ROLES = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")


def inspect_deepseek_reference(path: str | Path) -> dict:
    """Resolve automatic GGUF split shards, or inspect one explicit layer slice."""
    root = Path(__file__).resolve().parents[1] / "tools"
    for directory in (root, root / "convert"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    from arch.deepseek41 import ENGRAM_TENSOR, DeepSeek41, engram_row_bytes
    from model_sections import ConvertError, GGUFFile, check_split, expand_shards

    first = Path(path).resolve(strict=True)
    files = [GGUFFile(p) for p in expand_shards(first)]
    check_split(files)
    metadata = files[0].metadata
    if metadata.get("general.architecture") != "deepseek41":
        raise ValueError("expected a DeepSeek41 GGUF")
    count = int(metadata.get("deepseek41.block_count", 0))
    if not 1 <= count <= 65536:
        raise ValueError("DeepSeek41 GGUF has no valid block count")
    tensors = {}
    layer_set = set()
    roles = {}
    unsupported_matrices = []
    for gguf in files:
        end = gguf.path.stat().st_size
        ranges = []
        for t in gguf.tensors:
            if t.name in tensors:
                raise ValueError(f"duplicate tensor {t.name}")
            off = gguf.data_start + t.offset
            if t.name == ENGRAM_TENSOR:
                row = engram_row_bytes(t.type_id, int(t.shape[0])) if len(t.shape) == 2 else 0
                n = row * int(t.shape[1]) if row and int(t.shape[0]) == 256 else None
            else:
                n = t.expected_bytes()
            if n is None or n <= 0 or off < gguf.data_start or off + n > end:
                raise ValueError(f"{gguf.path.name}: unsupported or truncated tensor {t.name}")
            ranges.append((off, off + n, t.name))
            tensors[t.name] = dict(path=str(gguf.path), offset=off, bytes=n,
                                   type_id=t.type_id, shape=list(t.shape))
            layer_match = _LAYER.match(t.name)
            if layer_match:
                layer = int(layer_match[1])
                if layer < count:
                    layer_set.add(layer)
            match = _ROLES.fullmatch(t.name)
            if match and int(match[1]) < count:
                layer = int(match[1])
                experts = int(metadata.get("deepseek41.expert_count", 0))
                if experts <= 0 or len(t.shape) != 3 or int(t.shape[2]) != experts or n % experts:
                    raise ValueError(f"invalid routed expert geometry for {t.name}")
                if int(t.shape[0]) <= 0 or (n // experts) <= 0:
                    raise ValueError(f"invalid expert stride for {t.name}")
                roles.setdefault(layer, {})[match[2]] = {
                    **tensors[t.name], "bytes_per_expert": n // experts,
                }
        ranges.sort()
        for previous, following in zip(ranges, ranges[1:]):
            if previous[1] > following[0]:
                raise ValueError(f"{gguf.path.name}: overlapping tensors {previous[2]} and {following[2]}")
        try:
            DeepSeek41().check_tensors({t.name: t for t in gguf.tensors})
        except ConvertError as exc:
            unsupported_matrices.append(str(exc))
    # Layer fragments cannot boot as whole models. Do not conflate layer coverage
    # or a recognized weight type with native backend or distributed support.
    coverage = sorted(layer_set)
    return {
        "format": "basalama.deepseek41.gguf-reference",
        "version": 1,
        "arch": "deepseek41",
        "sources": [str(g.path) for g in files],
        "declared_layers": count,
        "present_layers": coverage,
        "missing_layers": sorted(set(range(count)) - layer_set),
        "layers_missing_expert_roles": {
            str(layer): sorted({"gate", "up", "down"} - roles.get(layer, {}).keys())
            for layer in coverage
            if len(roles.get(layer, {})) != 3
        },
        "tensor_count": len(tensors),
        "embedded_engram": ENGRAM_TENSOR in tensors,
        "expert_type_ids": sorted({t["type_id"] for layer in roles.values() for t in layer.values()}),
        "pack_tensor_constraint_errors": unsupported_matrices,
        "native_ready": False,
        "native_blocker": "Basalt requires an interleaved experts section; this descriptor contains separate GGUF role ranges.",
        "tensors": tensors,
        "expert_layers": roles,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--summary", action="store_true", help="omit individual tensor ranges")
    args = parser.parse_args()
    manifest = inspect_deepseek_reference(args.model)
    if args.summary:
        for key in ("tensors", "expert_layers"):
            manifest.pop(key)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
