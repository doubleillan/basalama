"""Manager views for live expert placement and reusable Basalt profile assets."""
from __future__ import annotations

from collections import defaultdict
import hashlib
from pathlib import Path
import struct
import tempfile
import time
from typing import Any

from . import modules

TIER_FIELDS = ("gpu_experts", "ram_experts", "file_experts", "peer_experts")


def process_rank_source(process, spans):
    if process.poll() is not None or not isinstance(process.args, (list, tuple)):
        return None, ()
    args = process.args
    try:
        return Path(args[args.index("--expert-profile") + 1]), tuple(spans)
    except (ValueError, IndexError):
        return None, ()


def rank_view(path, spans) -> dict[str, Any]:
    if path is None:
        return {"supported": False, "orders": {}, "source": ""}
    try:
        _, _, _, _, pairs = modules._decode_rank(modules._rank_bytes(path), path.suffix.casefold() == ".prof")
    except (OSError, ValueError):
        return {"supported": False, "orders": {}, "source": ""}
    orders = defaultdict(list)
    for layer, expert in pairs:
        if not spans or any(lo <= layer < hi for lo, hi in spans):
            orders[str(layer)].append(expert)
    return {"supported": bool(orders), "orders": dict(orders), "source": path.name}


def placement_view(snapshot, activity):
    if not activity.get("layers") and not activity.get("cards"):
        return snapshot
    processes = []
    for process in snapshot.get("processes", []):
        if process["pid"] == activity.get("pid"):
            rows = []
            for layer in activity["layers"]:
                homes = {field: [] for field in TIER_FIELDS}
                for expert, tier in enumerate(layer["tier"]):
                    homes[TIER_FIELDS[tier]].append(expert)
                rows.append({"kind": "layers", "part": "experts", "layer": layer["layer"],
                             **homes, "n_expert": len(layer["tier"]), "recent_freq": layer["freq"]})
            for bus, card in activity.get("cards", {}).items():
                rows.append({"kind": "layers", "part": "expert_cache", "layer": -1,
                             "device": bus, "gpu_bytes": card["experts"], "expert_slots": card["expert_slots"],
                             "allocation_source": "engine-allocator"})
                if card["kv"] is not None:
                    rows.append({"kind": "kv", "part": "cache", "layer": -1, "device": bus,
                                 "gpu_bytes": card["kv"], "allocation_source": "engine-allocator"})
            # Process totals are measured separately from the engine's placement table.
            process = {**process, "placement": {"rows": rows, "sampled_at": activity.get("sampled_at") or time.time(),
                                                "read_only": True,
                       "reconciliation": {"os_ram_bytes": process.get("ram_bytes"),
                                          "os_gpu_bytes": process.get("gpu_bytes")}}}
        processes.append(process)
    return {**snapshot, "processes": processes}


def _asset(catalog, raw, *, basalt_hint, label=None):
    fmt, _, _, _, _ = modules._decode_rank(raw, basalt_hint)
    suffix = ".prof" if fmt == "basalt" else ".bin"
    digest = hashlib.sha256(raw).hexdigest()
    root = catalog.config.modules_dir / "rank"
    root.mkdir(parents=True, exist_ok=True)
    label = (label or "expert-rank").strip()
    if len(label) > 80 or not label or any(c in '\\/<>:"|?*' or ord(c) < 32 for c in label):
        raise ValueError("Invalid expert rank name.")
    target = root / f"{label.rstrip('. ')}-{digest[:20]}{suffix}"
    if not target.is_file() or modules._rank_bytes(target) != raw:
        with tempfile.NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            stream.write(raw)
        try:
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    info = modules.inspect_rank_file(target)
    modules.library(catalog, refresh=True)
    return info


def register_rank(catalog, path, label=None):
    if not isinstance(path, str) or not path or (label is not None and not isinstance(label, str)):
        raise ValueError("Select a local expert rank file.")
    source = Path(path)
    raw = modules._rank_bytes(source)
    return _asset(catalog, raw, basalt_hint=source.suffix.casefold() == ".prof", label=label or source.stem[:80])


def capture_rank(catalog, model, activity):
    """Use measured homes as ordering hints for the next engine load."""
    if not model or model.get("arch") != "qwen4exp" or activity.get("model") != model["id"]:
        return None
    nl, ne = model.get("layers"), model.get("expert_count")
    layers = activity.get("layers", [])
    if (type(nl) is not int or type(ne) is not int or not 0 < nl <= 4096 or not 0 < ne <= 65535
            or nl * ne > 2_000_000 or len(layers) != nl
            or any(row["layer"] != i or len(row["tier"]) != ne for i, row in enumerate(layers))):
        return None
    # Put all GPU-held experts first because some loaders consume the global order.
    order = {0: 0, 3: 1, 1: 2, 2: 3}
    pairs = sorted((order[tier], -row["freq"][expert], row["layer"], expert)
                   for row in layers for expert, tier in enumerate(row["tier"]))
    raw = b"".join(struct.pack("<ii", layer, expert) for _, _, layer, expert in pairs)
    return _asset(catalog, raw, basalt_hint=False, label="live-placement")
