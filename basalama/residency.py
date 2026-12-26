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


def _layer_spans(layer_ids: list[int]) -> list[list[int]]:
    if not layer_ids:
        return []
    ordered = sorted(set(layer_ids))
    spans: list[list[int]] = []
    for lid in ordered:
        if spans and lid == spans[-1][1] + 1:
            spans[-1][1] = lid
        else:
            spans.append([lid, lid])
    return spans


def placement_view(snapshot, activity):
    has_activity = bool(activity.get("layers") or activity.get("cards"))
    processes = []
    for process in snapshot.get("processes", []):
        os_gpu = int(process.get("gpu_bytes") or 0)
        os_ram = int(process.get("ram_bytes") or 0)
        comps = process.get("components") or []
        comp0 = comps[0] if comps else {}
        cache_k = comp0.get("cache_k")
        cache_v = comp0.get("cache_v")

        if has_activity and process["pid"] == activity.get("pid"):
            cards = activity.get("cards") or {}
            primary_bus = next(iter(cards.keys()), "GPU 0")
            total_card_experts_b = sum(int(c.get("experts") or 0) for c in cards.values())
            total_card_slots = sum(int(c.get("expert_slots") or 0) for c in cards.values())
            total_kv_b = sum(int(c.get("kv") or 0) for c in cards.values() if c.get("kv") is not None)

            layers = activity.get("layers") or []
            # A layer is a breakdown of the card pool, not an additional allocation.
            # Without slot sizes, keep expert IDs but do not invent bytes from OS totals.
            blob_b = total_card_experts_b / total_card_slots if total_card_slots else 0
            used_slots = sum(t == 0 for layer in layers for t in layer["tier"])
            split_pool = (len(cards) == 1 and total_card_slots and used_slots <= total_card_slots
                          and not any(3 in layer["tier"] for layer in layers))
            assigned = 0
            rows = []
            gpu_layer_ids: list[int] = []
            ram_layer_ids: list[int] = []
            file_layer_ids: list[int] = []
            sum_layer_gpu = 0
            sum_layer_ram = 0
            for layer in layers:
                homes = {field: [] for field in TIER_FIELDS}
                for expert, tier in enumerate(layer["tier"]):
                    homes[TIER_FIELDS[tier]].append(expert)
                assigned += len(homes["gpu_experts"])
                g_b = round(assigned * blob_b) - sum_layer_gpu if split_pool else 0
                r_b = int(round(len(homes["ram_experts"]) * blob_b))
                f_b = int(round(len(homes["file_experts"]) * blob_b))
                p_b = int(round(len(homes["peer_experts"]) * blob_b))
                lid = int(layer["layer"])
                if homes["gpu_experts"] or homes["peer_experts"]:
                    gpu_layer_ids.append(lid)
                if homes["ram_experts"]:
                    ram_layer_ids.append(lid)
                if homes["file_experts"]:
                    file_layer_ids.append(lid)
                sum_layer_gpu += g_b
                sum_layer_ram += r_b
                rows.append({
                    "kind": "layers", "part": "experts", "layer": lid,
                    "device": primary_bus,
                    **homes, "n_expert": len(layer["tier"]), "recent_freq": layer["freq"],
                    "gpu_bytes": g_b if split_pool or not homes["gpu_experts"] else None,
                    "ram_allocated_bytes": r_b if blob_b or not homes["ram_experts"] else None,
                    "file_bytes": f_b if blob_b or not homes["file_experts"] else None,
                    "peer_bytes": p_b,
                    "allocation_source": "engine-allocator" if total_card_slots > 0 else "process-telemetry",
                })

            for bus, card in cards.items():
                remaining = int(card["experts"]) - (sum_layer_gpu if split_pool else 0)
                if remaining > 0:
                    rows.append({
                        "kind": "layers", "part": "expert_cache_free" if split_pool else "expert_cache",
                        "layer": -1, "device": bus, "gpu_bytes": remaining,
                        "expert_slots": int(card["expert_slots"]) - (used_slots if split_pool else 0),
                        "allocation_source": "engine-allocator",
                    })
                if card.get("kv") is not None:
                    rows.append({
                        "kind": "kv", "part": "", "layer": -1, "device": bus,
                        "gpu_bytes": int(card["kv"]), "ram_bytes": 0, "file_bytes": 0,
                        "cache_k": cache_k, "cache_v": cache_v,
                        "allocation_source": "engine-allocator",
                    })

            if os_gpu or os_ram:
                modules = [c for c in comps if c.get("kind") in ("mtp", "engram", "mmproj")]
                module_gpu = sum(int(c.get("gpu_bytes") or 0) for c in modules)
                module_ram = sum(int(c.get("ram_bytes") or 0) for c in modules)
                rem_gpu = max(0, os_gpu - total_card_experts_b - total_kv_b - module_gpu)
                rem_ram = max(0, os_ram - sum_layer_ram - module_ram)
                if rem_gpu > 0 or rem_ram > 0:
                    rows.append({
                        "kind": "common", "part": "dense_and_runtime", "layer": -1, "device": primary_bus,
                        "gpu_bytes": rem_gpu, "ram_bytes": rem_ram, "ram_allocated_bytes": rem_ram, "file_bytes": 0,
                        "allocation_source": "process-telemetry",
                    })

            has_kv_row = any(r.get("kind") == "kv" for r in rows)
            for comp in comps:
                ckind = comp.get("kind")
                if ckind in ("mtp", "engram", "mmproj"):
                    rows.append({
                        "kind": ckind, "part": comp.get("name") or ckind, "layer": -1,
                        "device": primary_bus,
                        "gpu_bytes": int(comp.get("gpu_bytes") or 0),
                        "ram_bytes": int(comp.get("ram_bytes") or 0),
                        "ram_allocated_bytes": int(comp.get("ram_bytes") or 0),
                        "file_bytes": int(comp.get("file_bytes") or 0),
                        "allocation_source": comp.get("allocation_source") or "process-telemetry",
                    })
                elif ckind == "layers" and not has_kv_row and (comp.get("cache_k") or comp.get("context")):
                    rows.append({
                        "kind": "kv", "part": "", "layer": -1, "device": primary_bus,
                        "gpu_bytes": None, "ram_bytes": None, "file_bytes": None,
                        "cache_k": comp.get("cache_k"), "cache_v": comp.get("cache_v"),
                        "allocation_source": "process-telemetry",
                    })
                    has_kv_row = True

            tier_layers = {
                "gpu_bytes": _layer_spans(gpu_layer_ids),
                "ram_allocated_bytes": _layer_spans(ram_layer_ids),
                "file_bytes": _layer_spans(file_layer_ids),
            }
            process = {
                **process,
                "placement": {
                    "rows": rows,
                    "tier_layers": tier_layers,
                    "sampled_at": activity.get("sampled_at") or time.time(),
                    "read_only": not activity.get("writable"),
                    "reconciliation": {
                        "os_ram_bytes": process.get("ram_bytes"),
                        "os_gpu_bytes": process.get("gpu_bytes"),
                    },
                },
            }
        elif os_gpu > 0 or os_ram > 0:
            # Dense / non-MoE process or before first EXPERT_ACTIVITY sample: still report clean tier/KV breakdown
            rows = [{
                "kind": "layers", "part": "weights", "layer": -1, "device": "GPU 0",
                "gpu_bytes": os_gpu, "ram_bytes": os_ram, "ram_allocated_bytes": os_ram, "file_bytes": 0,
                "cache_k": cache_k, "cache_v": cache_v,
                "allocation_source": "process-telemetry",
            }]
            if cache_k or cache_v:
                rows.append({
                    "kind": "kv", "part": "", "layer": -1, "device": "GPU 0",
                    "cache_k": cache_k, "cache_v": cache_v, "allocation_source": "process-telemetry",
                })
            process = {
                **process,
                "placement": {
                    "rows": rows,
                    "sampled_at": time.time(),
                    "read_only": True,
                    "reconciliation": {
                        "os_ram_bytes": process.get("ram_bytes"),
                        "os_gpu_bytes": process.get("gpu_bytes"),
                    },
                },
            }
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
