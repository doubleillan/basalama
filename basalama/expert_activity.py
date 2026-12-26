"""Measured native decode lookups and current expert placement, scoped to one engine process."""
from __future__ import annotations

import hashlib
import threading
import time

from serve.engine.console import parse_cards


from .placement_control import Control


class ExpertActivity:
    # Basalt locations: VRAM, peer, RAM, model file. Manager locations: VRAM, RAM, SSD, peer.
    _homes = str.maketrans("0123", "0312")
    _limit = 1_000_000

    def __init__(self):
        self.control = Control(self)
        self._lock = threading.Lock()
        self._id = str(time.monotonic_ns())
        self._width = 0
        self._tiers = ""
        self._counts: list[int] = []
        self._cards: dict = {}
        self._sampled_at = None

    def feed(self, line: str) -> bool:
        fields = line.split(maxsplit=3)
        if len(fields) != 4 or fields[0] != "EXPERT_ACTIVITY":
            return False
        _, text_width, homes, counts = fields
        if not text_width.isascii() or not text_width.isdecimal() or len(text_width) > 7:
            return False
        width = int(text_width)
        if not 0 < width <= len(homes) <= self._limit or len(homes) % width or homes.strip("0123"):
            return False
        updates = []
        last = -1
        if counts != "-":
            try:
                for item in counts.split(","):
                    key, count = item.split(":")
                    if not (key.isascii() and key.isdecimal() and len(key) <= 7
                            and count.isascii() and count.isdecimal() and len(count) <= 10):
                        return False
                    i, n = int(key), int(count)
                    if not (last < i < len(homes) and 0 < n <= 0xFFFFFFFF):
                        return False
                    updates.append((i, n))
                    last = i
            except ValueError:
                return False
        tiers = homes.translate(self._homes)
        with self._lock:
            if self._width and (width != self._width or len(tiers) != len(self._counts)):
                return False
            if not self._width:
                self._width = width
                self._counts = [0] * len(tiers)
            self._tiers = tiers
            self._sampled_at = time.time()
            for i, n in updates:
                self._counts[i] += n
        return True

    def feed_cards(self, fields: str) -> None:
        cards = {bus: row for bus, row in parse_cards(fields).items() if bus
                 and row["experts"] >= 0 and (row["kv"] is None or row["kv"] >= 0)}
        if cards:
            with self._lock:
                self._cards = cards

    def layer_tiers(self, layer: int) -> list[int]:
        with self._lock:
            start = layer * self._width
            return list(map(int, self._tiers[start:start + self._width]))

    def view(self) -> dict:
        with self._lock:
            width, tiers, counts = self._width, self._tiers, self._counts.copy()
            cards, sampled_at = self._cards.copy(), self._sampled_at
        if not width:
            return {"supported": False, "live": False, "source": "legacy-engine", "layers": [], "cards": cards}
        return {
            "supported": True,
            "writable": self.control.ready.is_set(),
            "live": True,
            "source": "basalt-decode-lookups",
            "session_id": self._id,
            "sampled_at": sampled_at,
            "cards": cards,
            "n_experts": width,
            "layers": [
                {"layer": i // width, "tier": [int(t) for t in tiers[i:i + width]], "freq": counts[i:i + width]}
                for i in range(0, len(counts), width)
            ],
        }


def stage_activity(native, model: str) -> dict:
    """Keep only the layers this stage owns, using their global layer IDs."""
    if (native is None or getattr(native, "broken", False)
            or native.process.poll() is not None or not getattr(native, "expert_activity_supported", False)):
        return {}
    snapshot = native.expert_activity.view()
    spans = native.segments
    snapshot["layers"] = [row for row in snapshot["layers"]
                          if any(lo <= row["layer"] < hi for lo, hi in spans)]
    return {**snapshot, "pid": native.process.pid, "model": model}


def merge_activity(samples: list[tuple[str, dict]]) -> dict:
    """Combine different slices of one model without double-counting replicated layers."""
    active = [(pc, view) for pc, view in samples if view.get("supported") and view.get("layers")]
    if not active:
        return {"supported": False, "live": False, "scope": "none", "source": "unavailable", "layers": []}
    model = active[0][1].get("model")
    width = active[0][1]["n_experts"]
    # Allow mixed-quant / fine-tune / different-folder-name distributed splits across PCs:
    # same expert width with non-overlapping layers belongs to the same active distributed run.
    matching = [(pc, view) for pc, view in active if view["n_experts"] == width]
    layers = {}
    owners = {}
    for pc, view in matching:
        for row in view["layers"]:
            layer = row["layer"]
            if layer not in layers:
                layers[layer] = row
                owners[layer] = pc
    seen = set(owners.values())
    contributing = [(pc, view) for pc, view in matching if pc in seen]
    identity = hashlib.sha256(repr([(pc, view.get("session_id")) for pc, view in contributing]).encode()).hexdigest()
    scope = "all" if len(seen) > 1 else "local" if "local" in seen else "remote"
    return {
        "supported": True, "live": any(view.get("live") for _, view in contributing),
        "scope": scope, "source": "basalt-decode-lookups", "model": model,
        "n_experts": width, "session_id": identity, "layer_pcs": owners,
        "layers": [layers[key] for key in sorted(layers)],
    }
