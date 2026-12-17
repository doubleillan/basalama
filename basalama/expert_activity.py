"""Measured native decode lookups and current expert placement, scoped to one engine process."""
from __future__ import annotations

import threading
import time


class ExpertActivity:
    # Basalt locations: VRAM, peer, RAM, model file. Manager locations: VRAM, RAM, SSD, peer.
    _homes = str.maketrans("0123", "0312")
    _limit = 1_000_000

    def __init__(self):
        self._lock = threading.Lock()
        self._id = str(time.monotonic_ns())
        self._width = 0
        self._tiers = ""
        self._counts: list[int] = []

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
            for i, n in updates:
                self._counts[i] += n
        return True

    def view(self) -> dict:
        with self._lock:
            width, tiers, counts = self._width, self._tiers, self._counts.copy()
        if not width:
            return {"supported": False, "live": False, "source": "legacy-engine", "layers": []}
        return {
            "supported": True,
            "live": True,
            "source": "basalt-decode-lookups",
            "session_id": self._id,
            "n_experts": width,
            "layers": [
                {"layer": i // width, "tier": [int(t) for t in tiers[i:i + width]], "freq": counts[i:i + width]}
                for i in range(0, len(counts), width)
            ],
        }
