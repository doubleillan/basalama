"""VRAM / RAM / SSD tier telemetry for basalama (zero third-party dependencies)."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


def host_ram_info() -> dict[str, Any]:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            total = st.ullTotalPhys
            avail = st.ullAvailPhys
            return {
                "total_gib": round(total / (1024**3), 2),
                "free_gib": round(avail / (1024**3), 2),
                "used_gib": round((total - avail) / (1024**3), 2),
                "load_pct": int(st.dwMemoryLoad),
            }
    return {"total_gib": 0.0, "free_gib": 0.0, "used_gib": 0.0, "load_pct": 0}


def gpu_vram_info() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
    except Exception:
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        try:
            gpus.append(
                {
                    "index": int(parts[0]),
                    "name": parts[1],
                    "used_mib": int(float(parts[2])),
                    "total_mib": int(float(parts[3])),
                    "free_mib": int(float(parts[4])),
                    "util_pct": int(float(parts[5])),
                    "temp_c": int(float(parts[6])),
                }
            )
        except ValueError:
            continue
    return gpus


def disk_tier_info(path: Path) -> dict[str, Any]:
    target = path if path.exists() else path.parent
    try:
        usage = shutil.disk_usage(str(target))
        return {
            "path": str(target),
            "total_gib": round(usage.total / (1024**3), 1),
            "free_gib": round(usage.free / (1024**3), 1),
        }
    except OSError:
        return {"path": str(target), "total_gib": 0.0, "free_gib": 0.0}


def collect_telemetry(models_dir: Path, cache_dir: Path, engine_status: dict[str, Any]) -> dict[str, Any]:
    return {
        "gpus": gpu_vram_info(),
        "ram": host_ram_info(),
        "ssd": {
            "models": disk_tier_info(models_dir),
            "cache": disk_tier_info(cache_dir),
        },
        "engine": engine_status,
    }
