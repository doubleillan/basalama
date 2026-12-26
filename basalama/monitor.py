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


class _GpuValue(ctypes.Structure):
    _fields_ = [("status", ctypes.c_ulong), ("bytes", ctypes.c_longlong)]


class _GpuItem(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("value", _GpuValue)]


def _dedicated_memory() -> dict[int, int]:
    """Read Windows dedicated usage across adapters. WDDM can report N/A in nvidia-smi."""
    pdh = ctypes.WinDLL("pdh")
    handle = ctypes.c_void_p
    word = ctypes.c_ulong
    pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(handle)]
    pdh.PdhAddEnglishCounterW.argtypes = [handle, ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(handle)]
    pdh.PdhCollectQueryData.argtypes = [handle]
    pdh.PdhGetFormattedCounterArrayW.argtypes = [handle, word, ctypes.POINTER(word), ctypes.POINTER(word), handle]
    pdh.PdhCloseQuery.argtypes = [handle]
    query, counter = handle(), handle()
    if pdh.PdhOpenQueryW(None, 0, ctypes.byref(query)):
        return {}
    try:
        path = r"\GPU Process Memory(*)\Dedicated Usage"
        if pdh.PdhAddEnglishCounterW(query, path, 0, ctypes.byref(counter)) or pdh.PdhCollectQueryData(query):
            return {}
        size, count = word(), word()
        args = counter, 0x400, ctypes.byref(size), ctypes.byref(count)  # PDH_FMT_LARGE
        pdh.PdhGetFormattedCounterArrayW(*args, None)
        if not size.value:
            return {}
        buf = ctypes.create_string_buffer(size.value)
        if pdh.PdhGetFormattedCounterArrayW(*args, buf):
            return {}
        items = ctypes.cast(buf, ctypes.POINTER(_GpuItem))
        result = {}
        for index in range(count.value):
            item = items[index]
            parts = (item.name or "").split("_", 2)
            if len(parts) == 3 and parts[0] == "pid" and parts[1].isdecimal() and item.value.status in (0, 1):
                pid = int(parts[1])
                result[pid] = result.get(pid, 0) + max(0, item.value.bytes)
        return result
    finally:
        pdh.PdhCloseQuery(query)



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
