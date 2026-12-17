"""Model catalog preserving illama's models/ folder structure and NTFS junction handling.

Rules ported from illama/dev/tools/illama/cluster/engines.py:
- One visible immediate child folder under models/ = one model ID (even when folder name != gguf filename).
- Excludes `.registry`, `attachments`, `archive`, `source`, `original`, and intermediate conversion directories.
- Follows NTFS junctions while preventing duplicate visits and directory cycles via canonical path tracking.
- Never mutates, copies, renames, or patches files in the models directory.
"""

from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path
from typing import Any, Optional

from .config import BasalamaConfig
from .gguf_meta import HEADER_SCHEMA, read_gguf_header

NOT_CHAT_ARCHS = {
    "clip",
    "dflash",
    "mtp",
    "qwen4exp-mtp",
    "deepseek41-dflash-draft",
    "gemma4-assistant",
}

EXCLUDED_TOP_DIRS = {".registry", "attachments"}
EXCLUDED_SUB_DIRS = {".registry", "attachments", "archive", "source", "original", "tmp", "temp", "staging"}
INTERMEDIATE_SUFFIXES = (".tmp", ".part", ".partial", ".bak", ".staging")
SPLIT_RE = re.compile(r"-(\d{5})-of-\d{5}$")


def _canon_key(path: Path) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _walk_gguf_safe(folder: Path) -> list[Path]:
    """Find GGUF and native packs, following junctions without cycles or duplicates."""
    found: list[Path] = []
    visited_dirs: set[str] = set()
    visited_files: set[str] = set()

    def _visit(current: Path, depth: int) -> None:
        if depth > 8:
            return
        try:
            canon = _canon_key(current)
        except OSError:
            return
        if canon in visited_dirs:
            return
        visited_dirs.add(canon)
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name.casefold())
        except OSError:
            return
        for entry in entries:
            name_cf = entry.name.casefold()
            if entry.is_dir():
                if name_cf in EXCLUDED_SUB_DIRS:
                    continue
                _visit(entry, depth + 1)
            elif entry.is_file():
                if name_cf.endswith(INTERMEDIATE_SUFFIXES):
                    continue
                if entry.suffix.lower() not in (".gguf", ".basalt"):
                    continue
                try:
                    fcanon = _canon_key(entry)
                except OSError:
                    continue
                if fcanon in visited_files:
                    continue
                visited_files.add(fcanon)
                found.append(entry)

    _visit(folder, 0)
    return found


class ModelCatalog:
    """Read-only catalog over `models_dir`, with optional header cache in basalama's local cache dir."""

    def __init__(self, config: BasalamaConfig):
        self.config = config
        self.models_dir = config.models_dir
        self.cache_file = config.cache_dir / "gguf-headers.json"
        self.heads: dict[str, Any] = self._load_cache()
        self.models: dict[str, dict[str, Any]] = {}
        self.warnings: list[dict[str, Any]] = []

    def _load_cache(self) -> dict[str, Any]:
        if not self.cache_file.is_file():
            return {}
        try:
            data = json.loads(self.cache_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_cache(self) -> None:
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.heads, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.cache_file)
        except OSError:
            pass

    def header(self, path: Path) -> Optional[dict[str, Any]]:
        st = path.stat()
        stamp = [st.st_size, st.st_mtime_ns]
        key = str(path)
        cached = self.heads.get(key)
        if cached and cached[0] == stamp:
            head = cached[1]
            if head is None or head.get("schema") == HEADER_SCHEMA:
                return head
        if path.suffix.lower() == ".basalt":
            from .deepseek_pack import open_deepseek_pack
            _, head = open_deepseek_pack(path)
            head["schema"] = HEADER_SCHEMA
        else:
            head = read_gguf_header(path)
        self.heads[key] = [stamp, head]
        return head

    def refresh(self) -> dict[str, dict[str, Any]]:
        self.models = {}
        self.warnings = []
        if not self.models_dir.is_dir():
            self.warnings.append({"folder": str(self.models_dir), "reason": "models directory does not exist"})
            return self.models

        before = json.dumps(self.heads, sort_keys=True)
        try:
            top_entries = sorted(self.models_dir.iterdir(), key=lambda p: p.name.casefold())
        except OSError as exc:
            self.warnings.append({"folder": str(self.models_dir), "reason": f"cannot read models dir: {exc}"})
            return self.models

        for folder in top_entries:
            if not folder.is_dir():
                continue
            if folder.name.casefold() in EXCLUDED_TOP_DIRS:
                continue
            is_junction = folder.is_symlink() or (os.path.realpath(str(folder)) != os.path.abspath(str(folder)))
            ggufs = _walk_gguf_safe(folder)
            candidates: list[dict[str, Any]] = []
            for f in ggufs:
                split = SPLIT_RE.search(f.stem)
                if split and split.group(1) != "00001":
                    continue
                try:
                    head = self.header(f)
                except (OSError, ValueError, struct.error) as exc:
                    self.warnings.append({"folder": folder.name, "file": str(f), "reason": f"unreadable model header: {exc}"})
                    continue
                if not head or not head.get("arch") or head["arch"] in NOT_CHAT_ARCHS:
                    continue
                candidates.append(
                    {
                        "id": folder.name,
                        "name": folder.name,
                        "metadata_name": head.get("name"),
                        "path": str(f),
                        "resolved_path": os.path.realpath(str(f)),
                        "is_junction": is_junction,
                        "arch": head["arch"],
                        "size_label": head.get("size_label"),
                        "structure": head.get("structure"),
                        "layers": head.get("layers"),
                        "expert_count": head.get("expert_count"),
                        "expert_types": head.get("expert_types", []),
                        "embedding_length": head.get("embedding_length"),
                        "context_length": head.get("context_length"),
                        "mtp": bool(head.get("mtp")),
                        "engram_embedded": bool(head.get("engram_embedded")),
                        "ple": head.get("ple"),
                        "stage": head.get("stage"),
                        **({"format": head["format"], "dspark_embedded": head["dspark_embedded"]}
                           if head.get("format") == "basalt-pack" else {}),
                    }
                )

            if not candidates:
                continue

            if len(candidates) > 1:
                # Physical DeepSeek shards may overlap while the execution cut
                # stays disjoint. Keep candidates, not a guessed partition.
                if all(c["arch"] == "deepseek41" for c in candidates):
                    family_fields = ("metadata_name", "layers", "embedding_length", "expert_count", "context_length")
                    family = {tuple(c[key] for key in family_fields) for c in candidates}
                    if len(family) == 1 and all(c.get("stage") for c in candidates):
                        stages = sorted(candidates, key=lambda c: c["stage"])
                        chosen = dict(stages[0])
                        chosen["stage_members"] = [{"path": c["path"], "stage": c["stage"]} for c in stages]
                        self.models[folder.name] = chosen
                        continue
                # Preserve the prior grouping behavior for other segmented models.
                stages = sorted(candidates, key=lambda c: (c["stage"][0] if c.get("stage") else 999999))
                segmented = (
                    all(c["arch"] != "deepseek41" and c.get("stage") for c in stages)
                    and stages[0]["stage"][0] == 0
                    and all(a["stage"][1] == b["stage"][0] for a, b in zip(stages, stages[1:]))
                )
                if segmented:
                    chosen = dict(stages[0])
                    chosen["stage_members"] = [{"path": c["path"], "stage": c["stage"]} for c in stages]
                    self.models[folder.name] = chosen
                else:
                    self.warnings.append(
                        {
                            "folder": folder.name,
                            "reason": "multiple independent model bodies in one folder; explicit registration required",
                            "files": [c["path"] for c in candidates],
                        }
                    )
                continue

            self.models[folder.name] = candidates[0]

        if json.dumps(self.heads, sort_keys=True) != before:
            self._save_cache()
        return self.models

    def get(self, model_id: str) -> Optional[dict[str, Any]]:
        if not self.models:
            self.refresh()
        if model_id in self.models:
            return self.models[model_id]
        # Case-insensitive fallback on folder id
        target = model_id.casefold()
        for k, v in self.models.items():
            if k.casefold() == target:
                return v
        return None
