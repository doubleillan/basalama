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
            if head is None or (head.get("schema") == HEADER_SCHEMA and (head.get("arch") != "museglimmer" or "vision_embedded" in head)):
                return head
        if path.suffix.lower() == ".basalt":
            from .deepseek_pack import open_native_pack
            _, head = open_native_pack(path)
            head["schema"] = HEADER_SCHEMA
        else:
            head = read_gguf_header(path)
        self.heads[key] = [stamp, head]
        return head

    def _read_registry(self, root_models_dir: Optional[Path] = None):
        """Resolve local manifests against relocated blobs. A folder ID takes precedence."""
        mdir = root_models_dir or self.models_dir
        moved = {}
        root = mdir.parent
        try:
            records = json.loads((root / "connection-data/model-locations.json").read_text(encoding="utf-8-sig"))
            for row in records.get("locations", []):
                old, new = Path(row["old"]), (root / row["new"]).absolute()
                if old.name.startswith("sha256-") and new.resolve().is_relative_to(mdir.resolve()):
                    moved[old.name] = new
        except (ValueError, KeyError, TypeError, AttributeError, OSError, RuntimeError):
            pass
        by_path = {_canon_key(Path(v["path"])): k for k, v in self.models.items()}
        for name in ("ollama", "ollama-legacy"):
            store = mdir / ".registry" / name
            manifests = store / "manifests"
            if not manifests.is_dir():
                continue
            for manifest in sorted(manifests.glob("*/*/*/*")):
                try:
                    if not manifest.is_file() or manifest.stat().st_size > 4 * 1024 * 1024:
                        continue
                    _, ns, model, tag = manifest.relative_to(manifests).parts
                    mid = ("" if ns == "library" else ns + "/") + model + ":" + tag
                    assets = {}
                    for layer in json.loads(manifest.read_text(encoding="utf-8-sig"))["layers"]:
                        kind = layer.get("mediaType", "").removeprefix("application/vnd.ollama.image.")
                        digest = layer.get("digest", "")
                        if kind not in ("model", "draft", "projector") or not re.fullmatch("sha256:[a-f0-9]{64}", digest):
                            continue
                        blob = digest.replace(":", "-")
                        f = store / "blobs" / blob
                        if not f.is_file():
                            f = moved.get(blob)
                        if f and f.is_file():
                            assets[kind] = f
                    f = assets.get("model")
                    if not f or mid in self.models:
                        continue
                    existing = by_path.get(_canon_key(f))
                    if existing:
                        self._aliases.setdefault(mid.casefold(), existing.casefold())
                        continue
                    head = self.header(f)
                    if not head or head.get("arch") not in ("qwen35", "qwen35moe", "qwen4exp", "gemma4", "museglimmer"):
                        continue
                    row = {k: head.get(k) for k in ("arch", "size_label", "structure", "layers", "expert_count",
                           "embedding_length", "context_length", "ple", "stage")}
                    row.update(id=mid, name=mid, metadata_name=head.get("name"), path=str(f),
                               resolved_path=str(f.resolve()), is_junction=f.is_symlink(), mtp=bool(head.get("mtp")),
                               expert_types=head.get("expert_types", []), engram_embedded=bool(head.get("engram_embedded")),
                               registry_modules={k: str(v) for k, v in assets.items() if k != "model"})
                    self.models[mid] = row
                    by_path[_canon_key(f)] = mid
                except (ValueError, OSError, TypeError, KeyError, AttributeError, RuntimeError, struct.error):
                    self.warnings.append({"folder": name, "reason": "Unreadable local manifest: " + manifest.name})

    def _scan_root(self, root_dir: Path) -> None:
        if not root_dir.is_dir():
            self.warnings.append({"folder": str(root_dir), "reason": "models directory does not exist"})
            return

        try:
            top_entries = sorted(root_dir.iterdir(), key=lambda p: p.name.casefold())
        except OSError as exc:
            self.warnings.append({"folder": str(root_dir), "reason": f"cannot read models dir: {exc}"})
            return

        for folder in top_entries:
            if not folder.is_dir():
                continue
            if folder.name.casefold() in EXCLUDED_TOP_DIRS:
                continue
            if folder.name in self.models:
                self.warnings.append(
                    {
                        "folder": str(folder),
                        "reason": f"duplicate model ID '{folder.name}' skipped (already loaded from {self.models[folder.name].get('source_root', self.models_dir)})",
                    }
                )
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
                        "source_root": str(root_dir),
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
                        **({
                            "format": head["format"],
                            "dspark_embedded": bool(head.get("dspark_embedded")),
                            "dflash_embedded": bool(head.get("dflash_embedded")),
                            "vision_embedded": bool(head.get("vision_embedded")),
                            "dflash_block_size": head.get("dflash_block_size", 0),
                        } if head.get("format") == "basalt-pack" else ({
                            "format": "gguf",
                            "dflash_embedded": bool(head.get("dflash_embedded")),
                            "vision_embedded": bool(head.get("vision_embedded")),
                            "dflash_block_size": head.get("dflash_block_size", 0),
                        } if head.get("arch") == "museglimmer" else {})),
                    }
                )

            if not candidates:
                continue

            if len(candidates) > 1:
                gguf_only = [c for c in candidates if c.get("format") != "basalt-pack"]
                if len(gguf_only) == 1 and all(c["arch"] == gguf_only[0]["arch"] for c in candidates):
                    self.models[folder.name] = gguf_only[0]
                    continue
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

    def refresh(self) -> dict[str, dict[str, Any]]:
        self.models = {}
        self.warnings = []
        before = json.dumps(self.heads, sort_keys=True)

        roots = self.config.all_models_dirs
        for root_dir in roots:
            self._scan_root(root_dir)

        self._aliases = {}
        for root_dir in roots:
            alias_path = root_dir.parent / "connection-data" / "model-aliases.json"
            if alias_path.is_file():
                try:
                    aliases = json.loads(alias_path.read_text(encoding="utf-8-sig"))
                    if isinstance(aliases, dict):
                        for k, v in aliases.items():
                            if isinstance(v, str):
                                self._aliases.setdefault(k.casefold(), v.casefold())
                except (ValueError, OSError) as exc:
                    self.warnings.append({"folder": str(alias_path), "reason": str(exc)})
            if root_dir.is_dir():
                self._read_registry(root_dir)
        if json.dumps(self.heads, sort_keys=True) != before:
            self._save_cache()
        return self.models

    def canonical_id(self, name: str) -> str:
        if name in self.models:
            return name
        keys = {k.casefold(): k for k in self.models}
        key = name.casefold()
        if key in keys:
            return keys[key]
        target = getattr(self, "_aliases", {}).get(key, key)
        return keys.get(target, keys.get(target.removesuffix(":latest"), name))

    def get(self, model_id: str) -> Optional[dict[str, Any]]:
        if not self.models:
            self.refresh()
        return self.models.get(self.canonical_id(model_id))
