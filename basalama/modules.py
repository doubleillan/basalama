"""Module library, compatibility inspection, selection validation, and application.

Ported from illama/dev/tools/illama/cluster/model_modules.py and expert_ranks.py:
- Separates body weights from optional modules (engram, mmproj, mtp/dflash/dspark, rank).
- Never infers compatibility from filename alone.
- Uses header metadata, explicit read-only bindings, and geometry checks; marks
  insufficient evidence as `unchecked` rather than guessing.
- Distinguishes discoverable library entries (`library`/`view`) from explicitly
  selected & applied inference modules (`validate_selection`/`apply`).
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
import struct
import tempfile
import threading
import uuid
import time
from pathlib import Path
from typing import Any, Optional

from .catalog import ModelCatalog
from .gguf_meta import read_gguf_header

MODULE_KINDS = ("engram", "mmproj", "mtp", "rank")
OPTION_KEYS = ("engram-module", "mmproj-module", "mtp-module", "rank-module")
SUPPORTED_PLE_TYPES = {"IQ4_NL", "Q5_0", "Q5_1", "Q8_0", "Q4_0", "BF16", "I8"}
MAX_RANK_BYTES = 32 * 1024 * 1024
_LIBRARY_CACHE: dict[tuple[tuple[str, ...], tuple[str, ...]], tuple[float, dict[str, list[dict[str, Any]]]]] = {}
_LIBRARY_TTL_SECONDS = 15.0


@lru_cache(maxsize=128)
def _cached_header(path: Path, size: int, mtime_ns: int, inode: int) -> Optional[dict[str, Any]]:
    return read_gguf_header(path)


def _module_header(path: Path) -> Optional[dict[str, Any]]:
    st = path.stat()
    return _cached_header(path, st.st_size, st.st_mtime_ns, st.st_ino)


def _path_key(path: str | Path) -> str:
    return os.path.normcase(os.path.realpath(str(path)))


def _asset_id(prefix: str, path: Path) -> str:
    key = _path_key(path)
    return f"{prefix}:{hashlib.sha256(key.encode('utf-8')).hexdigest()[:24]}"


_binding_lock = threading.Lock()


def _bindings(path, *, strict=False):
    if not path or not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = data.get("bindings", [])
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("잘못된 프로젝터 등록 파일입니다.")
        return rows
    except (OSError, ValueError):
        if strict:
            raise
        return []


def register_projector(catalog, model, row):
    path = catalog.projector_registry
    base, module = Path(model["path"]).resolve(), Path(row["path"]).resolve()
    if not base.is_file() or not module.is_file():
        raise ValueError("본체 또는 프로젝터 파일이 없습니다.")
    with _binding_lock:
        rows = _bindings(path, strict=True)
        for record in rows:
            if record.get("base") == str(base) and record.get("file") == str(module):
                return record
        record = dict(base=str(base), file=str(module), model_id=model["id"], module_id=row["id"],
                      source="user_selection", inference_verified=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
        try:
            tmp.write_text(json.dumps({"version": 1, "bindings": rows + [record]}, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        return record


def _rank_bytes(path: Path) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(MAX_RANK_BYTES + 1)
    if not 8 <= len(data) <= MAX_RANK_BYTES:
        raise ValueError("rank file size must be between 8 bytes and 32 MiB")
    return data


def _decode_rank(raw: bytes, basalt_hint: bool = False) -> tuple[str, int, int, int, tuple[tuple[int, int], ...]]:
    strp = raw[:4] == b"STRP"
    head = 4 if strp else 0
    framed = False
    if len(raw) >= head + 20:
        version, nl, ne, slots, n = struct.unpack_from("<5I", raw, head)
        framed = (version == 1 and 1 <= nl <= 4096 and 1 <= ne <= 65535 and nl * ne <= 2_000_000
                  and 0 < n <= nl * ne and n <= slots <= nl * ne and len(raw) == head + 20 + (n + nl * ne) * 4)
    if framed:
        pairs = tuple(struct.iter_unpack("<HH", raw[head + 20 : head + 20 + n * 4]))
        fmt = "strp" if strp else "basalt"
    else:
        if strp or basalt_hint:
            raise ValueError("invalid expert profile header or geometry")
        if len(raw) % 8 != 0:
            raise ValueError("unsupported rank format (expected STRP or int32 pairs)")
        pairs = tuple(struct.iter_unpack("<ii", raw))
        if not pairs or any(l < 0 or e < 0 for l, e in pairs):
            raise ValueError("negative indices in pairs-i32 rank file")
        nl = max(l for l, _ in pairs) + 1
        ne = max(e for _, e in pairs) + 1
        if not (nl <= 4096 and ne <= 65535 and nl * ne <= 2_000_000):
            raise ValueError("invalid rank geometry")
        slots = len(pairs)
        fmt = "pairs-i32"
    if len(set(pairs)) != len(pairs) or any(l >= nl or e >= ne for l, e in pairs):
        raise ValueError("duplicate or out-of-range expert in rank file")
    return fmt, nl, ne, slots, pairs


def inspect_rank_file(path: Path) -> dict[str, Any]:
    """Inspect Basalt, STRP or pairs-i32 ranking without mutating anything."""
    raw = _rank_bytes(path)
    fmt, nl, ne, _, pairs = _decode_rank(raw, path.suffix.lower() == ".prof")
    totals = [0] * nl
    for l, e in pairs:
        totals[l] += 1
    return {
        "id": _asset_id("rank", path),
        "label": path.name,
        "path": str(path),
        "format": fmt,
        "layers": nl,
        "experts": ne,
        "ranked": len(pairs),
        "covered_layers": [l for l, count in enumerate(totals) if count == ne],
        "bytes": len(raw),
    }


def basalt_expert_profile(source: Path, cache: Path, layers: int, experts: int) -> Path:
    """Materialize a tiny rank-only Basalt profile. Model files and source ranks are read-only."""
    raw = _rank_bytes(source)
    fmt, nl, ne, slots, pairs = _decode_rank(raw, source.suffix.lower() == ".prof")
    if not (1 <= layers <= 4096 and 1 <= experts <= 65535 and layers * experts <= 2_000_000):
        raise ValueError("모델의 전문가 레이어 또는 전문가 수를 확인할 수 없습니다.")
    if (fmt == "pairs-i32" and (nl > layers or ne > experts)) or (fmt != "pairs-i32" and (nl, ne) != (layers, experts)):
        raise ValueError("전문가 순위 파일의 레이어/전문가 수가 모델과 일치하지 않습니다.")
    if fmt == "basalt":
        return source.resolve()
    size = layers * experts
    ranks = [-1] * size
    flat = []
    for rank, (l, e) in enumerate(pairs):
        ranks[l * experts + e] = rank
        flat.extend((l, e))
    converted = (struct.pack("<5I", 1, layers, experts, slots, len(pairs)) +
                 struct.pack(f"<{len(flat)}H", *flat) + struct.pack(f"<{size}i", *ranks))
    target = cache / "expert-profiles" / (hashlib.sha256(converted).hexdigest() + ".prof")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file() or target.read_bytes() != converted:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as tmp:
            name = Path(tmp.name)
            tmp.write(converted)
        try:
            name.replace(target)
        finally:
            name.unlink(missing_ok=True)
    return target.resolve()


def _walk_attachments(folder: Path, extensions: tuple[str, ...], *, max_depth: int = 6, skip_dir: Optional[Path] = None) -> list[Path]:
    """Walk attachment folder safely, following junctions without duplicates or cycles."""
    if not folder.is_dir():
        return []
    found: list[Path] = []
    visited_dirs: set[str] = set()
    visited_files: set[str] = set()
    skip_key = _path_key(skip_dir) if skip_dir is not None else None

    def _visit(cur: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            ckey = _path_key(cur)
        except OSError:
            return
        if ckey in visited_dirs or (skip_key is not None and ckey == skip_key):
            return
        visited_dirs.add(ckey)
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name.casefold())
        except OSError:
            return
        for entry in entries:
            if entry.is_dir():
                if depth < max_depth:
                    _visit(entry, depth + 1)
            elif entry.is_file() and entry.suffix.lower() in extensions:
                try:
                    fkey = _path_key(entry)
                except OSError:
                    continue
                if fkey not in visited_files:
                    visited_files.add(fkey)
                    found.append(entry)

    _visit(folder, 0)
    return found


def deepseek_attachments(source: Path, kind: str, modules_dir: Path | None = None):
    """Yield each physical asset once, including legacy stage-local files."""
    extensions = {"engram": (".gguf",), "rank": (".bin", ".prof")}[kind]
    key = source.resolve()
    roots = ([Path(modules_dir)] if modules_dir is not None else
             [key.parent / "attachments", key.parent.parent / "attachments"])
    seen = set()
    for folder in [*(p / kind for p in roots), key.parent]:
        local = folder == key.parent
        for entry in _walk_attachments(folder, extensions, max_depth=0 if local else 6):
            try:
                path = entry.resolve(strict=True)
                if path == key or (local and path.parent != key.parent):
                    continue
                stat = path.stat()
                identity = (stat.st_dev, stat.st_ino) if stat.st_ino else path
            except OSError:
                continue
            if identity not in seen:
                seen.add(identity)
                yield path


def library(catalog: ModelCatalog, *, refresh: bool = False) -> dict[str, list[dict[str, Any]]]:
    """Return the shared attachment library across configured `modules_dir` and extra model roots."""
    module_roots = getattr(catalog.config, "all_modules_dirs", (catalog.config.modules_dir,))
    model_roots = getattr(catalog.config, "all_models_dirs", (catalog.config.models_dir,))
    cache_key = (tuple(str(p) for p in module_roots), tuple(str(p) for p in model_roots))
    now = time.monotonic()
    if not refresh:
        cached = _LIBRARY_CACHE.get(cache_key)
        if cached is not None and now - cached[0] < _LIBRARY_TTL_SECONDS:
            return {k: list(v) for k, v in cached[1].items()}
    groups: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in MODULE_KINDS}

    def add(kind: str, path: Path, method: str, root: Path, extra: Optional[dict[str, Any]] = None) -> None:
        key = _path_key(path)
        if key in groups[kind]:
            return
        row: dict[str, Any] = {
            "id": _asset_id("asset" if kind != "rank" else "rank", path),
            "label": path.name,
            "path": str(path),
            "relpath": _safe_rel(path, root),
            "method": method,
        }
        if extra:
            row.update(extra)
        groups[kind][key] = row

    for attachments in module_roots:
        if not attachments.is_dir():
            continue
        # Engram (GGUF PLE tables or directory stores)
        engram_root = attachments / "engram"
        if engram_root.is_dir():
            for p in _walk_attachments(engram_root, (".gguf",)):
                add("engram", p, "ple-gguf", attachments)
            # Also list immediate subdirectories that look like directory-based engram stores (e.g. DeepSeek)
            for child in sorted(engram_root.iterdir(), key=lambda x: x.name.casefold()):
                if child.is_dir() and not any(child.glob("*.gguf")):
                    if any(child.iterdir()):
                        add("engram", child, "engram-dir", attachments)

        # Vision projectors (mmproj)
        for p in _walk_attachments(attachments / "mmproj", (".gguf",)):
            add("mmproj", p, "mmproj", attachments)

        # Speculative / draft modules (mtp, dflash, dspark)
        for sub, method in (("mtp", "mtp"), ("dflash", "dflash"), ("dspark", "dspark")):
            for p in _walk_attachments(attachments / sub, (".gguf",)):
                extra: dict[str, Any] = {}
                try:
                    head = _module_header(p) or {}
                    if head.get("arch"):
                        extra["arch"] = head["arch"]
                    if head.get("mtp_expert_format"):
                        extra["mtp_expert_format"] = head["mtp_expert_format"]
                    if head.get("mtp"):
                        extra["mtp"] = int(head["mtp"])
                except (OSError, ValueError, struct.error):
                    pass
                add("mtp", p, method, attachments, extra=extra or None)

        # Expert placement ranks under attachments/rank
        rank_root = attachments / "rank"
        if rank_root.is_dir():
            for p in _walk_attachments(rank_root, (".bin", ".prof")):
                try:
                    info = inspect_rank_file(p)
                    add("rank", p, info["format"], attachments, extra=info)
                except (OSError, ValueError, struct.error):
                    add("rank", p, "profile" if p.suffix.lower() == ".prof" else "unknown", attachments)

    # Shallow model folders (e.g. DeepSeek-1214/*.prof) and shipped data/profiles.
    from .config import REPO_ROOT
    primary_attachments = catalog.config.modules_dir
    extra_rank_roots: list[tuple[Path, int, Optional[Path]]] = [
        (mroot, 1, mroot / "attachments") for mroot in model_roots
    ]
    extra_rank_roots.append((REPO_ROOT / "data" / "profiles", 1, None))
    for extra_root, depth, skip_dir in extra_rank_roots:
        if not extra_root or not extra_root.is_dir():
            continue
        for p in _walk_attachments(extra_root, (".prof",), max_depth=depth, skip_dir=skip_dir):
            try:
                info = inspect_rank_file(p)
                add("rank", p, info["format"], primary_attachments, extra=info)
            except (OSError, ValueError, struct.error):
                pass

    result = {k: list(v.values()) for k, v in groups.items()}
    _LIBRARY_CACHE[cache_key] = (now, result)
    return {k: list(v) for k, v in result.items()}


def _safe_rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def check_engram_compatibility(model: dict[str, Any], module_row: dict[str, Any]) -> tuple[str, str]:
    """Check PLE/Engram compatibility using GGUF header metadata (never filename)."""
    p = Path(module_row["path"])
    if not p.exists():
        return "missing", f"파일이 존재하지 않습니다: {p}"
    if p.is_dir():
        return "unchecked", "디렉터리형 engram 저장소는 아키텍처별 전용 검증이 필요합니다."

    ple_meta = model.get("ple")
    if not ple_meta or not ple_meta.get("layers"):
        return "incompatible", "본체 GGUF가 PLE(Engram) 구조를 선언하지 않았습니다."

    try:
        head = _module_header(p)
    except (OSError, struct.error) as exc:
        return "incompatible", f"Engram GGUF 헤더를 읽지 못했습니다: {exc}"

    if not head or not head.get("ple_tensor"):
        return "incompatible", "Engram 파일에 per_layer_token_embd.weight 텐서가 없습니다."

    tensor = head["ple_tensor"]
    shape = tensor.get("shape", [])
    tname = tensor.get("type_name", "")
    if len(shape) != 2:
        return "incompatible", f"PLE 텐서 차원이 2D가 아닙니다: {shape}"

    body_width = ple_meta.get("width")
    if body_width and shape[0] != body_width:
        return "incompatible", f"PLE 폭 불일치 (본체={body_width}, 모듈={shape[0]})"

    sizes = ple_meta.get("head_vocab_sizes") or []
    offsets = ple_meta.get("head_offsets") or []
    if sizes and len(sizes) == len(offsets):
        required = max((o + s for o, s in zip(offsets, sizes)), default=0)
        # Shipped PLE GGUF tables pad the final head up to 256- or 512-row alignment.
        max_padded = ((required + 511) // 512) * 512
        if not (required <= shape[1] <= max_padded):
            return "incompatible", f"PLE 테이블 행 수 불일치 (요구={required}..{max_padded}, 모듈={shape[1]})"

    if tname not in SUPPORTED_PLE_TYPES:
        return "incompatible", f"지원하지 않는 PLE 양자화 형식입니다: {tname}"

    return "compatible", f"PLE 헤더 일치 (width={shape[0]}, rows={shape[1]}, type={tname})"


def check_mmproj_compatibility(
    catalog: ModelCatalog, model: dict[str, Any], module_row: dict[str, Any]
) -> tuple[str, str]:
    p = Path(module_row["path"])
    if not p.is_file():
        return "missing", f"파일이 존재하지 않습니다: {p}"

    if model.get("arch") == "museglimmer":
        try:
            head = _module_header(p) or {}
        except (OSError, ValueError, struct.error):
            return "unchecked", "mmproj GGUF 헤더를 읽지 못했습니다."
        if head.get("arch") == "museglimmer-vision":
            return "compatible", "Muse Glimmer 외부 비전 타워 GGUF 일치"
        return "incompatible", "Muse Glimmer 전용 비전 모듈(museglimmer-vision)이 필요합니다."

    from .chat_vision import PROJECTORS
    expected = PROJECTORS.get(model.get("arch"))
    if not expected:
        return "incompatible", "단독 이미지 입력을 지원하지 않는 모델입니다."
    try:
        clip = (_module_header(p) or {}).get("clip") or {}
    except (OSError, ValueError, struct.error):
        return "unchecked", "mmproj GGUF 헤더를 읽지 못했습니다."
    if any(clip.get(key, value) != value for key, value in
           (("embedding_length", 1152), ("heads", 16), ("ffn", 4304), ("patch", 16))):
        return "incompatible", "현재 이미지 인코더에서 지원하지 않는 비전 모델 크기입니다."
    if clip.get("projector_type") != expected:
        return "incompatible", f"{expected} 프로젝터가 필요합니다."
    if (clip.get("projection_dim") and model.get("embedding_length")
            and clip["projection_dim"] != model["embedding_length"]):
        return "incompatible", "프로젝터 출력과 모델 임베딩 차원이 다릅니다."

    # Local and imported bindings use exact paths.
    base_key = _path_key(model["path"])
    mod_key = _path_key(p)
    for row in _bindings(getattr(catalog, "projector_registry", None)) + _bindings(catalog.config.readonly_mmproj_bindings):
        try:
            if _path_key(row["base"]) == base_key and _path_key(row["file"]) == mod_key:
                return "compatible", f"명시적 바인딩 일치 ({row.get('source', 'binding')})"
        except (KeyError, OSError):
            continue

    # 2. Header-only metadata check (never auto-bind by filename)
    proj_dim = clip.get("projection_dim")
    body_embd = model.get("embedding_length")
    if proj_dim and body_embd:
        return "compatible", f"mmproj projection_dim({proj_dim}) == 본체 embedding_length({body_embd})"
    return "unchecked", "명시적 바인딩이 없고 헤더만으로 호환을 확정할 수 없습니다."


@lru_cache(maxsize=128)
def _cached_mtp_check(
    model_path: str, model_mtime: int, model_arch: str, model_embd: int,
    mod_path: str, mod_mtime: int,
) -> tuple[str, str]:
    p = Path(mod_path)
    try:
        head = _module_header(p)
    except (OSError, struct.error):
        return "unchecked", "드래프트/MTP GGUF 헤더를 읽지 못했습니다."
    if not head:
        return "unchecked", "GGUF 헤더 정보 부족"
    if head.get("arch") == "museglimmer-dflash":
        if model_arch != "museglimmer":
            return "incompatible", "Muse Glimmer DFlash2 모듈에는 Muse Glimmer 본체가 필요합니다."
        return "compatible", "Muse Glimmer DFlash2 외부 드래프터 GGUF 일치"
    if head.get("arch") == "qwen4exp-mtp" or (head.get("arch") == "qwen4exp" and int(head.get("mtp") or 0) >= 1):
        if model_arch != "qwen4exp":
            return "incompatible", "Qwen4Exp MTP에는 Qwen4Exp 본체가 필요합니다."
        from .draft_reference import check_qfn_mtp

        try:
            check_qfn_mtp(p, Path(model_path))
        except (OSError, KeyError, ValueError, struct.error, SystemExit) as exc:
            return "incompatible", f"Qwen4Exp MTP 파일 확인 실패: {exc}"
        return "compatible", "Qwen4Exp MTP 호환: 레이어·토크나이저·텐서 형식 일치"
    dflash = head.get("dflash") or {}
    d_embd = dflash.get("embedding_length")
    if d_embd and model_embd:
        if d_embd != model_embd:
            return "incompatible", f"DFlash embedding_length({d_embd}) != 본체({model_embd})"
        if model_arch == "qwen4exp":
            from .draft_reference import check_qwen4_dflash2

            try:
                check_qwen4_dflash2(p, Path(model_path))
            except (OSError, KeyError, ValueError, struct.error, SystemExit) as exc:
                return "incompatible", f"Qwen4Exp DFlash2 파일 확인 실패: {exc}"
            return "compatible", "Qwen4Exp DFlash2 단독 실행용: 토크나이저 및 텐서 형식 일치"
        return "unchecked", "임베딩 크기는 일치하지만 본체 아키텍처의 DFlash 실행 호환성을 확인할 수 없습니다."
    return "unchecked", "명시적 바인딩 또는 호환 메타데이터가 부족합니다."


def check_mtp_compatibility(model: dict[str, Any], module_row: dict[str, Any]) -> tuple[str, str]:
    p = Path(module_row["path"])
    if not p.is_file():
        return "missing", f"파일이 존재하지 않습니다: {p}"
    try:
        mod_mtime = p.stat().st_mtime_ns
        mpath = Path(model["path"])
        model_mtime = mpath.stat().st_mtime_ns if mpath.exists() else 0
    except OSError:
        return "missing", f"파일이 존재하지 않습니다: {p}"
    return _cached_mtp_check(
        str(model["path"]), model_mtime, str(model.get("arch") or ""),
        int(model.get("embedding_length") or 0), str(p), mod_mtime,
    )


def check_rank_compatibility(model: dict[str, Any], module_row: dict[str, Any]) -> tuple[str, str]:
    p = Path(module_row["path"])
    if not p.is_file():
        return "missing", f"파일이 존재하지 않습니다: {p}"
    if "layers" not in module_row or "experts" not in module_row:
        return "unchecked", "랭크 파일 형식이 Basalt, STRP 또는 int32 쌍 형식이 아닙니다."
    nl = model.get("layers")
    ne = model.get("expert_count")
    if not nl or not ne:
        return "incompatible", "본체가 MoE(레이어/전문가 수) 정보를 가지지 않습니다."
    if module_row["experts"] != ne:
        return "incompatible", f"전문가 수 불일치 (본체={ne}, 랭크={module_row['experts']})"
    covered = set(module_row.get("covered_layers", []))
    if any(l not in covered for l in range(nl)):
        return "incompatible", f"랭크가 본체의 전체 레이어(0..{nl-1})를 덮지 않습니다."
    return "compatible", f"MoE 랭크 지오메트리 일치 ({nl}x{ne}, {module_row['format']})"


def view(catalog: ModelCatalog, model: dict[str, Any]) -> dict[str, Any]:
    """Return model-specific module view showing all discovered assets with compatibility & reason."""
    lib = library(catalog)
    result: dict[str, Any] = {
        "model_id": model["id"],
        "arch": model["arch"],
        "path": model["path"],
        "applied_defaults": {"engram": None, "mmproj": None, "mtp": None, "rank": None},
    }
    for kind, rows in lib.items():
        annotated = []
        if kind == "engram" and model.get("engram_embedded"):
            annotated.append({
                "id": "embedded",
                "label": "내장 Engram (본체 포함)",
                "path": model["path"],
                "relpath": "embedded",
                "method": "embedded",
                "compatibility": "compatible",
                "reason": "본체 모델 파일에 Engram(PLE) 테이블이 내장되어 있습니다.",
            })
        for row in rows:
            if kind == "engram":
                state, reason = check_engram_compatibility(model, row)
            elif kind == "mmproj":
                state, reason = check_mmproj_compatibility(catalog, model, row)
            elif kind == "mtp":
                state, reason = check_mtp_compatibility(model, row)
            else:
                state, reason = check_rank_compatibility(model, row)
            annotated.append({**row, "compatibility": state, "reason": reason})
        result[kind] = annotated
    return result


def _find_module_row(rows: list[dict[str, Any]], selector: str) -> Optional[dict[str, Any]]:
    """Resolve a module by ID, exact path, relative path, or filename (only when explicitly named by user)."""
    sel_cf = selector.casefold()
    sel_norm = None
    try:
        if Path(selector).exists():
            sel_norm = _path_key(selector)
    except OSError:
        sel_norm = None

    for row in rows:
        if row["id"] == selector or row["id"].casefold() == sel_cf:
            return row
        if sel_norm and _path_key(row["path"]) == sel_norm:
            return row
        if row.get("relpath", "").casefold() == sel_cf or row["label"].casefold() == sel_cf:
            return row
    return None


def validate_selection(
    catalog: ModelCatalog,
    model: dict[str, Any],
    options: dict[str, Optional[str]],
    allow_unchecked: bool = False,
) -> dict[str, dict[str, Any]]:
    """Validate explicit module choices before execution. Raises ValueError with clear reason on failure."""
    if not any(options.get(key) not in (None, "", "none") for key in OPTION_KEYS):
        return {}
    mv = view(catalog, model)
    resolved: dict[str, dict[str, Any]] = {}

    for key in OPTION_KEYS:
        val = options.get(key)
        if not val or val == "none":
            continue
        kind = key.removesuffix("-module")
        row = _find_module_row(mv[kind], val)
        if row is None:
            # Allow explicit file path outside attachments if user passed an existing path
            p = Path(val)
            if p.exists():
                temp_row = {"id": _asset_id("explicit", p), "label": p.name, "path": str(p.resolve()), "method": kind}
                if kind == "engram":
                    state, reason = check_engram_compatibility(model, temp_row)
                elif kind == "mmproj":
                    state, reason = check_mmproj_compatibility(catalog, model, temp_row)
                elif kind == "mtp":
                    state, reason = check_mtp_compatibility(model, temp_row)
                else:
                    try:
                        temp_row.update(inspect_rank_file(p))
                    except (OSError, ValueError, struct.error):
                        pass
                    state, reason = check_rank_compatibility(model, temp_row)
                row = {**temp_row, "compatibility": state, "reason": reason}
            else:
                raise ValueError(f"선택한 {kind} 모듈을 찾을 수 없습니다: {val}")

        state = row["compatibility"]
        if state == "missing":
            raise ValueError(f"선택한 {kind} 모듈 파일이 없습니다: {row['reason']}")
        if state == "incompatible":
            raise ValueError(f"선택한 {kind} 모듈({row['label']})이 본체({model['id']})와 비호환입니다: {row['reason']}")
        if state == "unchecked" and not allow_unchecked:
            raise ValueError(
                f"선택한 {kind} 모듈({row['label']})의 호환성이 미확인 상태입니다: {row['reason']}"
            )
        resolved[kind] = row

    return resolved


def apply(
    catalog: ModelCatalog,
    model: dict[str, Any],
    options: dict[str, Optional[str]],
    allow_unchecked: bool = False,
) -> dict[str, Any]:
    """Return an execution descriptor combining the body model and explicitly validated modules."""
    selected = validate_selection(catalog, model, options, allow_unchecked=allow_unchecked)
    result = dict(model)
    result["applied_modules"] = {
        kind: {"id": row["id"], "label": row["label"], "path": row["path"], "reason": row["reason"]}
        for kind, row in selected.items()
    }
    result["engram_path"] = (
        selected["engram"]["path"]
        if "engram" in selected and selected["engram"].get("method") != "embedded"
        else None
    )
    result["mmproj_path"] = selected["mmproj"]["path"] if "mmproj" in selected else None
    result["mtp_path"] = selected["mtp"]["path"] if "mtp" in selected else None
    result["rank_path"] = selected["rank"]["path"] if "rank" in selected else None
    return result
