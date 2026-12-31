"""Direct Hugging Face model & module downloader and standalone directory layout helper.

Uses Python standard library only (`urllib.request`) so fresh clones of `basalama`
can initialize `models/` + `models/attachments/` and download `.gguf` models,
supported `.basalt` packs (Muse Glimmer 1.5 / DeepSeek V4.1 solo), and module
files (`engram`, `mmproj`, `mtp`, `dflash`, `dspark`, `rank`) directly without
extra pip packages.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .config import MODULE_SUBDIRS, REPO_ROOT, ensure_model_layout

VALID_KINDS = ("model", *MODULE_SUBDIRS)
ALLOWED_DOWNLOAD_EXTS = frozenset({".gguf", ".basalt", ".prof", ".bin"})
HF_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co"})
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REV_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$", re.IGNORECASE)
_EXCLUDED_MODEL_IDS = frozenset({".registry", "attachments"})
_CHUNK_BYTES = 4 * 1024 * 1024


class DownloadError(ValueError):
    """Raised when download parameters are invalid or transfer fails."""


class DownloadCancelled(RuntimeError):
    """Raised when an active download is cancelled by the user."""


def validate_repo_id(raw: str) -> str:
    """Accept `org/repo` or a `https://huggingface.co/org/repo` URL."""
    text = str(raw or "").strip()
    if text.startswith(("https://", "http://")):
        parsed = urllib.parse.urlsplit(text)
        if parsed.scheme != "https" or (parsed.hostname or "").lower() not in HF_HOSTS:
            raise DownloadError("Hugging Face(https://huggingface.co/org/repo) 저장소만 지원합니다.")
        parts = [seg for seg in parsed.path.split("/") if seg]
        if len(parts) < 2:
            raise DownloadError("올바른 Hugging Face 저장소 주소가 아닙니다. (예: org/model-repo)")
        text = f"{parts[0]}/{parts[1]}"
    text = text.strip("/")
    if ".." in text or not _REPO_RE.fullmatch(text):
        raise DownloadError("저장소 ID 형식이 올바르지 않습니다. (예: jesdga/Qwen4-35B-A3B-Basalt)")
    return text


def validate_revision(raw: Optional[str]) -> str:
    rev = (raw or "main").strip()
    if not rev:
        return "main"
    if rev.startswith("/") or rev.endswith("/") or ".." in rev or "//" in rev or not _REV_RE.fullmatch(rev):
        raise DownloadError("올바른 브랜치/리비전 이름이 아닙니다.")
    return rev


def validate_repo_file(raw: str) -> str:
    rel = str(raw or "").strip().replace("\\", "/").lstrip("/")
    if not rel or "\x00" in rel:
        raise DownloadError("다운로드할 파일 경로를 지정해 주세요.")
    parts = rel.split("/")
    if any(not p or p in (".", "..") for p in parts):
        raise DownloadError("잘못된 저장소 파일 경로입니다.")
    suffix = Path(parts[-1]).suffix.lower()
    if suffix not in ALLOWED_DOWNLOAD_EXTS:
        allowed = ", ".join(sorted(ALLOWED_DOWNLOAD_EXTS))
        raise DownloadError(f"지원하지 않는 파일 확장자입니다 ({suffix or '없음'}). 허용: {allowed}")
    return "/".join(parts)


def validate_kind(raw: Optional[str]) -> str:
    kind = (raw or "model").strip().lower()
    if kind not in VALID_KINDS:
        raise DownloadError(f"올바른 대상 분류가 아닙니다: {kind} (허용: {', '.join(VALID_KINDS)})")
    return kind


def validate_model_id(raw: str) -> str:
    mid = str(raw or "").strip()
    if not mid or mid.lower() in _EXCLUDED_MODEL_IDS or ".." in mid or not _MODEL_ID_RE.fullmatch(mid):
        raise DownloadError("모델 폴더 ID는 영문·숫자·._- 조합(1~128자)이어야 하며 attachments/.registry는 사용할 수 없습니다.")
    return mid


def suggest_kind(repo_file: str) -> str:
    low = repo_file.lower()
    name = Path(low).name
    suffix = Path(name).suffix
    if suffix == ".prof" or (suffix == ".bin" and any(k in low for k in ("rank", "profile", "qfn"))):
        return "rank"
    if any(k in low for k in ("mmproj", "projector", "vision")):
        if suffix == ".gguf":
            return "mmproj"
    if any(k in low for k in ("engram", "ple-", "_ple", "/ple/", "per_layer")):
        if suffix == ".gguf":
            return "engram"
    if "dflash" in low and suffix == ".gguf":
        return "dflash"
    if "dspark" in low and suffix == ".gguf":
        return "dspark"
    if "mtp" in low and suffix == ".gguf":
        return "mtp"
    return "model"


def suggest_model_id(repo_id: str, repo_file: str) -> str:
    stem = Path(repo_file).stem
    m = _SHARD_RE.match(Path(repo_file).name)
    if m:
        stem = m.group(1)
    repo_name = repo_id.split("/", 1)[-1]
    base = stem if Path(repo_file).suffix.lower() == ".basalt" else repo_name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip(".-_")
    if not cleaned or cleaned.lower() in _EXCLUDED_MODEL_IDS or not _MODEL_ID_RE.fullmatch(cleaned):
        cleaned = "downloaded-model"
    return cleaned[:128]


def expand_shards(all_repo_files: list[str], selected_file: str) -> list[str]:
    """If `selected_file` is one shard of a split GGUF, return all matching shards in order."""
    norm = validate_repo_file(selected_file)
    parent = str(Path(norm).parent).replace("\\", "/")
    name = Path(norm).name
    m = _SHARD_RE.match(name)
    if not m:
        return [norm]
    prefix, _, total, ext = m.groups()
    matches: list[tuple[int, str]] = []
    for candidate in all_repo_files:
        c_norm = candidate.replace("\\", "/").lstrip("/")
        c_parent = str(Path(c_norm).parent).replace("\\", "/")
        if c_parent != parent:
            continue
        cm = _SHARD_RE.match(Path(c_norm).name)
        if cm and cm.group(1) == prefix and cm.group(3) == total and cm.group(4).lower() == ext.lower():
            matches.append((int(cm.group(2)), c_norm))
    if not matches:
        return [norm]
    matches.sort(key=lambda pair: pair[0])
    return [c for _, c in matches]


def resolve_target_path(
    models_dir: Path,
    modules_dir: Path,
    *,
    kind: str,
    repo_file: str,
    model_id: Optional[str] = None,
    repo_id: Optional[str] = None,
) -> Path:
    """Compute and validate destination path strictly inside `models_dir` or `modules_dir`."""
    kind = validate_kind(kind)
    rel = validate_repo_file(repo_file)
    fname = Path(rel).name
    if kind == "model":
        mid = validate_model_id(model_id or suggest_model_id(repo_id or "model/model", rel))
        base_root = models_dir.resolve()
        dest = (base_root / mid / fname).resolve()
    else:
        base_root = modules_dir.resolve()
        dest = (base_root / kind / fname).resolve()
    if not dest.is_relative_to(base_root):
        raise DownloadError("대상 경로가 허용된 폴더 범위를 벗어났습니다.")
    return dest


def curated_sources(repo_root: Path = REPO_ROOT) -> list[dict[str, Any]]:
    """Return repositories whose `.basalt` v2 packs basalama loads directly.

    Note: `qwen4exp`, `gemma4`, and `qwen35` load `.gguf` files directly via the
    read-only reference loader (not `.basalt` packs). Only `museglimmer` and
    solo `deepseek41` accept native `.basalt` packs in `ModelCatalog`.
    """
    _ = repo_root
    return [
        {
            "repo": "jesdga/Muse-Glimmer-1.5-Basalt",
            "name": "Muse Glimmer 1.5 30B (.basalt)",
            "type": "dense",
            "format": "basalt-pack",
            "url": "https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt",
            "note": "Muse Glimmer 1.5 전용 공식 NVFP4 .basalt 팩 (GGUF도 별도 지원)",
        },
        {
            "repo": "jesdga/DeepSeek-V4.1-Flash-1017-Basalt",
            "name": "DeepSeek V4.1 Flash (.basalt, 단독 실행)",
            "type": "moe",
            "format": "basalt-pack",
            "url": "https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt",
            "note": "DeepSeek V4.1 단독 실행용 .basalt 팩 (2-PC 분산은 분할 IQ1_M GGUF 사용)",
        },
    ]


class _SafeHttpsRedirect(urllib.request.HTTPRedirectHandler):
    """Allow HTTPS redirects only, stripping Authorization when leaving huggingface.co."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlsplit(newurl)
        if parsed.scheme != "https" or not parsed.hostname:
            raise DownloadError("보안상 HTTPS가 아닌 리다이렉트는 허용하지 않습니다.")
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and parsed.hostname.lower() not in HF_HOSTS:
            new_req.remove_header("Authorization")
        return new_req


def _hf_headers(token: Optional[str] = None, extra: Optional[dict[str, str]] = None) -> dict[str, str]:
    headers = {"User-Agent": "basalama-downloader/1.0"}
    tok = (token if token is not None else os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    if extra:
        headers.update(extra)
    return headers


def _build_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_SafeHttpsRedirect())


def _parse_next_link(link_header: Optional[str]) -> Optional[str]:
    if not link_header:
        return None
    for part in link_header.split(","):
        m = re.match(r'\s*<([^>]+)>\s*;\s*rel="next"', part.strip())
        if m:
            url = m.group(1)
            parsed = urllib.parse.urlsplit(url)
            if parsed.scheme == "https" and (parsed.hostname or "").lower() in HF_HOSTS:
                return url
    return None


def list_hf_files(
    repo_id: str,
    revision: str = "main",
    *,
    token: Optional[str] = None,
    timeout: float = 20.0,
) -> list[dict[str, Any]]:
    """Query Hugging Face tree API and return downloadable model/module files."""
    repo = validate_repo_id(repo_id)
    rev = validate_revision(revision)
    rev_q = urllib.parse.quote(rev, safe="/")
    url: Optional[str] = f"https://huggingface.co/api/models/{repo}/tree/{rev_q}?recursive=true"
    opener = _build_opener()
    raw_items: list[dict[str, Any]] = []
    pages = 0
    while url and pages < 20:
        pages += 1
        req = urllib.request.Request(url, headers=_hf_headers(token))
        try:
            with opener.open(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                next_url = _parse_next_link(resp.headers.get("Link"))
        except urllib.error.HTTPError as exc:
            if exc.code == 401:
                raise DownloadError("인증이 필요한 저장소입니다. 환경변수 HF_TOKEN을 설정해 주세요.") from None
            if exc.code == 403:
                raise DownloadError("접근 권한이 없습니다(게이트 모델 약관 동의 및 HF_TOKEN 확인 필요).") from None
            if exc.code == 404:
                raise DownloadError(f"저장소 또는 리비전을 찾을 수 없습니다: {repo}@{rev}") from None
            raise DownloadError(f"Hugging Face 목록 조회 실패 (HTTP {exc.code}).") from None
        except (OSError, ValueError) as exc:
            raise DownloadError(f"Hugging Face 연결 실패: {exc}") from None
        if not isinstance(data, list):
            raise DownloadError("Hugging Face API 응답 형식이 올바르지 않습니다.")
        raw_items.extend(x for x in data if isinstance(x, dict))
        url = next_url

    files: list[dict[str, Any]] = []
    shard_counts: dict[tuple[str, str, str], int] = {}
    parsed_entries: list[tuple[str, int]] = []
    for item in raw_items:
        if item.get("type") != "file":
            continue
        rpath = str(item.get("path") or "").replace("\\", "/").lstrip("/")
        if not rpath or Path(rpath).suffix.lower() not in ALLOWED_DOWNLOAD_EXTS:
            continue
        size = int((item.get("lfs") or {}).get("size") or item.get("size") or 0)
        parsed_entries.append((rpath, size))
        m = _SHARD_RE.match(Path(rpath).name)
        if m:
            parent = str(Path(rpath).parent).replace("\\", "/")
            key = (parent, m.group(1), m.group(3))
            shard_counts[key] = shard_counts.get(key, 0) + 1

    for rpath, size in sorted(parsed_entries, key=lambda x: x[0].casefold()):
        name = Path(rpath).name
        m = _SHARD_RE.match(name)
        shard_total = int(m.group(3)) if m else 1
        shard_index = int(m.group(2)) if m else 1
        files.append(
            {
                "path": rpath,
                "name": name,
                "size": size,
                "suggested_kind": suggest_kind(rpath),
                "suggested_model_id": suggest_model_id(repo, rpath),
                "shard_index": shard_index,
                "shard_total": shard_total,
            }
        )
    return files


def download_hf_file(
    repo_id: str,
    repo_file: str,
    dest_path: Path,
    *,
    revision: str = "main",
    token: Optional[str] = None,
    timeout: float = 60.0,
    cancel_event: Optional[threading.Event] = None,
    on_progress: Optional[Callable[[int, int, float], None]] = None,
) -> dict[str, Any]:
    """Stream-download one file from Hugging Face with `.part` resume and atomic rename."""
    repo = validate_repo_id(repo_id)
    rev = validate_revision(revision)
    rel = validate_repo_file(repo_file)
    dest = dest_path.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    rev_q = urllib.parse.quote(rev, safe="/")
    rel_q = urllib.parse.quote(rel, safe="/")
    url = f"https://huggingface.co/{repo}/resolve/{rev_q}/{rel_q}"
    opener = _build_opener()

    resume_from = part.stat().st_size if part.is_file() else 0
    extra = {"Range": f"bytes={resume_from}-"} if resume_from > 0 else {}
    req = urllib.request.Request(url, headers=_hf_headers(token, extra))

    try:
        resp = opener.open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and resume_from > 0:
            # Stale partial file larger than remote: restart cleanly from byte 0.
            part.unlink(missing_ok=True)
            resume_from = 0
            req = urllib.request.Request(url, headers=_hf_headers(token))
            try:
                resp = opener.open(req, timeout=timeout)
            except urllib.error.HTTPError as exc2:
                raise DownloadError(f"다운로드 실패 (HTTP {exc2.code}): {rel}") from None
        elif exc.code in (401, 403):
            raise DownloadError("인증/권한 오류입니다. 게이트 모델은 약관 동의 후 HF_TOKEN을 설정해 주세요.") from None
        elif exc.code == 404:
            raise DownloadError(f"파일을 찾을 수 없습니다: {repo}@{rev}/{rel}") from None
        else:
            raise DownloadError(f"다운로드 실패 (HTTP {exc.code}): {rel}") from None
    except OSError as exc:
        raise DownloadError(f"네트워크 오류: {exc}") from None

    with resp:
        status = getattr(resp, "status", 200)
        clen = resp.headers.get("Content-Length")
        remaining_len = int(clen) if clen and clen.isdigit() else 0
        if status == 206 and resume_from > 0:
            mode = "ab"
            downloaded = resume_from
            total = resume_from + remaining_len if remaining_len else 0
            crange = resp.headers.get("Content-Range", "")
            m = re.search(r"/(\d+)$", crange)
            if m:
                total = int(m.group(1))
        else:
            mode = "wb"
            downloaded = 0
            total = remaining_len

        started = time.monotonic()
        session_bytes = 0
        last_cb = 0.0
        if on_progress:
            on_progress(downloaded, total, 0.0)

        with part.open(mode) as out:
            while True:
                if cancel_event and cancel_event.is_set():
                    raise DownloadCancelled("다운로드가 취소되었습니다.")
                chunk = resp.read(_CHUNK_BYTES)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                session_bytes += len(chunk)
                now = time.monotonic()
                if on_progress and (now - last_cb >= 0.25 or (total and downloaded >= total)):
                    elapsed = max(now - started, 1e-3)
                    on_progress(downloaded, total, session_bytes / elapsed)
                    last_cb = now
            out.flush()

        if total and downloaded < total:
            raise DownloadError(f"전송이 완료되기 전에 연결이 끊어졌습니다 ({downloaded}/{total} bytes). 다시 실행하면 이어받기 됩니다.")

    part.replace(dest)
    elapsed = max(time.monotonic() - started, 1e-3)
    if on_progress:
        on_progress(downloaded, total or downloaded, session_bytes / elapsed)
    return {
        "repo": repo,
        "revision": rev,
        "file": rel,
        "path": str(dest),
        "bytes": downloaded,
        "elapsed_s": round(elapsed, 2),
    }


@dataclass
class _ActiveJob:
    job_id: str
    repo: str
    revision: str
    kind: str
    model_id: str
    files: list[str]
    state: str = "running"  # running | done | cancelled | error
    current_index: int = 0
    current_file: str = ""
    file_downloaded: int = 0
    file_total: int = 0
    speed_bps: float = 0.0
    completed: list[dict[str, Any]] = field(default_factory=list)
    error: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def to_dict(self) -> dict[str, Any]:
        pct = (100.0 * self.file_downloaded / self.file_total) if self.file_total > 0 else None
        return {
            "id": self.job_id,
            "repo": self.repo,
            "revision": self.revision,
            "kind": self.kind,
            "model_id": self.model_id,
            "files": list(self.files),
            "state": self.state,
            "current_index": self.current_index,
            "total_files": len(self.files),
            "current_file": self.current_file,
            "file_downloaded": self.file_downloaded,
            "file_total": self.file_total,
            "percent": round(pct, 1) if pct is not None else None,
            "speed_mb_s": round(self.speed_bps / (1024 * 1024), 2),
            "completed": list(self.completed),
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class DownloadManager:
    """Single-slot background download manager for `/manager/` Web UI."""

    def __init__(
        self,
        get_dirs: Callable[[], tuple[Path, Path]],
        on_complete: Optional[Callable[[], None]] = None,
    ):
        self._get_dirs = get_dirs
        self._on_complete = on_complete
        self._lock = threading.Lock()
        self._current: Optional[_ActiveJob] = None
        self._history: list[dict[str, Any]] = []

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._current.to_dict() if self._current and self._current.state == "running" else None,
                "last": self._current.to_dict() if self._current else (self._history[0] if self._history else None),
                "history": list(self._history[:10]),
            }

    def start(
        self,
        *,
        repo: str,
        files: list[str],
        kind: str = "model",
        model_id: Optional[str] = None,
        revision: str = "main",
        all_shards: bool = False,
        target_models_dir: Optional[Path] = None,
        target_modules_dir: Optional[Path] = None,
    ) -> dict[str, Any]:
        repo_norm = validate_repo_id(repo)
        rev_norm = validate_revision(revision)
        kind_norm = validate_kind(kind)
        if not isinstance(files, list) or not files:
            raise DownloadError("다운로드할 파일을 하나 이상 선택해 주세요.")
        clean_files = [validate_repo_file(f) for f in files]
        if all_shards:
            repo_listing = [row["path"] for row in list_hf_files(repo_norm, rev_norm)]
            expanded: list[str] = []
            for f in clean_files:
                for s in expand_shards(repo_listing, f):
                    if s not in expanded:
                        expanded.append(s)
            clean_files = expanded

        eff_model_id = (
            validate_model_id(model_id or suggest_model_id(repo_norm, clean_files[0]))
            if kind_norm == "model"
            else ""
        )
        default_models_dir, default_modules_dir = self._get_dirs()
        models_dir = target_models_dir or default_models_dir
        modules_dir = target_modules_dir or (
            (models_dir / "attachments") if target_models_dir is not None else default_modules_dir
        )
        ensure_model_layout(models_dir, modules_dir)
        targets = [
            (
                f,
                resolve_target_path(
                    models_dir,
                    modules_dir,
                    kind=kind_norm,
                    repo_file=f,
                    model_id=eff_model_id or None,
                    repo_id=repo_norm,
                ),
            )
            for f in clean_files
        ]

        with self._lock:
            if self._current and self._current.state == "running":
                raise DownloadError("이미 진행 중인 다운로드가 있습니다. 완료되거나 취소한 뒤 다시 시작하세요.")
            job = _ActiveJob(
                job_id=f"dl-{int(time.time())}",
                repo=repo_norm,
                revision=rev_norm,
                kind=kind_norm,
                model_id=eff_model_id,
                files=clean_files,
                current_file=clean_files[0],
            )
            self._current = job

        def _worker() -> None:
            try:
                for idx, (rel, dest) in enumerate(targets):
                    with self._lock:
                        job.current_index = idx
                        job.current_file = rel
                        job.file_downloaded = 0
                        job.file_total = 0
                        job.speed_bps = 0.0

                    def _prog(done_b: int, total_b: int, speed: float) -> None:
                        with self._lock:
                            job.file_downloaded = done_b
                            job.file_total = total_b
                            job.speed_bps = speed

                    res = download_hf_file(
                        repo_norm,
                        rel,
                        dest,
                        revision=rev_norm,
                        cancel_event=job.cancel_event,
                        on_progress=_prog,
                    )
                    with self._lock:
                        job.completed.append(res)
                with self._lock:
                    job.state = "done"
                    job.finished_at = time.time()
                    self._history.insert(0, job.to_dict())
                    self._history = self._history[:10]
                if self._on_complete:
                    try:
                        self._on_complete()
                    except Exception:
                        pass
            except DownloadCancelled as exc:
                with self._lock:
                    job.state = "cancelled"
                    job.error = str(exc)
                    job.finished_at = time.time()
                    self._history.insert(0, job.to_dict())
                    self._history = self._history[:10]
            except Exception as exc:
                with self._lock:
                    job.state = "error"
                    job.error = str(exc)
                    job.finished_at = time.time()
                    self._history.insert(0, job.to_dict())
                    self._history = self._history[:10]

        t = threading.Thread(target=_worker, name="basalama-download", daemon=True)
        t.start()
        return job.to_dict()

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if not self._current or self._current.state != "running":
                return {"cancelled": False, "message": "진행 중인 다운로드가 없습니다."}
            self._current.cancel_event.set()
            return {"cancelled": True, "id": self._current.job_id}
