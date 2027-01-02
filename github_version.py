"""Read-only GitHub source comparison. No credentials, fetches, file writes or installs."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request

REPOSITORY = "doubleillan/basalama"
ROOT = Path(__file__).resolve().parent
SOURCE = {".py", ".js", ".mjs", ".html", ".css", ".bat", ".cmd", ".ps1", ".sh",
          ".c", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".cmake", ".rs"}
SHA = re.compile(r"[0-9a-f]{40}")
LABELS = {"idle": "자동 확인 꺼짐", "checking": "버전 확인 중", "latest": "최신 버전",
          "modified": "최신 커밋 · 로컬 수정", "update": "업데이트 있음", "ahead": "로컬 커밋이 앞섬",
          "different": "GitHub와 다름", "matched": "ZIP 소스 일치", "unknown": "버전 확인 불가"}


def _git(*args):
    return subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), *args],
                          env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_NO_LAZY_FETCH": "1"},
                          capture_output=True, timeout=8, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _head():
    if not (ROOT / ".git").exists():
        return ""
    output = _git("rev-parse", "--verify", "HEAD")
    value = output.stdout.decode("ascii").strip()
    if output.returncode or not SHA.fullmatch(value):
        raise ValueError("Cannot identify local Git HEAD")
    return value


def _github(endpoint):
    url = "https://api.github.com/repos/" + REPOSITORY + "/" + endpoint
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json",
                                              "Cache-Control": "no-cache", "User-Agent": "LocalApp-VersionCheck"})
    with urllib.request.urlopen(req, timeout=6) as response:
        raw = response.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError("Incomplete GitHub response")
        return json.loads(raw)


def _blob(raw):
    # Match the Git blob object ID, including its type and byte length.
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw, usedforsecurity=False).hexdigest()


def _archive_matches(tree):
    if not SHA.fullmatch(tree):
        raise ValueError("Missing tree")
    result = _github("git/trees/" + tree + "?recursive=1")
    if result.get("truncated") is not False or result.get("sha") != tree:
        raise ValueError("Incomplete source list")
    checked = set()
    for item in result["tree"]:
        name = item["path"]
        if item["type"] != "blob" or (Path(name).suffix.lower() not in SOURCE and Path(name).name != "CMakeLists.txt"):
            continue
        if any(part in ("", "..", ".", ".git") for part in name.split("/")) or "\\" in name or ":" in name:
            raise ValueError("Invalid source path")
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not SHA.fullmatch(item["sha"]):
            raise ValueError("Invalid source entry")
        if not path.is_file() or path.stat().st_size > 32 * 1024 * 1024:
            return False
        raw = path.read_bytes()
        if _blob(raw) != item["sha"] and _blob(raw.replace(b"\r\n", b"\n")) != item["sha"]:
            return False
        checked.add(name)
    if not {"github_version.py", "basalama_app.py"}.issubset(checked):
        raise ValueError("No app sources")
    return True


def compare():
    result = {"status": "unknown", "local": "", "remote": "", "dirty": False, "detail": ""}
    try:
        local = result["local"] = _head()
        branch = _github("branches/main")
        commit = branch["commit"]
        remote = commit["sha"]
        if not SHA.fullmatch(remote) or branch["name"] != "main":
            raise ValueError("Invalid branch")
        result["remote"] = remote
        if not local:
            result["status"] = "matched" if _archive_matches(commit["commit"]["tree"]["sha"]) else "different"
            result["detail"] = "Git 기록 없음 · 공개 소스 파일 기준"
        else:
            status = _git("status", "--porcelain", "--untracked-files=no", "--ignore-submodules=all")
            if status.returncode or local != _head():
                raise ValueError("Local state changed")
            result["dirty"] = bool(status.stdout.strip())
            if local == remote:
                result["status"] = "modified" if result["dirty"] else "latest"
            elif (any(p.get("sha") == local for p in commit.get("parents", []))
                  or _git("merge-base", "--is-ancestor", local, remote).returncode == 0):
                result["status"] = "update"
            elif _git("merge-base", "--is-ancestor", remote, local).returncode == 0:
                result["status"] = "ahead"
            else:
                # Never send unpublished commit IDs, file paths or diffs to GitHub.
                result["status"] = "different"
            if result["dirty"]:
                result["detail"] = "로컬에 수정한 파일이 있습니다."
    except urllib.error.HTTPError as exc:
        result["detail"] = "GitHub 조회 한도 또는 접근 제한" if exc.code in (403, 429) else f"GitHub HTTP {exc.code}"
        exc.close()
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, AttributeError, TypeError):
        result["detail"] = "인터넷 연결, GitHub 응답 또는 설치 폴더를 확인하세요."
    result.update(label=LABELS[result["status"]], checked=int(time.time()))
    return result


def describe(data):
    return (f"[{REPOSITORY}] {data['label']} | 설치 {data.get('local', '')[:10] or '—'}"
            f" | GitHub main {data.get('remote', '')[:10] or '—'} {data.get('detail', '')}").strip()


_lock = threading.Lock()
_state = {"status": "idle", "label": LABELS["idle"]}
_last = None
_starting_head = None


def _run():
    global _starting_head
    try:
        data = compare()
    except Exception:
        data = {"status": "unknown", "label": LABELS["unknown"]}
    with _lock:
        if _starting_head is None:
            _starting_head = data.get("local")
        if _starting_head and data.get("local") and _starting_head != data["local"]:
            data["label"] += " · 재시작 필요"
        _state.clear()
        _state.update(data)
    print(describe(data), flush=True)


def status(refresh=False):
    global _last
    with _lock:
        now = time.monotonic()
        if refresh and _state["status"] != "checking" and (_last is None or now - _last >= 30):
            _last = now
            _state.update(status="checking", label=LABELS["checking"])
            threading.Thread(target=_run, name="github-version", daemon=True).start()
        return dict(_state, repository=REPOSITORY)


def start():
    if os.environ.get("LOCAL_APP_VERSION_CHECK", "1") != "0":
        status(refresh=True)


if __name__ == "__main__":
    report = compare()
    print(describe(report))
    raise SystemExit(0 if report["status"] in ("latest", "matched") else 2 if report["status"] == "unknown" else 1)
