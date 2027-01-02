#!/usr/bin/env python3
"""Safe Git fast-forward update helper for basalama (invoked by git-update.bat).

Safety guarantees:
- Fetches target remote and allows ONLY fast-forward updates (`git merge --ff-only`).
- Preserves all local uncommitted changes, untracked files, and diverged commits:
  never runs `git reset`, `git clean`, `git stash`, or `git checkout -f`.
- Reports whether source files changed and whether rebuilding `basalt.exe` is required.
- Supports `--preview` / `--dry-run` with zero mutations.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

if __package__:
    from .api_update_guard import preflight
else:
    from api_update_guard import preflight

REBUILD_TRIGGER_PREFIXES = ("src/", "include/", "cmake/")
REBUILD_TRIGGER_FILES = {"cmakelists.txt"}
DEFAULT_BUILD_MODELS = "qwen4exp+qwen35+gemma4+deepseek41+museglimmer"
DEFAULT_BUILD_DIR = r"build\multi-release"
DEFAULT_BUILD_TARGET = "basalt"


def run_build(repo: Path, models: str = DEFAULT_BUILD_MODELS) -> int:
    build_cmd = repo / "scripts" / "build_windows.cmd"
    if not build_cmd.is_file():
        print("[WARN] scripts\\build_windows.cmd not found; skipping automatic rebuild.")
        return 0
    print(f"[BUILD] Running {build_cmd.name} --models {models} --build-dir {DEFAULT_BUILD_DIR} --target {DEFAULT_BUILD_TARGET}")
    res = subprocess.run(
        [
            "cmd", "/c", str(build_cmd),
            "--models", models,
            "--build-dir", DEFAULT_BUILD_DIR,
            "--target", DEFAULT_BUILD_TARGET,
        ],
        cwd=str(repo),
        check=False,
    )
    if res.returncode != 0:
        print(f"[ERROR] Automatic rebuild failed with exit code {res.returncode}.", file=sys.stderr)
    return res.returncode


def run_git(repo: Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.quotePath=false", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def needs_rebuild(changed_files: list[str]) -> bool:
    for f in changed_files:
        low = f.replace("\\", "/").lower()
        if low in REBUILD_TRIGGER_FILES or low.startswith(REBUILD_TRIGGER_PREFIXES):
            return True
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safe fast-forward Git updater for basalama")
    parser.add_argument("--remote", default="origin", help="Remote name (default: origin)")
    parser.add_argument("--preview", "--dry-run", dest="preview", action="store_true", help="Preview update without modifying working tree")
    parser.add_argument("--no-build", action="store_true", help="Skip automatic rebuild even if C++/CUDA/CMake sources changed")
    parser.add_argument("--build", action="store_true", help="Run engine rebuild even if already up to date")
    parser.add_argument("--models", default=DEFAULT_BUILD_MODELS, help=f"Models to build on rebuild (default: {DEFAULT_BUILD_MODELS})")
    parser.add_argument("--repo", default=None, help="Repository root (default: parent of scripts/)")
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve() if args.repo else Path(__file__).resolve().parent.parent

    r_top = run_git(repo, ["rev-parse", "--show-toplevel"], check=False)
    if r_top.returncode != 0:
        print("[ERROR] Not inside a Git repository.", file=sys.stderr)
        return 1

    branch = run_git(repo, ["branch", "--show-current"]).stdout.strip()
    if not branch:
        print("[ERROR] Detached HEAD is not supported. Checkout a branch first.", file=sys.stderr)
        return 1

    r_url = run_git(repo, ["remote", "get-url", args.remote], check=False)
    if r_url.returncode != 0:
        print(f"[ERROR] Remote '{args.remote}' is not configured.", file=sys.stderr)
        return 1

    print(f"Repository: {repo}")
    print(f"Source:     {args.remote} <- {branch}")

    # Check in-progress git state
    for marker in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply"):
        gpath = run_git(repo, ["rev-parse", "--git-path", marker]).stdout.strip()
        if gpath and (repo / gpath).exists():
            print(f"[BLOCKED] Git operation in progress ({marker}). Local state preserved.", file=sys.stderr)
            return 2

    # Check local tracked changes (never reset/stash/clean)
    status_tracked = run_git(repo, ["status", "--porcelain", "--untracked-files=no"]).stdout.strip()
    if status_tracked:
        print("[BLOCKED] Local uncommitted/staged changes detected. All local changes preserved:", file=sys.stderr)
        for line in status_tracked.splitlines():
            print(f"  {line}", file=sys.stderr)
        print("Commit or resolve your local changes before updating.", file=sys.stderr)
        return 2

    if args.preview:
        # Preview uses ls-remote / existing remote-tracking ref without mutating refs if possible,
        # or reports current ahead/behind after read-only check.
        r_ls = run_git(repo, ["ls-remote", "--heads", args.remote, branch], check=False)
        if r_ls.returncode != 0:
            print(f"[ERROR] Cannot reach remote '{args.remote}':\n{r_ls.stderr.strip()}", file=sys.stderr)
            return 1
        line = r_ls.stdout.strip()
        if not line:
            print(f"[ERROR] Remote branch '{args.remote}/{branch}' does not exist.", file=sys.stderr)
            return 1
        remote_sha = line.split()[0]
        local_sha = run_git(repo, ["rev-parse", "HEAD"]).stdout.strip()
        print(f"[PREVIEW] Local HEAD:  {local_sha[:12]}")
        print(f"[PREVIEW] Remote HEAD: {remote_sha[:12]}")
        if local_sha == remote_sha:
            print("[PREVIEW] Already up to date. No source update or rebuild needed.")
        else:
            print("[PREVIEW] Remote has a different commit. Run without --preview to fetch and fast-forward.")
        return 0

    r_fetch = run_git(repo, ["fetch", "--prune", args.remote], check=False)
    if r_fetch.returncode != 0:
        print(f"[ERROR] git fetch failed:\n{r_fetch.stderr.strip()}", file=sys.stderr)
        return 1

    upstream = f"{args.remote}/{branch}"
    r_up = run_git(repo, ["rev-parse", "--verify", upstream], check=False)
    if r_up.returncode != 0:
        print(f"[ERROR] Remote tracking branch '{upstream}' not found.", file=sys.stderr)
        return 1

    target = r_up.stdout.strip()
    try:
        preflight(repo, target)
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"[BLOCKED] {exc}", file=sys.stderr)
        return 3
    counts = run_git(repo, ["rev-list", "--left-right", "--count", f"HEAD...{target}"]).stdout.strip().split()
    ahead, behind = int(counts[0]), int(counts[1])

    if ahead == 0 and behind == 0:
        print("[OK] Already up to date. Source unchanged; executable rebuild NOT required.")
        if args.build and not args.no_build:
            return run_build(repo, args.models)
        return 0

    if ahead > 0 and behind == 0:
        print(f"[OK] Local branch is ahead of {upstream} by {ahead} commit(s). Nothing to pull; rebuild NOT required.")
        return 0

    if ahead > 0 and behind > 0:
        print(
            f"[BLOCKED] History has diverged (local ahead by {ahead}, remote ahead by {behind}). "
            "Fast-forward is impossible. Local commits preserved.",
            file=sys.stderr,
        )
        return 3

    # behind > 0 and ahead == 0 -> safe fast-forward check
    changed_files = [
        ln for ln in run_git(repo, ["diff", "--name-only", f"HEAD..{target}"]).stdout.splitlines() if ln.strip()
    ]
    old_sha = run_git(repo, ["rev-parse", "HEAD"]).stdout.strip()

    r_ff = run_git(repo, ["merge", "--ff-only", "--no-overwrite-ignore", target], check=False)
    if r_ff.returncode != 0:
        print(
            "[BLOCKED] Fast-forward update refused (possible untracked file conflict). Local files preserved:\n"
            + (r_ff.stderr or r_ff.stdout).strip(),
            file=sys.stderr,
        )
        return 3

    new_sha = run_git(repo, ["rev-parse", "HEAD"]).stdout.strip()
    print(f"[OK] Fast-forward updated: {old_sha[:12]} -> {new_sha[:12]} ({len(changed_files)} file(s) changed)")
    if needs_rebuild(changed_files):
        print("[ACTION] Engine C++/CUDA/CMake sources changed -> Executable REBUILD REQUIRED.")
        if args.no_build or os.environ.get("BASALAMA_NO_AUTO_BUILD") == "1":
            print("[INFO] Automatic rebuild skipped (--no-build). Run scripts\\build_windows.cmd manually.")
            return 0
        if not (repo / "scripts" / "build_windows.cmd").is_file():
            return 0
        return run_build(repo, args.models)
    else:
        print("[INFO] Only Python/docs/scripts changed -> Executable rebuild NOT required.")
        if args.build and not args.no_build:
            return run_build(repo, args.models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
