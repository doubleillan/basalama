#!/usr/bin/env python3
"""Safe Git push helper for basalama (invoked by git-push.bat).

Safety guarantees:
- Automatically stages safe new (untracked) files while skipping forbidden ones
  (use `--no-untracked` to skip new files, or `--add` to pick specific ones).
- Blocks forbidden files (weights, binaries, caches, credentials, local configs)
  if they are staged, modified, explicitly added, or present in unpushed commits.
- Never force-pushes or rewrites history.
- Supports `--preview` / `--dry-run` with zero mutations.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable

FORBIDDEN_DIR_PREFIXES = (
    ".local/",
    ".basalama/",
    ".agents/",
    "graphify-out/",
    "models/",
    "connection-data/",
    "experiments/",
    "scratch/",
    "build/",
    "bin/",
    "logs/",
)

FORBIDDEN_EXTENSIONS = {
    ".gguf",
    ".safetensors",
    ".basalt",
    ".bin",
    ".pt",
    ".pth",
    ".onnx",
    ".exe",
    ".dll",
    ".lib",
    ".exp",
    ".obj",
    ".pdb",
    ".ilk",
    ".log",
    ".tokens",
    ".env",
}

FORBIDDEN_NAME_PATTERNS = (
    re.compile(r"(^|/)\.env(\.|$)", re.IGNORECASE),
    re.compile(r"(^|/)\.graphifyignore$", re.IGNORECASE),
    re.compile(r"(^|/)local_config\.json$", re.IGNORECASE),
    re.compile(r"(^|/)worklog\.md$", re.IGNORECASE),
    re.compile(r"(secret|credential|api[_-]?key|id_rsa|id_ed25519)", re.IGNORECASE),
)

MAX_FILE_BYTES = 20 * 1024 * 1024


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


def check_forbidden_path(repo: Path, rel_path: str) -> str | None:
    norm = rel_path.replace("\\", "/").lstrip("./")
    low = norm.lower()
    for prefix in FORBIDDEN_DIR_PREFIXES:
        if low.startswith(prefix):
            return f"forbidden directory '{prefix}'"
    p = Path(norm)
    if p.suffix.lower() in FORBIDDEN_EXTENSIONS:
        return f"forbidden extension '{p.suffix.lower()}'"
    for pat in FORBIDDEN_NAME_PATTERNS:
        if pat.search(norm):
            return "forbidden sensitive/local filename pattern"
    full = repo / norm
    if full.is_file():
        try:
            size = full.stat().st_size
            if size > MAX_FILE_BYTES:
                return f"file exceeds {MAX_FILE_BYTES // (1024 * 1024)} MiB limit ({size} bytes)"
        except OSError:
            pass
    return None


def find_forbidden(repo: Path, paths: Iterable[str]) -> list[tuple[str, str]]:
    bad: list[tuple[str, str]] = []
    seen: set[str] = set()
    for p in paths:
        if not p or p in seen:
            continue
        seen.add(p)
        reason = check_forbidden_path(repo, p)
        if reason:
            bad.append((p, reason))
    return bad


def check_repo_state(repo: Path, remote: str) -> tuple[str, str]:
    r_top = run_git(repo, ["rev-parse", "--show-toplevel"], check=False)
    if r_top.returncode != 0:
        raise RuntimeError("Not inside a Git repository.")

    branch = run_git(repo, ["branch", "--show-current"]).stdout.strip()
    if not branch:
        raise RuntimeError("Detached HEAD is not supported. Checkout a branch first.")

    r_url = run_git(repo, ["remote", "get-url", "--push", remote], check=False)
    if r_url.returncode != 0:
        raise RuntimeError(f"Remote '{remote}' is not configured.")
    remote_url = r_url.stdout.strip()

    if run_git(repo, ["ls-files", "-u"]).stdout.strip():
        raise RuntimeError("Unmerged conflict files exist. Resolve conflicts first.")

    for marker in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply"):
        gpath = run_git(repo, ["rev-parse", "--git-path", marker]).stdout.strip()
        if gpath and (repo / gpath).exists():
            raise RuntimeError(f"Git operation in progress ({marker}). Finish or abort it first.")

    return branch, remote_url


def list_unpushed_files(repo: Path, remote: str, branch: str) -> tuple[list[str], list[str]]:
    upstream = f"{remote}/{branch}"
    r_has = run_git(repo, ["rev-parse", "--verify", upstream], check=False)
    if r_has.returncode == 0:
        commits = [ln for ln in run_git(repo, ["log", "--oneline", f"{upstream}..HEAD"]).stdout.splitlines() if ln.strip()]
        files = [ln for ln in run_git(repo, ["diff", "--name-only", f"{upstream}..HEAD"]).stdout.splitlines() if ln.strip()]
        return commits, files
    # First push on branch: inspect all commits reachable from HEAD
    r_head = run_git(repo, ["rev-parse", "--verify", "HEAD"], check=False)
    if r_head.returncode != 0:
        return [], []
    commits = [ln for ln in run_git(repo, ["log", "--oneline", "HEAD"]).stdout.splitlines() if ln.strip()]
    files = [ln for ln in run_git(repo, ["ls-tree", "-r", "--name-only", "HEAD"]).stdout.splitlines() if ln.strip()]
    return commits, files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safe Git push helper for basalama")
    parser.add_argument("message_pos", nargs="?", default=None, help="Commit message (positional)")
    parser.add_argument("-m", "--message", default=None, help="Commit message")
    parser.add_argument("--remote", default="origin", help="Target remote name (default: origin)")
    parser.add_argument("--add", action="append", default=[], help="Explicitly stage an untracked/modified file")
    parser.add_argument("--no-untracked", action="store_true", help="Do not auto-stage new (untracked) files")
    parser.add_argument("--preview", "--dry-run", dest="preview", action="store_true", help="Show plan without modifying anything")
    parser.add_argument("--non-interactive", action="store_true", help="Do not prompt for stdin")
    parser.add_argument("--repo", default=None, help="Repository root (default: parent of scripts/)")
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve() if args.repo else Path(__file__).resolve().parent.parent
    msg = args.message or args.message_pos

    try:
        branch, remote_url = check_repo_state(repo, args.remote)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"Repository: {repo}")
    print(f"Target:     {args.remote} ({remote_url}) -> {branch}")

    staged = [p for p in run_git(repo, ["diff", "--cached", "--name-only"]).stdout.splitlines() if p.strip()]
    modified = [p for p in run_git(repo, ["diff", "--name-only"]).stdout.splitlines() if p.strip()]
    untracked = [
        p
        for p in run_git(repo, ["ls-files", "--others", "--exclude-standard"]).stdout.splitlines()
        if p.strip()
    ]
    unpushed_commits, unpushed_files = list_unpushed_files(repo, args.remote, branch)

    print(f"Staged ({len(staged)}):")
    for p in staged:
        print(f"  S  {p}")
    print(f"Modified tracked ({len(modified)}):")
    for p in modified:
        print(f"  M  {p}")
    print(f"Untracked ({len(untracked)}):")
    for p in untracked:
        print(f"  ?  {p}")
    if unpushed_commits:
        print(f"Unpushed commits ({len(unpushed_commits)}):")
        for c in unpushed_commits[:10]:
            print(f"  *  {c}")

    # Determine explicit additions / safe untracked auto-staging
    explicit_add: list[str] = []
    skipped_untracked: list[tuple[str, str]] = []
    for item in args.add:
        norm = item.replace("\\", "/")
        if not (repo / norm).exists():
            print(f"[ERROR] File specified in --add does not exist: {item}", file=sys.stderr)
            return 1
        explicit_add.append(norm)

    if untracked and not explicit_add and not args.no_untracked:
        for p in untracked:
            reason = check_forbidden_path(repo, p)
            if reason:
                skipped_untracked.append((p, reason))
            else:
                explicit_add.append(p)
        if explicit_add:
            print(f"\nAuto-staging {len(explicit_add)} safe new file(s).")
        if skipped_untracked:
            print(f"Skipping {len(skipped_untracked)} forbidden new file(s):")
            for p, reason in skipped_untracked:
                print(f"  !  {p}: {reason}")

    # Stage plan: already staged + modified tracked + safe/selected untracked
    planned_commit_files = sorted(set(staged) | set(modified) | set(explicit_add))

    # Guard: block forbidden files EVEN IF ALREADY STAGED or in unpushed commits
    bad_staged = find_forbidden(repo, planned_commit_files)
    bad_unpushed = find_forbidden(repo, unpushed_files)
    if bad_staged or bad_unpushed:
        print("[BLOCKED] Forbidden files detected; aborting push:", file=sys.stderr)
        for p, reason in bad_staged:
            print(f"  - [working/staged] {p}: {reason}", file=sys.stderr)
        for p, reason in bad_unpushed:
            print(f"  - [unpushed commit] {p}: {reason}", file=sys.stderr)
        return 2

    if not planned_commit_files and not unpushed_commits:
        print("[OK] Nothing to commit or push.")
        return 0

    if args.preview:
        print("\n[PREVIEW] No changes made.")
        if planned_commit_files:
            print(f"[PREVIEW] Would stage and commit {len(planned_commit_files)} file(s).")
        if unpushed_commits or planned_commit_files:
            print(f"[PREVIEW] Would push '{branch}' to '{args.remote}' (fast-forward only, never --force).")
        return 0

    if planned_commit_files:
        if not msg:
            if args.non_interactive or not sys.stdin.isatty():
                print("[ERROR] Commit message is required (pass as argument or -m).", file=sys.stderr)
                return 1
            default_msg = f"Update basalama ({datetime.now().strftime('%Y-%m-%d %H:%M')})"
            msg = input(f"Commit message (Enter = '{default_msg}') > ").strip() or default_msg

        # Stage only intended files (tracked modified + explicit_add), never `git add -A`
        to_stage = sorted(set(modified) | set(explicit_add))
        if to_stage:
            r_add = run_git(repo, ["add", "--", *to_stage], check=False)
            if r_add.returncode != 0:
                print(f"[ERROR] git add failed:\n{r_add.stderr}", file=sys.stderr)
                return 1

        # Re-check staged index right before commit
        final_staged = [p for p in run_git(repo, ["diff", "--cached", "--name-only"]).stdout.splitlines() if p.strip()]
        bad_final = find_forbidden(repo, final_staged)
        if bad_final:
            print("[BLOCKED] Forbidden files in staged index; aborting commit:", file=sys.stderr)
            for p, reason in bad_final:
                print(f"  - {p}: {reason}", file=sys.stderr)
            return 2

        if final_staged:
            r_ci = run_git(repo, ["commit", "-m", msg], check=False)
            if r_ci.returncode != 0:
                print(f"[ERROR] git commit failed:\n{r_ci.stderr or r_ci.stdout}", file=sys.stderr)
                return 1
            print(r_ci.stdout.strip())

    # Push (never force)
    r_push = run_git(repo, ["push", "-u", args.remote, branch], check=False)
    if r_push.returncode != 0:
        print(f"[ERROR] git push failed (remote diverged or auth error):\n{r_push.stderr or r_push.stdout}", file=sys.stderr)
        return 1
    out = (r_push.stdout + "\n" + r_push.stderr).strip()
    if out:
        print(out)
    head_sha = run_git(repo, ["rev-parse", "HEAD"]).stdout.strip()
    print(f"[OK] Pushed {branch} -> {args.remote} ({head_sha[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
