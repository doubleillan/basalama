"""Automated tests for git-push.bat and git-update.bat using a temporary bare remote and two clones.

Tests:
- Spaces & Korean path handling
- Preview mode (no mutations)
- Normal push (explicit --add + commit + push) and already-committed unpushed push
- Normal fast-forward update + rebuild-required vs rebuild-not-required notice
- No-change push and no-change update
- Local modification preservation (update refuses without reset/stash/clean)
- Diverged history refusal (update refuses without force/reset)
- Forbidden file blocking even when already staged
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], cwd: Path, env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    e = dict(os.environ)
    e["BASALAMA_NO_PAUSE"] = "1"
    e["PYTHONUTF8"] = "1"
    if env:
        e.update(env)
    res = subprocess.run(cmd, cwd=str(cwd), env=e, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and res.returncode != 0:
        raise RuntimeError(f"Command {cmd} failed ({res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res


def _install_bat_pair(clone_dir: Path) -> None:
    (clone_dir / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "git-push.bat", clone_dir / "git-push.bat")
    shutil.copy2(REPO_ROOT / "git-update.bat", clone_dir / "git-update.bat")
    shutil.copy2(REPO_ROOT / "scripts" / "git_push.py", clone_dir / "scripts" / "git_push.py")
    shutil.copy2(REPO_ROOT / "scripts" / "git_update.py", clone_dir / "scripts" / "git_update.py")


class GitBatWorkflowTest(unittest.TestCase):
    def test_full_bat_workflow_on_two_clones(self) -> None:
        base_tmp = REPO_ROOT / ".local" / "cache"
        base_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base_tmp) as td:
            root = Path(td)
            bare = root / "remote.git"
            clone_a = root / "복제본 A (테스트)"
            clone_b = root / "복제본 B (테스트)"

            _run(["git", "init", "--bare", "--initial-branch=main", str(bare)], cwd=root)
            _run(["git", "clone", str(bare), str(clone_a)], cwd=root)
            _run(["git", "config", "user.name", "Test User"], cwd=clone_a)
            _run(["git", "config", "user.email", "test@example.com"], cwd=clone_a)
            _run(["git", "checkout", "-B", "main"], cwd=clone_a)

            _install_bat_pair(clone_a)
            (clone_a / "README.md").write_text("initial\n", encoding="utf-8")
            _run(["git", "add", "git-push.bat", "git-update.bat", "scripts/git_push.py", "scripts/git_update.py", "README.md"], cwd=clone_a)
            _run(["git", "commit", "-m", "initial commit"], cwd=clone_a)
            _run(["git", "push", "-u", "origin", "main"], cwd=clone_a)

            _run(["git", "clone", str(bare), str(clone_b)], cwd=root)
            _run(["git", "config", "user.name", "Test User"], cwd=clone_b)
            _run(["git", "config", "user.email", "test@example.com"], cwd=clone_b)

            # 1. No-change push & update
            r = _run(["cmd", "/c", str(clone_a / "git-push.bat"), "--non-interactive"], cwd=clone_a, check=False)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("Nothing to commit or push", r.stdout)

            r = _run(["cmd", "/c", str(clone_b / "git-update.bat")], cwd=clone_b, check=False)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("Already up to date", r.stdout)

            # 2. Preview mode on push (must not commit or push)
            (clone_a / "README.md").write_text("updated v2\n", encoding="utf-8")
            head_before = _run(["git", "rev-parse", "HEAD"], cwd=clone_a).stdout.strip()
            r = _run(["cmd", "/c", str(clone_a / "git-push.bat"), "--preview"], cwd=clone_a, check=False)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("[PREVIEW]", r.stdout)
            self.assertEqual(_run(["git", "rev-parse", "HEAD"], cwd=clone_a).stdout.strip(), head_before)

            # 3. Normal push (modified tracked + explicit --add new file)
            (clone_a / "notes.txt").write_text("hello\n", encoding="utf-8")
            r = _run(
                ["cmd", "/c", "call", str(clone_a / "git-push.bat"), "--non-interactive", "--add", "notes.txt", "update docs"],
                cwd=clone_a,
                check=False,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("[OK] Pushed main", r.stdout)

            # 4. Preview mode on update (must not move HEAD)
            b_head_before = _run(["git", "rev-parse", "HEAD"], cwd=clone_b).stdout.strip()
            r = _run(["cmd", "/c", str(clone_b / "git-update.bat"), "--preview"], cwd=clone_b, check=False)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("[PREVIEW]", r.stdout)
            self.assertEqual(_run(["git", "rev-parse", "HEAD"], cwd=clone_b).stdout.strip(), b_head_before)

            # 5. Normal fast-forward update (docs only -> rebuild NOT required)
            r = _run(["cmd", "/c", str(clone_b / "git-update.bat")], cwd=clone_b, check=False)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("Fast-forward updated", r.stdout)
            self.assertIn("rebuild NOT required", r.stdout)

            # 6. Source change triggers REBUILD REQUIRED notice + already-committed unpushed push
            (clone_a / "src").mkdir(exist_ok=True)
            (clone_a / "src" / "dummy.cpp").write_text("// test\n", encoding="utf-8")
            _run(["git", "add", "src/dummy.cpp"], cwd=clone_a)
            _run(["git", "commit", "-m", "add dummy cpp"], cwd=clone_a)
            r = _run(["cmd", "/c", str(clone_a / "git-push.bat"), "--non-interactive"], cwd=clone_a, check=False)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

            r = _run(["cmd", "/c", str(clone_b / "git-update.bat")], cwd=clone_b, check=False)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("REBUILD REQUIRED", r.stdout)

            # 7. Forbidden file blocked EVEN WHEN ALREADY STAGED
            (clone_a / "bad.gguf").write_bytes(b"GGUF")
            _run(["git", "add", "-f", "bad.gguf"], cwd=clone_a)
            r = _run(
                ["cmd", "/c", "call", str(clone_a / "git-push.bat"), "--non-interactive", "should fail"],
                cwd=clone_a,
                check=False,
            )
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("[BLOCKED]", r.stderr)
            # Clean up staged forbidden test file
            _run(["git", "rm", "--cached", "bad.gguf"], cwd=clone_a)
            (clone_a / "bad.gguf").unlink()

            # 8. Local edits preserved when update refuses
            (clone_a / "README.md").write_text("remote v3\n", encoding="utf-8")
            _run(["cmd", "/c", str(clone_a / "git-push.bat"), "--non-interactive", "v3"], cwd=clone_a)

            (clone_b / "README.md").write_text("local precious edit\n", encoding="utf-8")
            r = _run(["cmd", "/c", str(clone_b / "git-update.bat")], cwd=clone_b, check=False)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("[BLOCKED]", r.stderr)
            self.assertEqual((clone_b / "README.md").read_text(encoding="utf-8"), "local precious edit\n")

            # 9. Diverged history refused and local commit preserved
            _run(["git", "add", "README.md"], cwd=clone_b)
            _run(["git", "commit", "-m", "local diverged commit"], cwd=clone_b)
            b_diverged_sha = _run(["git", "rev-parse", "HEAD"], cwd=clone_b).stdout.strip()
            r = _run(["cmd", "/c", str(clone_b / "git-update.bat")], cwd=clone_b, check=False)
            self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
            self.assertIn("diverged", r.stderr.lower())
            self.assertEqual(_run(["git", "rev-parse", "HEAD"], cwd=clone_b).stdout.strip(), b_diverged_sha)


if __name__ == "__main__":
    unittest.main()
