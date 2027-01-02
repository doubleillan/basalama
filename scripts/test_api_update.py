"""Test normal and rejected source updates in two temporary local Git repositories."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import api_update_guard as guard
import git_update as updater


def git(repo, *args):
    result = subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
                            cwd=repo, capture_output=True, encoding="utf-8", errors="replace", timeout=30)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return result.stdout.strip()


@unittest.skipUnless(shutil.which("git"), "Git required")
class UpdateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        self.repo, self.origin = folder / "client", folder / "upstream"
        self.origin.mkdir()
        git(self.origin, "init", "-b", "main")
        for filename in guard.REQUIRED:
            path = self.origin / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / filename, path)
        self.commit()
        git(folder, "clone", "--no-hardlinks", str(self.origin), str(self.repo))
        self.local = self.repo / ".local" / "api-providers.json"
        self.local.parent.mkdir(parents=True)
        self.local.write_text('{"local":true}', encoding="utf-8")

    def commit(self):
        git(self.origin, "add", "--all")
        git(self.origin, "commit", "-m", "test")
        return git(self.origin, "rev-parse", "HEAD")

    def update(self):
        return updater.main(["--repo", str(self.repo), "--no-build"]) == 0

    def test_fast_forward_preserves_user_data(self):
        (self.origin / "README.md").write_text("test", encoding="utf-8")
        new = self.commit()
        self.assertTrue(self.update())
        self.assertEqual(git(self.repo, "rev-parse", "HEAD"), new)
        self.assertEqual(self.local.read_text(), '{"local":true}')

    def test_missing_settings_stops_before_merge(self):
        before = git(self.repo, "rev-parse", "HEAD")
        (self.origin / guard.SETTINGS).unlink()
        self.commit()
        self.assertFalse(self.update())
        self.assertEqual(git(self.repo, "rev-parse", "HEAD"), before)
        self.assertTrue((self.repo / guard.SETTINGS).is_file())

    def test_unexpected_listener_and_private_files(self):
        entry = self.origin / guard.LAUNCHER
        source = entry.read_text(encoding="utf-8")
        entry.write_text(source.replace(str(guard.PORT), "12345"), encoding="utf-8")
        with self.assertRaises(RuntimeError):
            guard.preflight(self.origin, self.commit())
        entry.write_text(source, encoding="utf-8")
        (self.origin / "api-providers.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            guard.preflight(self.origin, self.commit())


if __name__ == "__main__":
    unittest.main()
