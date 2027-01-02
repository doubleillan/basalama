"""Offline source checks for Git, ZIP, edited installs and network failures."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import github_version as version

OLD, NEW, TREE = "1" * 40, "2" * 40, "3" * 40
BRANCH = {"name": "main", "commit": {"sha": NEW, "parents": [{"sha": OLD}], "commit": {"tree": {"sha": TREE}}}}


class GitHubVersionTests(unittest.TestCase):
    def test_git(self):
        with patch.object(version, "_github", return_value=BRANCH) as request:
            for head, changes, expected in ((OLD, b"", "update"), (NEW, b"", "latest"), (NEW, b" M file", "modified")):
                with self.subTest(status=expected), patch.object(version, "_head", return_value=head), \
                        patch.object(version, "_git", return_value=subprocess.CompletedProcess([], 0, changes)):
                    result = version.compare()
                    self.assertEqual(result["status"], expected)
                    self.assertEqual(result["dirty"], bool(changes))
                    request.assert_called_with("branches/main")

    def test_no_success_on_network_error_or_malformed_response(self):
        with patch.object(version, "_head", return_value=NEW):
            with patch.object(version, "_github", side_effect=TimeoutError):
                self.assertEqual(version.compare()["status"], "unknown")
            with patch.object(version, "_github", return_value={"name": "main", "commit": {"sha": "invalid"}}):
                self.assertEqual(version.compare()["status"], "unknown")

    def test_zip(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(version, "ROOT", Path(tmp)):
            entries = []
            for name in ("github_version.py", "basalama_app.py"):
                (Path(tmp) / name).write_bytes(b"example\r\n")
                entries.append({"path": name, "type": "blob", "sha": version._blob(b"example\n")})

            def fetch(path):
                if path == "branches/main":
                    return BRANCH
                self.assertEqual(path, "git/trees/" + TREE + "?recursive=1")
                return {"tree": entries, "truncated": False, "sha": TREE}

            with patch.object(version, "_github", side_effect=fetch):
                self.assertEqual(version.compare()["status"], "matched")
                entries.insert(0, dict(entries[0], path="../unrelated.py"))
                self.assertEqual(version.compare()["status"], "unknown")
                entries.pop(0)
                (Path(tmp) / "basalama_app.py").write_bytes(b"changed")
                self.assertEqual(version.compare()["status"], "different")

    def test_no_startup_request_when_disabled(self):
        with patch.dict("os.environ", {"LOCAL_APP_VERSION_CHECK": "0"}), patch.object(version, "status") as status:
            version.start()
            status.assert_not_called()


if __name__ == "__main__":
    unittest.main()
