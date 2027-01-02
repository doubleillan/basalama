"""Check the selected Git tree before installing an engine update.

Only parse Git blobs. Do not import the candidate, start a server, or read the user's keys.
"""
import ast
import re
import subprocess

ENGINE = "basalama"
LAUNCHER = "basalama_app.py"
FOLDER = "basalama/"
PORT = 19544
ACCESS = FOLDER + "api_access.py"
SETTINGS = FOLDER + "model_settings_api.py"
HANDLER = FOLDER + "api_server.py"
REQUIRED = (LAUNCHER, ACCESS, SETTINGS, HANDLER, "github_version.py", "scripts/api_update_guard.py")


def _git(repo, *args):
    result = subprocess.run(["git", *args], cwd=repo, capture_output=True, timeout=30)
    if result.returncode:
        raise RuntimeError("Cannot inspect API update files. The working tree was left untouched.")
    return result.stdout


def _private(path):
    parts = path.casefold().split("/")
    return (parts[0] in {"connection-data", ".local", "models", "character_chat_data"}
            or "localllmapi" in parts or parts[-1] in {"illama.key", "basalama.key", "api-providers.json", ".env"}
            or parts[-1].endswith(".dscapi"))


def _validate(sources):
    def literals(name):
        tree = sources[name]
        return {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}

    def calls(name):
        result = set()
        for node in ast.walk(sources[name]):
            if isinstance(node, ast.Call):
                result.add(getattr(node.func, "id", getattr(node.func, "attr", None)))
        return result

    listeners = [c for c in ast.walk(sources[LAUNCHER]) if isinstance(c, ast.Call)
                 and getattr(c.func, "id", None) == "open_listeners"]
    if not (any(len(c.args) >= 2 and getattr(c.args[0], "value", None) == ENGINE
                and getattr(c.args[1], "value", None) == PORT for c in listeners)
            and {"--api-network", "--rotate-api-key", "lan", "tailscale", "local"} <= literals(LAUNCHER)
            and {"/v1/models", "/v1/chat/completions", "/v1/model-settings"} <= literals(ACCESS)
            and {"ensure_key", "compare_digest", "client_allowed"} <= calls(ACCESS)
            and {"key_status", "handle"} <= calls(HANDLER)
            and "/v1/model-settings" in literals(HANDLER)
            and "x_model_settings" in literals(HANDLER)
            and any(isinstance(node, ast.keyword) and node.arg == "client_key_file"
                    for node in ast.walk(sources[LAUNCHER]))
            and {"revision", "changes", "fields"} <= literals(SETTINGS) | {
                kw.arg for kw in ast.walk(sources[SETTINGS]) if isinstance(kw, ast.keyword)}):
        raise RuntimeError(f"Expected authenticated {ENGINE} API on {PORT} or model settings missing. Check the update.")


def preflight(repo, sha, *, clean=False):
    if not re.fullmatch(r"[a-f0-9]{40}", sha):
        raise RuntimeError("Cannot identify the selected commit.")
    paths = _git(repo, "ls-tree", "-r", "--name-only", "-z", sha).decode("utf-8").split("\0")
    if any(_private(p) for p in paths):
        raise RuntimeError("The update would install local data or API credentials. Update stopped.")
    missing = set(REQUIRED) - set(paths)
    if missing:
        raise RuntimeError("Missing API files in update: " + ", ".join(sorted(missing)))
    if clean:
        # A clean sync can otherwise remove ignored or untracked local API patches.
        changed = _git(repo, "status", "--porcelain", "--untracked-files=all", "--ignored", "--", *REQUIRED)
        if changed:
            raise RuntimeError("Local API files were changed. Preserve and reconcile them before a clean sync.")
    try:
        trees = {p: ast.parse(_git(repo, "show", f"{sha}:{p}"), filename=p) for p in REQUIRED}
        _validate(trees)
    except (SyntaxError, ValueError) as exc:
        raise RuntimeError("API update files could not be parsed. Update stopped.") from exc
    print(f"[API] {ENGINE} {PORT} | key, LAN/Tailscale and model settings present. Existing credentials kept.")
