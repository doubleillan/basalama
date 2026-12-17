"""Opt-in, payload-free startup diagnostics on stderr (BASALAMA_STAGE_TRACE=1)."""
from contextlib import contextmanager
import json
import os
import sys
import time


def mark(phase, state, code=None, error=None):
    if os.environ.get("BASALAMA_STAGE_TRACE") != "1":
        return
    event = dict(phase=phase, state=state, pid=os.getpid(), monotonic_ns=time.monotonic_ns())
    if error is not None:
        event["error"] = type(error).__name__
    if type(code) is int:
        event["code"] = code
    try:
        print(json.dumps(event), file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


@contextmanager
def phase(name):
    mark(name, "begin")
    try:
        yield
    except BaseException as exc:
        # Exception messages can contain paths, command arguments or protocol payloads.
        mark(name, "failed", getattr(exc, "winerror", None) or getattr(exc, "errno", None), exc)
        raise
    else:
        mark(name, "done")
