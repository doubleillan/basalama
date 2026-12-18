"""Check persisted draft controls at the standalone engine launch boundary."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import engine_session as engine


class LaunchIntercepted(RuntimeError):
    pass


@pytest.mark.parametrize("embedded, selection, head, draft, override, drafter, count", [
    (True, None, None, True, None, "mtp", 4),
    (False, "asset", {"arch": "qwen4exp-mtp"}, True, None, "mtp", 4),
    (True, "asset", {"dflash": {"embedding_length": 2560}}, True, None, "dflash2", 4),
    (True, "asset", None, False, None, None, 1),
    (True, "asset", None, True, "off", None, 1),
    (False, None, None, True, None, None, 4),
])
def test_saved_draft_launch_arguments(tmp_path, monkeypatch, embedded, selection, head, draft, override, drafter, count):
    exe = tmp_path / "fixture"
    exe.touch()
    model = dict(id="fixture", arch="qwen4exp", path="fixture", mtp=embedded)
    session = engine.BasalamaEngineSession(SimpleNamespace(default_engine_exe=exe, cache_dir=tmp_path),
                                         Mock(get=Mock(return_value=model)))
    session.saved_settings_getter = lambda _: {"draft": draft, "draft-max": 4}
    if selection:
        session.module_selections["fixture"] = {"mtp-module": selection}
    module = Mock(side_effect=lambda _, m, opts, **kw: {**m, "mtp_path": "draft.gguf" if opts.get("mtp-module") else None})
    manifest = Mock(manifest_path=Path("fixture"), mtp_mounted=True, dflash2_mounted=True)
    parse = Mock(return_value=head)
    stop = Mock(side_effect=LaunchIntercepted)
    for name, value in {"apply_modules": module, "read_gguf_header": parse,
                        "_load_basalt_tokenizer": Mock(), "default_expert_profile": Mock(return_value=None),
                        "open_model_reference": Mock(return_value=nullcontext(manifest))}.items():
        monkeypatch.setattr(engine, name, value)
    monkeypatch.setattr(engine.subprocess, "Popen", stop)

    with pytest.raises(LaunchIntercepted):
        session.load("fixture", engram="fake", spec_mode=override)

    cmd = stop.call_args.args[0]
    assert cmd[cmd.index("--spec") + 1] == str(count)
    assert (cmd[cmd.index("--drafter") + 1] if "--drafter" in cmd else None) == drafter
    assert parse.call_count == int(head is not None)
    assert module.call_count == 1
