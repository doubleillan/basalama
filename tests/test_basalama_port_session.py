import json
import time
from unittest.mock import Mock

import pytest
from basalama import config
from basalama.named_cache import cache_options, NamedCache, specification
from test_basalama_live_control import resident_fixture


def request(s, **options):
    s._messages.put("T 23")
    s._messages.put("DONE 1 1 0 0 stop")
    return list(s.stream_chat([{"role": "user", "content": "hello"}], **options))[-1]


def test_sampling_wire():
    s = resident_fixture()
    s._native_dry = True
    request(s, repeat_penalty=1.2, presence_penalty=.2, frequency_penalty=-.5,
            dry_multiplier=.8, dry_base=2, dry_allowed_length=3)
    wire = s._proc.stdin.write.call_args.args[0].split()
    for opt in ("penalty_repeat=1.2", "penalty_last_n=64", "penalty_present=0.2",
                "penalty_freq=-0.5", "dry_multiplier=0.8", "dry_base=2", "dry_allowed_length=3"):
        assert opt in wire


@pytest.mark.parametrize("options", [{"dry_multiplier": 1}, {"dry_base": 0}, {"dry_allowed_length": True},
                                    {"presence_penalty": float("nan")}, {"repeat_penalty": 0}])
def test_invalid_or_unsupported(options):
    s = resident_fixture()
    with pytest.raises(ValueError):
        request(s, **options)
    s._proc.stdin.write.assert_not_called()


def test_limits():
    opts = cache_options({"ram-margin-gib": 3, "vram-margin-gib": .5, "cache-storage": "ram"})
    assert opts == ["--conversation-cache-min-free-mib", "3072", "--ram-reserve-mib", "3072",
                    "--vram-reserve-mib", "512", "--conversation-cache-mib", "1024"]
    assert not cache_options({})
    with pytest.raises(ValueError):
        cache_options({"ram-margin-gib": -1})
    with pytest.raises(ValueError):
        specification({"id": "bad id"})


def test_named_checkpoint():
    s = resident_fixture()
    s._named_cache = NamedCache()
    def reply(line):
        for msg in (["NCACHE 1"] if line.startswith("NCACHE LIST") else
                    ["NCACHE 1 a:256:6"] if line.startswith("NCACHE SAVE") else
                    ["NCACHE_HIT a 3", "T 23", "DONE 1 4 0 0 stop"]):
            s._messages.put(msg)
    s._proc.stdin.write.side_effect = reply
    end = list(s.stream_chat([{"role":"user", "content":"hi"}], illama_ram_cache={"id":"a"}))[-1]
    assert end["illama_ram_cache"]["restored_tokens"] == 3
    assert end["illama_ram_cache"]["state"] == "retained"
    assert s.cache_status({"drop_ids":["a"]})["entries"] == []
    assert s._proc.stdin.write.call_args.args[0].strip() == "NCACHE LIST a"


def test_output_capture_once(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOCAL_DIR", tmp_path)
    folder = tmp_path / "native-output-capture"
    folder.mkdir()
    nonce = "0123456789abcdef"
    (folder/"arm.json").write_text(json.dumps(dict(nonce=nonce, expires_at=time.time()+60)))
    s = resident_fixture()
    request(s, illama_capture_output=nonce)
    assert next(folder.glob("*/raw-output.txt")).read_bytes() == b"answer"
    with pytest.raises(ValueError):
        request(s, illama_capture_output=nonce)


def test_registry_manifest_matching_relocated_file(tmp_path, monkeypatch):
    from basalama.catalog import ModelCatalog
    from dataclasses import replace
    models = tmp_path / "models"
    store = models / ".registry/ollama"
    manifest = store / "manifests/registry.ollama.ai/library/legacy/latest"
    manifest.parent.mkdir(parents=True)
    digest = "a" * 64
    manifest.write_text(json.dumps({"layers":[{"mediaType":"application/vnd.ollama.image.model",
                                                "digest":"sha256:"+digest}]}))
    blob = store / "blobs" / ("sha256-" + digest)
    blob.parent.mkdir()
    blob.write_bytes(b"fixture")
    c = ModelCatalog(replace(config.resolve_config(), models_dir=models, cache_dir=tmp_path / "cache"))
    monkeypatch.setattr(c, "header", lambda p: {"arch":"gemma4", "layers":4})
    assert c.refresh()["legacy:latest"]["path"] == str(blob)
    moved = models / "named" / "body.gguf"
    moved.parent.mkdir()
    blob.rename(moved)
    (tmp_path / "connection-data").mkdir()
    (tmp_path / "connection-data/model-locations.json").write_text(json.dumps(
        {"locations":[{"old":str(blob),"new":str(moved.relative_to(tmp_path))}]}))
    assert list(c.refresh()) == ["named"]
    assert c.get("legacy:latest")["id"] == "named"


def test_tools_keep_parser_tags():
    s = resident_fixture()
    s._tokenizer.token_bytes.return_value = b"</think><tool_call>"
    s._messages.put("T 11")
    s._messages.put("DONE 1 1 0 0 stop")
    result = list(s.stream_chat([], tool_prompt=("prompt", True, [(0, 2)])))
    assert result[0]["content"] == "</think><tool_call>"
    s._tokenizer.encode.assert_called_once_with("prompt", parse_special=True, plain=[(0, 2)])


def test_rate_waits_only_between_steps(monkeypatch):
    from basalama import manager_native_split as mod
    clock = [0.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(mod.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    observed = []
    for token in mod._paced_tokens(iter([1, 2, 3]), 4, None, 3):
        observed.append(clock[0])
    assert observed == [0, .25, .5] and clock[0] == .5
