from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import stage_model
from basalama.manager_native_split import ManagerNativeSplit, NativeSplitSettings
from basalama.native_stage import StageError, validate_peer_description

ROW = {"model": "test-gemma", "host": "192.168.1.20", "port": 19549,
       "cut": 24, "context": 1024}


def config(**updates):
    return NativeSplitSettings.parse(dict(ROW, **updates), "key" * 12)


def test_parse_strict_and_legacy_defaults():
    assert config().kv_cache == "fp16"
    assert config(kv_cache="fp16").kv_cache == "fp16"
    assert config(kv_cache="fp8").kv_cache == "fp8"
    for bad in ("FP8", "", None, True, 8, {"mode": "fp8"}):
        with pytest.raises(ValueError, match="kv_cache"):
            config(kv_cache=bad)
    with pytest.raises(ValueError):
        NativeSplitSettings.parse({"host": ROW["host"], "port": ROW["port"], "kv_cache": "fp8"}, "key"*12)


@pytest.mark.parametrize("details", [
    {"arch": "qwen4exp", "structure": "moe"},
    {"arch": "qwen35", "structure": "dense"},
    {"arch": "deepseek41", "structure": "moe"},
    {"arch": "gemma4", "structure": "moe", "expert_count": 32},
    {"arch": "gemma4", "structure": "dense", "stage_members": ["unsupported"]}
])
def test_unsupported_mode_fails_before_any_model_file_work(details):
    catalog = Mock()
    catalog.get.return_value = details
    with pytest.raises(ValueError):
        ManagerNativeSplit(None, config(kv_cache="fp8"))._model(catalog)


def test_gemma_dense_contract_handoff_and_legacy_compatible(monkeypatch, tmp_path):
    from basalama.reference_loader import _ensure_basalt_tools_on_path
    _ensure_basalt_tools_on_path()
    import model_sections
    monkeypatch.setattr(model_sections, "GGUFFile", lambda p: SimpleNamespace(
        metadata={"general.architecture": "gemma4"}, tensors=[]))

    weights = tmp_path / "tiny_fixture"
    weights.write_bytes(b"synthetic data only")
    model = dict(arch="gemma4", layers=48, structure="dense", path=weights, embedding_length=3840)
    s = config(kv_cache="fp8")
    fp16 = stage_model.contract(model, config())
    fp8 = stage_model.contract(model, s)
    assert fp8 == stage_model.contract(model, s, rear=True)
    assert fp8.width == fp16.width == 15360
    old_data = ["gemma4", stage_model._digest([weights]), 48, 24, "residual-f32le", 15360, "kv-fp16"]
    assert fp16.identity == hashlib.sha256(json.dumps(old_data, separators=(",", ":")).encode()).hexdigest()
    assert fp8.identity != fp16.identity
    old_rear = dict(protocol=1, model=fp16.identity, layers=48, cut=24, lo=24, hi=48, context=1024, width=15360)
    with pytest.raises(StageError):
        validate_peer_description(old_rear, model=fp8.identity, layers=48, cut=24, context=1024, width=15360)
    validate_peer_description(dict(old_rear, model=fp8.identity), model=fp8.identity,
                              layers=48, cut=24, context=1024, width=15360)
    for rear in (False, True):
        cmd = stage_model.command(Path("engine"), Path("reference"), s, rear, 16)
        assert cmd[cmd.index("--kv")+1] == "fp8"
        assert cmd[cmd.index("--network-stage")+1] == ("2" if rear else "1")
    cmd_q4 = stage_model.command(Path("engine"), Path("reference"), config(kv_cache="q4_0"), True, 16, legacy=True)
    assert cmd_q4[cmd_q4.index("--kv") + 1] == "q4_0"


@pytest.mark.parametrize("mode", ["fp16", "fp8"])
def test_prepare_declares_only_nonlegacy_mode(monkeypatch, mode):
    described = {"protocol": 1}
    peer = Mock()
    peer.call.side_effect = [{"error": "model not ready"}, {"status": "ready"}, described]
    split = ManagerNativeSplit(None, replace(config(kv_cache=mode), allow_prepare=True))
    monkeypatch.setattr(split, "_peer", lambda: peer)
    with ExitStack() as resources:
        assert split._preflight(resources, prepare_worker=True)[1] == described
    request = {"op": "prepare", "model": ROW["model"], "cut": ROW["cut"], "context": ROW["context"]}
    if mode == "fp8":
        request["kv_cache"] = mode
    assert peer.call.call_args_list[1].args == (request,)

def test_saved_preset_kv_matches_the_explicit_local_configuration():
    from basalama import preset_chat

    model = SimpleNamespace(catalog=SimpleNamespace(get=lambda _: {
        "arch": "gemma4", "structure": "dense", "layers": 48,
    }))
    mid = ROW["model"]
    preset = {"model_id": mid, "kv": "fp8", "context": ROW["context"], "spec_mode": "off",
              "layout_rows": [
                  dict(pc="local", model=mid, start=0, end=24, gpu=0, memory="gpu"),
                  dict(pc="rear", model=mid, start=24, end=48, gpu=0, memory="gpu"),
              ]}
    model.cluster = SimpleNamespace(list_nodes=lambda: [{"id": "rear", "url": "http://192.168.1.20:19542"}])
    model.native_split = ManagerNativeSplit(None, config())
    plan = preset_chat.layout(model, preset)
    assert plan.kv_cache == "fp8"
    with pytest.raises(preset_chat.PresetError, match="FP8.*FP16"):
        preset_chat.runtime(model, plan)

    model.native_split = ManagerNativeSplit(None, config(kv_cache="fp8"))
    assert preset_chat.runtime(model, plan) is model.native_split
    old_plan = preset_chat.layout(model, dict(preset, kv="fp16"))
    with pytest.raises(preset_chat.PresetError, match="FP16.*FP8"):
        preset_chat.runtime(model, old_plan)

    model.catalog = SimpleNamespace(get=lambda _: {"arch": "qwen4exp", "layers": 48})
    with pytest.raises(preset_chat.PresetError, match="Dense Gemma 4"):
        preset_chat.layout(model, preset)
