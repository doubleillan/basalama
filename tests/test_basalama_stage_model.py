from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import stage_model
from basalama.manager_native_split import ManagerNativeSplit, NativeSplitSettings, _stage_candidates
from basalama.native_stage import StageError


def settings(cut):
    return NativeSplitSettings("fixture", "192.168.1.20", 19549, cut, 1024, b"x"*32)


@pytest.mark.parametrize("arch,layers,cut,width", [("gemma4",48,24,15360), ("qwen35",32,16,8192)])
def test_source_and_layout(monkeypatch, tmp_path, arch, layers, cut, width):
    from basalama.reference_loader import _ensure_basalt_tools_on_path
    _ensure_basalt_tools_on_path()
    import model_sections
    monkeypatch.setattr(model_sections, "GGUFFile", lambda p: SimpleNamespace(
        metadata={"general.architecture": arch}, tensors=[]))
    path = tmp_path / "fixture"
    path.write_bytes(b"source A")
    model = dict(arch=arch, layers=layers, structure="dense", path=path,
                 embedding_length=3840 if arch=="gemma4" else 4096)
    s = settings(cut)
    front = stage_model.contract(model, s)
    assert front == stage_model.contract(model, s, True)
    assert front.width == width
    assert front.identity != stage_model.contract(model, settings(cut+1)).identity
    path.write_bytes(b"source B")
    assert front.identity != stage_model.contract(model, s).identity
    peer = Mock()
    peer.call.return_value = dict(protocol=1, model=front.identity, layers=layers, cut=cut, lo=cut, hi=layers,
                                  context=1024, width=width+1)
    with pytest.raises(StageError):
        ManagerNativeSplit(None, s)._describe(peer,layers,front.identity,spec=front)
    peer.call.assert_called_once_with({"op":"describe"})
    with pytest.raises(ValueError):
        stage_model.contract(dict(model, structure="moe", expert_count=128), s)


@pytest.mark.parametrize("catalog_bounds", [None, [0, 40]])
def test_deepseek_pinned_pair(monkeypatch, tmp_path, catalog_bounds):
    from dataclasses import replace
    from basalama import deepseek_stage_weights as plans
    paths = [tmp_path / role for role in ("front","rear")]
    for path in paths:
        path.write_bytes(path.name.encode())
    pair = tuple(stage_model._digest([p]) for p in paths)
    planner = Mock(side_effect=lambda path, role, *, cut: SimpleNamespace(shards=[(path,path.stat().st_size)]))
    monkeypatch.setattr(plans, "plan_deepseek1214_stage_weights", planner)
    model = dict(arch="deepseek41", layers=40, embedding_length=5120, path=paths[0])
    if catalog_bounds is not None:
        model["stage"] = catalog_bounds
    s = replace(settings(20), stage_pair=pair)
    a = stage_model.contract(model,s)
    assert a.width == 82016
    assert a == stage_model.contract(dict(model,path=paths[1]),s,True)
    with pytest.raises(ValueError):
        stage_model.contract(model,s,True)
    with pytest.raises(ValueError):
        stage_model.contract(model,replace(s,cut=19))
    s31 = replace(s, cut=31)
    b = stage_model.contract(model, s31)
    assert b.width == 93540 and b.identity != a.identity
    assert b == stage_model.contract(dict(model, path=paths[1]), s31, True)
    assert b.deepseek_source.cut == 31
    assert [call.kwargs for call in planner.call_args_list][-2:] == [{"cut": 31}, {"cut": 31}]


def test_flags_are_architecture_scoped():
    args = (Path("engine"), Path("reference"), settings(24), True, 16)
    assert "--network-stage" in stage_model.command(*args)
    assert "--adapt-every" not in stage_model.command(*args)
    assert stage_model.command(*args,legacy=True)[-4:] == ["--exp","network-stage=2","--exp","network-cut=24"]


def test_deepseek_stage_candidates_match_requested_cut_and_prefer_exact_extent():
    members = [{"path": "cut20-front", "stage": [0, 20]}, {"path": "cut31-front", "stage": [0, 31]},
               {"path": "cut20-rear", "stage": [20, 40]}, {"path": "cut31-rear", "stage": [31, 40]}]
    assert _stage_candidates(members, False, 31) == ["cut31-front"]
    assert _stage_candidates(members, True, 31) == ["cut31-rear", "cut20-rear"]
    assert _stage_candidates(members, False, 20) == ["cut20-front", "cut31-front"]
    assert _stage_candidates(members, True, 20) == ["cut20-rear"]


@pytest.mark.parametrize("lo,hi", [(0,20), (20,40)])
def test_local_deepseek_catalog_bounds(tmp_path, lo, hi):
    import struct
    from basalama.gguf_meta import read_gguf_header

    def string(text):
        return struct.pack("<Q", len(text)) + text.encode()

    path = tmp_path / "stage.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 3)
                     + string("general.architecture") + struct.pack("<I", 8) + string("deepseek41")
                     + string("basalama.stage.first_layer") + struct.pack("<II", 4, lo)
                     + string("basalama.stage.last_layer") + struct.pack("<II", 4, hi-1))
    assert read_gguf_header(path)["stage"] == [lo, hi]


def test_deepseek_v3_pre_tokenizer():
    from tools.tokenizer import Tokenizer
    tokenizer = Tokenizer([], [], pre="deepseek-v3")
    assert tokenizer._split("abc12345") == ["abc", "123", "45"]


@pytest.mark.parametrize("rear", [False, True])
def test_deepseek_private_manifest(monkeypatch, tmp_path, rear):
    import json
    from basalama import deepseek_stage_weights as plans
    from tools.model_file import ModelFile

    role = "rear" if rear else "front"
    source = (tmp_path / "local.gguf").resolve()
    source.write_bytes(b"x")
    plan = SimpleNamespace(shards=[(source, 1)], native_descriptor=lambda: {"role": role},
                           engram=None if rear else SimpleNamespace(token_map=range(129280)))
    planner = Mock(return_value=plan)
    monkeypatch.setattr(plans, "plan_deepseek1214_stage_weights", planner)
    with stage_model.deepseek_manifest(dict(path=source, context_length=4096), tmp_path, rear) as path:
        planner.assert_called_once_with(source, role, cut=20)
        file = ModelFile(str(path))
        assert json.loads(file.read("meta"))["stage_source"] == str(source)
        assert json.loads(file.read("stage.recipe")) == {"role": role}
        assert ("stage.token_map" in file.names()) == (not rear)
        if not rear:
            assert len(file.read("stage.token_map")) == 129280 * 4
    assert not path.exists()


def test_verified_deepseek_manifest_reuses_source_and_rejects_replacement(monkeypatch, tmp_path):
    from dataclasses import replace
    import hashlib

    from basalama import deepseek_stage_weights as plans

    source = (tmp_path / "local.gguf").resolve()
    source.write_bytes(b"A")
    plan = SimpleNamespace(shards=[(source,1)], native_descriptor=lambda: {"role":"rear"}, engram=None)
    planner = Mock(return_value=plan)
    monkeypatch.setattr(plans, "plan_deepseek1214_stage_weights", planner)
    pin = hashlib.sha256(hashlib.sha256(b"A").digest()).hexdigest()
    s = replace(settings(20),stage_pair=("0"*64,pin))
    model = dict(path=source, context_length=4096, arch="deepseek41", layers=40, embedding_length=5120, stage=[20, 40])
    spec = stage_model.contract(model,s,True)
    cache = tmp_path / "cache"
    with stage_model.deepseek_manifest(model,cache,True,spec=spec) as manifest:
        assert manifest.is_file()
    planner.assert_called_once_with(source, "rear", cut=20)
    assert not manifest.exists()
    newer = tmp_path / "replaced.gguf"
    newer.write_bytes(b"B")
    newer.replace(source)
    with pytest.raises(ValueError, match="changed during preparation"):
        with stage_model.deepseek_manifest(model,cache,True,spec=spec):
            pytest.fail("replacement used after pinning")
    assert not list(cache.iterdir())

    with pytest.raises(stage_model.StageSourceMismatch):
        stage_model.contract(model,s,True)



@pytest.mark.parametrize("arch,extra,tensors,cut,error", [
    ("qwen35", {}, ["blk.31.nextn.eh_proj.weight"], 31, "Invalid network cut"),
    ("gemma4", {"split.count": 2}, [], 16, "GGUF"),
])
def test_impossible_dense_split_is_rejected_before_full_weight_read(
        monkeypatch, arch, extra, tensors, cut, error):
    from basalama.reference_loader import _ensure_basalt_tools_on_path
    _ensure_basalt_tools_on_path()
    import model_sections

    header = Mock(return_value=SimpleNamespace(
        metadata={"general.architecture": arch, **extra},
        tensors=[SimpleNamespace(name=name) for name in tensors],
    ))
    monkeypatch.setattr(model_sections, "GGUFFile", header)
    digest = Mock(side_effect=AssertionError("Invalid selection must not read weight bytes"))
    monkeypatch.setattr(stage_model, "_digest", digest)
    model = dict(arch=arch, layers=32, structure="dense", path="fixture",
                 embedding_length=4096)
    with pytest.raises(ValueError, match=error):
        stage_model.contract(model, settings(cut), rear=True)
    header.assert_called_once()
    digest.assert_not_called()
