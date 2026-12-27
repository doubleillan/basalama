"""Offline signed transport coverage for DeepSeek Manager and rear worker."""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
from pathlib import Path
import struct
from types import SimpleNamespace as NS

import pytest

from basalama import manager_native_split as manager
from basalama import native_stage as wire
from basalama import stage_model, stage_worker
from basalama import deepseek_stage_weights as weights
from basalama.deepseek_handoff import CACHE_LAYER_CUT, LAYER_CUT, DeepseekHandoff
from serve.models.deepseek41 import EOS


class Buffer:
    def __init__(self):
        self.data = bytearray()

    def settimeout(self, seconds):
        pass

    def recv(self, count):
        value = bytes(self.data[:count])
        del self.data[:count]
        return value

    def recv_into(self, view):
        size = min(len(self.data), len(view))
        view[:size] = self.data[:size]
        del self.data[:size]
        return size

    def sendall(self, data):
        self.data.extend(data)


class InMemoryConnection:
    """Exercise the real Peer, HMAC framing and WorkerLink, without a socket."""
    def __init__(self, link, key, audit):
        self.incoming = Buffer()
        self.outgoing = Buffer()
        self.link, self.key, self.audit = link, key, audit
        self.nonce = bytes([len(audit.connections) + 1]) * 32
        self.index = 0
        self.closed = False
        wire.frame_write(self.incoming, self.nonce, 5)

    def settimeout(self, seconds):
        pass

    def setsockopt(self, *args):
        pass

    def recv(self, count):
        if not self.incoming.data and self.outgoing.data:
            self._reply()
        return self.incoming.recv(count)

    def sendall(self, data):
        self.outgoing.sendall(data)

    def _reply(self):
        frame, self.outgoing = self.outgoing, Buffer()
        tag = struct.pack("!Q", self.index)
        req = wire.signed_read(frame, self.key, self.nonce, b"Q" + tag, 5)
        self.audit.ops.append(req["op"])
        try:
            reply = self.link.handle(req)
        except wire.StageError as exc:
            reply = {"error": str(exc)}
        self.index += 1
        if req["op"] == "step" and self.audit.drop_step_reply:
            # Mutation succeeded, but exactly one reply never reached the front.
            self.audit.drop_step_reply = False
            return
        wire.signed_send(self.incoming, reply, self.key, self.nonce, b"A" + tag, 5)

    def close(self):
        self.closed = True


def digest(payload):
    return hashlib.sha256(hashlib.sha256(payload).digest()).hexdigest()


class StubTokenizer:
    special_tokens = {EOS: 255, "<think>": 254}
    ids = {}

    def __init__(self):
        self.inputs = []

    def encode(self, text, *, parse_special=False, plain=None):
        self.inputs.append((text, parse_special, plain))
        return [2, 5]

    def token_bytes(self, token):
        return str(token).encode("ascii")

    def decode(self, tokens):
        return "/".join(map(str, tokens))


@pytest.fixture
def rig(tmp_path, monkeypatch, request):
    cut = getattr(request, "param", LAYER_CUT)
    handoff = DeepseekHandoff(0, 1, 1024, cut)
    def forbidden(*args, **kwargs):
        pytest.fail("The harness must never open a socket or start a process")

    monkeypatch.setattr(wire.socket, "socket", forbidden)
    monkeypatch.setattr(wire.subprocess, "Popen", forbidden)
    records = NS(ops=[], connections=[], stages=[], refreshes=[], reserves=[],
                 manifests=[], closes=[], drop_step_reply=False, fail_step=False, fail_reset=False)
    key = "123456789abcdefghijklmnopqrstuvwxyz"
    front, rear, stray = (tmp_path / name for name in ("front", "rear", "other"))
    for path in (front, rear, stray):
        path.mkdir()
    front_src, rear_src, wrong_src = front / "layers-00-30.gguf", rear / "layers-20-39.gguf", stray / "layers-00-19.gguf"
    for path, content in ((front_src, b"front"), (rear_src, b"rear"), (wrong_src, b"other revision")):
        path.write_bytes(content)

    def rank(path, layer):
        # One sample rank entry with global 40x384 addressing, not remapped IDs.
        slots = 40 * 384
        ranks = [-1] * slots
        ranks[layer * 384] = 0
        path.write_bytes(struct.pack("<5I2H", 1, 40, 384, slots, 1, layer, 0) +
                         struct.pack(f"<{slots}i", *ranks))
        return path

    front_rank = rank(front / "unrelated-words.prof", 0)
    rear_rank = rank(rear / "selected.prof", 20)
    settings = manager.NativeSplitSettings.parse(
        {"host": "192.168.10.7", "port": 19549, "model": "DeepSeek-1214",
         "cut": cut, "context": 1024, "resident_budget_gib": 12.0,
         "stage_pair": [digest(b"front"), digest(b"rear")]}, key)
    rear_settings = replace(settings, resident_budget_gib=8.0, expert_profile=rear_rank)
    bin_path = tmp_path / "not-an-executable.exe"
    bin_path.touch()
    config = NS(cache_dir=tmp_path / "cache", default_engine_exe=bin_path)
    item = dict(arch="deepseek41", layers=40, embedding_length=5120,
                expert_count=384, context_length=4096, path=str(wrong_src))
    front_item = dict(item, stage_members=[{"path": str(wrong_src), "stage": [0, 20]},
                                          {"path": str(front_src), "stage": [0, 31]},
                                          {"path": str(rear_src), "stage": [20, 40]}])
    rear_item = dict(item, path=str(rear_src), stage=[20, 40])

    def catalog(label, model):
        def refresh():
            records.refreshes.append(label)
        return NS(refresh=refresh, get=lambda model_id: model if model_id == settings.model else None)

    @contextmanager
    def reserve(*, require_unloaded=True):
        records.reserves.append(require_unloaded)
        yield config, catalog("front", front_item)

    def fake_plan(path, role, *, cut):
        path = Path(path)
        assert role == ("rear" if path == rear_src else "front")
        assert cut == settings.cut
        return NS(shards=[(path, path.stat().st_size)])

    @contextmanager
    def manifest(model, cache, rear, *, spec):
        path = Path(model["path"])
        assert spec.width == handoff.payload_bytes
        assert path == (rear_src if rear else front_src)
        records.manifests.append((path, rear))
        yield cache / "private-reference.basalt"

    class Native:
        timeout = 120

        def __init__(self, command, stage, timeout):
            self.command, self.stage, self.pos = command, stage, 0
            self.shape = dict(lo=0 if stage == 1 else cut, hi=cut if stage == 1 else 40,
                              width=handoff.payload_bytes, context=1024)
            self.broken, self.closed = False, False
            self.steps, self.reset_calls = [], 0
            self.process = NS(poll=lambda: 0 if self.closed else None)
            records.stages.append(self)

        def step(self, pos, token, hidden="-"):
            assert pos == self.pos
            self.pos += 1
            self.steps.append((pos, token))
            marker = token.to_bytes(4, "little")
            payload = handoff.encode(marker + b"\0" * (handoff.residual_bytes - 4),
                                     b"\x3f" * handoff.previous_mix_bytes,
                                     cache=bytes([pos % 256]) * handoff.cache_bytes)
            if self.stage == 1:
                assert hidden == "-"
                return payload.hex()
            assert bytes.fromhex(hidden) == payload
            if records.fail_step:
                raise wire.StageError("fixture native failure")
            return token + 1

        def close(self):
            self.closed = True
            records.closes.append(self.stage)

        def reset(self):
            self.reset_calls += 1
            if records.fail_reset:
                raise wire.StageError("fixture reset failure")
            self.pos = 0

    link = wire.WorkerLink()

    def connect(address, timeout):
        assert address == ("192.168.10.7", 19549)
        sock = InMemoryConnection(records.link, settings.key, records)
        records.connections.append(sock)
        return sock

    tok = StubTokenizer()

    def load_tokenizer(path):
        assert path == front_src
        return tok

    monkeypatch.setattr(wire.socket, "create_connection", connect)
    monkeypatch.setattr(weights, "plan_deepseek1214_stage_weights", fake_plan)
    monkeypatch.setattr(stage_model, "deepseek_manifest", manifest)
    monkeypatch.setattr(manager, "NativeStage", Native)
    monkeypatch.setattr(stage_worker, "NativeStage", Native)
    monkeypatch.setattr(manager, "_load_basalt_tokenizer", load_tokenizer)
    records.front = manager.ManagerNativeSplit(
        NS(reserve_idle_engine=reserve, catalog=catalog("front", front_item)), settings)
    records.rear_catalog = catalog("rear", rear_item)
    records.config = config
    records.rear = lambda: stage_worker.prepare(config, rear_settings, catalog("rear", rear_item))
    records.settings = settings
    records.handoff = handoff
    records.link, records.tokenizer = link, tok
    records.front_src, records.rear_src = front_src, rear_src
    records.front_rank, records.rear_rank = front_rank, rear_rank
    return records


@pytest.mark.parametrize("rig", [LAYER_CUT, CACHE_LAYER_CUT], indirect=True)
def test_deepseek_common_manager_signed_split(rig):
    link, front = rig.link, rig.front
    connected = front.connect()
    assert connected["authenticated"] and connected["compatible"]
    assert connected["status"] == "model_not_ready"
    assert connected["executed_layers"] is False
    with pytest.raises(wire.StageError, match="모델 미준비"):
        front.check()
    assert rig.refreshes == [] and rig.stages == []

    with rig.rear() as adapter:
        link.adapter = adapter
        assert rig.stages[0].stage == 2
        assert adapter.identity["width"] == rig.handoff.payload_bytes
        checked = front.check()
        assert checked["front"] == [0, rig.settings.cut] and checked["rear"] == [rig.settings.cut, 40]
        assert checked["executed_layers"] is False and adapter.owner is None
        assert checked["capabilities"]["decode"] == "greedy"
        assert not any(value for name, value in checked["capabilities"].items() if name != "decode")
        rig.drop_step_reply = True
        result = front.generate("Please print the literal <think>.", 3)
        assert result["text"] == "6/7/8" and result["executed_layers"] is True
        assert result["executed_steps"] == 4 and result["prompt_tokens"] == 2
        assert len(rig.stages[0].steps) == 4 and rig.ops.count("step") == 5
        assert adapter.owner is None and adapter.pos == 0
        assert rig.stages[0].reset_calls == rig.stages[1].reset_calls == 1
        assert rig.closes == [1]
        assert rig.reserves == [False, True]
        assert rig.manifests == [(rig.rear_src, True), (rig.front_src, False)]
        for st, rank_path, budget in zip(rig.stages, (rig.rear_rank, rig.front_rank), (8.0, 12.0)):
            command = st.command
            assert command[command.index("--expert-profile") + 1] == str(rank_path)
            assert command[command.index("--resident-budget-gib") + 1] == str(budget)
            assert command[command.index("--network-stage") + 1] == str(st.stage)
        prompt, special, plain = rig.tokenizer.inputs[0]
        assert special and prompt.endswith("</think>")
        assert any(prompt[lo:hi] == "<think>" for lo, hi in plain)
    assert rig.closes == [1, 2]
    assert all(s.closed for s in rig.connections)


@pytest.mark.parametrize("rig", [24], indirect=True)
def test_saved_deepseek_split_uses_negotiated_batch_prefill(rig, monkeypatch):
    native = manager.NativeStage
    monkeypatch.setattr(native, "batch_prefill", 32, raising=False)
    monkeypatch.setattr(native, "batch_bytes", True, raising=False)
    monkeypatch.setattr(rig.tokenizer, "encode", lambda *args, **kwargs: list(range(67)))
    batches = {1: [], 2: []}

    def batch(self, seg, pos, tokens, hidden="-", *, emits_token=False):
        assert pos == self.pos and seg == 0
        payload = b"".join(bytes([t]) * self.shape["width"] for t in tokens)
        self.pos += len(tokens)
        batches[self.stage].append((pos, len(tokens)))
        if self.stage == 1:
            assert hidden == "-" and not emits_token
            return payload
        assert hidden == payload and emits_token
        return "-"

    monkeypatch.setattr(native, "batch_prefill_segment", batch, raising=False)
    with rig.rear() as adapter:
        rig.link.adapter = adapter
        result = rig.front.generate("Batch prompt", 3)
        assert result["capabilities"]["batch_prefill"] == 32
        assert batches[1] == batches[2] == [(0, 22), (22, 22), (44, 22)]
        assert rig.ops.count("batch_prefill") == 3 and rig.ops.count("step") == 3
        assert result["executed_steps"] == 69 and result["prompt_tokens"] == 67
        assert result["text"] == "67/68/69" and adapter.owner is None


def test_wrong_local_or_peer_identity_never_starts_front(rig):
    with rig.rear() as adapter:
        rig.link.adapter = adapter
        rig.front.settings = replace(rig.settings, stage_pair=("0"*64, rig.settings.stage_pair[1]))
        with pytest.raises(stage_model.StageSourceMismatch):
            rig.front.generate("text", 3)
        rig.front.settings = rig.settings
        adapter.identity["width"] += 4
        with pytest.raises(wire.StageError, match="일치하지 않습니다"):
            rig.front.generate("text", 3)
        assert len(rig.stages) == 1
        assert adapter.owner is None and "step" not in rig.ops


def test_split_failure_preserves_original_and_does_not_report_success(rig):
    with rig.rear() as adapter:
        rig.link.adapter = adapter
        rig.fail_step = rig.fail_reset = True
        with pytest.raises(wire.StageError, match="native step failed"):
            rig.front.generate("text", 3)
        assert rig.closes == [1] and adapter.recovery_failed
        state = rig.front.connect()
        assert state["status"] == "model_not_ready"
        assert not state["executed_layers"]


def test_bad_acknowledgements_not_accepted(rig):
    original = rig.link.handle

    def invalid_open(req):
        response = original(req)
        return {"opened": 1} if req["op"] == "open" else response

    with rig.rear() as adapter:
        rig.link.adapter = adapter
        rig.link.handle = invalid_open
        with pytest.raises(wire.StageError, match="invalid worker open reply"):
            rig.front.generate("text", 1)
        assert adapter.owner is None
        assert not any(stage.steps for stage in rig.stages)


@pytest.mark.parametrize("rig", [LAYER_CUT, CACHE_LAYER_CUT], indirect=True)
def test_pinned_preset_chat(rig):
    from basalama import preset_chat
    s = rig.settings
    with rig.front.session.reserve_idle_engine() as (_, catalog):
        preset = dict(id="ds", model_id=s.model, context=s.context, spec_mode="off", think=False,
                      layout_rows=[dict(pc=pc, model=s.model, start=lo, end=hi, memory="gpu", gpu=0)
                                   for pc, lo, hi in (("local", 0, s.cut), ("rear", s.cut, 40))])
        app = NS(catalog=catalog, native_split=rig.front, presets=NS(list_presets=lambda: [preset]),
                 cluster=NS(list_nodes=lambda: [dict(id="rear", url="http://192.168.10.7:19542")]))
        data = dict(model="saved-preset/ds", messages=[dict(role="user", content="hello")],
                    options={"num_predict": 3})
        with rig.rear() as adapter:
            rig.link.adapter = adapter
            events = list(preset_chat.stream(app, data))
            assert events[-1]["done"] and events[-1]["eval_count"] > 0
            assert adapter.owner is None
        rig.front.settings = replace(s, stage_pair=None)
        with pytest.raises(preset_chat.PresetError, match="stage_pair"):
            list(preset_chat.stream(app, data))


@pytest.mark.parametrize("rig", [1, 2, 3, 8, 11, 14, 16, 20, 23, 24, 25, 29, 31, 32, 36, 39], indirect=True)
def test_dynamic_preset_attests_both_catalog_sources_and_launches_signed_pair(rig, monkeypatch):
    from contextlib import ExitStack
    from basalama import managed_worker, preset_chat, stage_link

    s = rig.settings
    base = replace(s, model=None, stage_pair=None, cut=0, context=0)
    front_catalog, rear_catalog = rig.front.session.catalog, rig.rear_catalog
    front_item = front_catalog.get(s.model)
    front_item["stage_members"] = [dict(path=str(rig.front_src), stage=[0, s.cut])]
    rear_catalog.get(s.model)["stage"] = [s.cut, 40]
    worker = managed_worker.ManagedWorker(NS(catalog=rear_catalog), base, (), False, True)
    rig.link = worker.link
    rig.front.settings = base
    app = NS(catalog=front_catalog, native_split=rig.front,
             cluster=NS(list_nodes=lambda: [dict(id="rear", url="http://192.168.10.7:19542")]))
    monkeypatch.setattr(stage_link, "choose_reachable_host", lambda host, fb, port: host)
    preset = dict(id="auto", model_id=s.model, context=1024, spec_mode="off", think=False,
                  layout_rows=[dict(pc=pc, model=s.model, start=lo, end=hi, memory="gpu", gpu=0)
                               for pc, lo, hi in (("local", 0, s.cut), ("rear", s.cut, 40))])
    plan = preset_chat.layout(app, preset)
    runtime = preset_chat.runtime(app, plan)
    assert runtime.settings.auto_stage_pair and runtime.settings.stage_pair is None
    with ExitStack() as stack:
        def launch(target):
            assert target.stage_pair == s.stage_pair and target.auto_stage_pair
            adapter = stack.enter_context(stage_worker.prepare(rig.config, target, rear_catalog))
            worker.link.replace(adapter)
            worker.phase = "ready"
        monkeypatch.setattr(worker, "_schedule", launch)
        events = list(runtime.stream_chat([dict(role="user", content="hello")], 3,
                                          think=False, plan=plan, keep_resident=False))
        assert events[-1]["done"] and events[-1]["eval_count"] == 3
        assert rig.ops.count("deepseek_pin") == 1 and rig.ops.count("prepare") == 1
        assert worker.link.adapter.owner is None and rig.front.settings.stage_pair is None
        assert all(sock.closed for sock in rig.connections)


def test_dynamic_stage_refuses_unverified_or_replaced_sources(rig):
    from basalama import managed_worker
    s = rig.settings
    base = replace(s, model=None, stage_pair=None, cut=0, context=0)
    sess = NS(catalog=rig.rear_catalog)
    pin = dict(op="deepseek_pin", model=s.model, cut=s.cut)
    request = dict(op="prepare", model=s.model, cut=s.cut, context=s.context, stage_pair=list(s.stage_pair))
    for settings, allowed in ((s, True), (base, False)):
        worker = managed_worker.ManagedWorker(sess, settings, (), False, allowed)
        with pytest.raises(wire.StageError):
            worker.link.handle(pin)
        with pytest.raises(wire.StageError):
            worker.link.handle(request)
    worker = managed_worker.ManagedWorker(sess, base, (), False, True)
    with pytest.raises(wire.StageError):
        worker.link.handle(request)
    for invalid in (dict(pin, path="file"), dict(pin, cut=0), dict(pin, cut=True), dict(pin, cut=40)):
        with pytest.raises(wire.StageError):
            worker.link.handle(invalid)
    assert "error" in worker.link.handle(dict(pin, model="unknown"))
    assert worker.link.handle(pin) == {"pin": s.stage_pair[1]}
    for invalid in (dict(request, stage_pair=["x", s.stage_pair[1]]),
                    dict(request, stage_pair=["0"*64, "0"*64]), dict(request, cut=21),
                    dict(request, kv_cache="fp8"), dict(request, segments=[[20, 40]])):
        with pytest.raises(wire.StageError):
            worker.link.handle(invalid)
    rig.rear_src.write_bytes(b"remote replaced")
    with pytest.raises(stage_model.StageSourceMismatch):
        manager.ManagerNativeSplit(None, replace(s, auto_stage_pair=True))._model(sess.catalog, rear=True)
    with pytest.raises(ValueError, match="stage_pair"):
        manager.deepseek_pin(rig.front.session.catalog, s.model, s.cut, rear=False)
    assert not rig.stages
