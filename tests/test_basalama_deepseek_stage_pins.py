"""Metadata snapshots and complete-content stage pins on small local files."""
import hashlib
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from basalama import deepseek_stage_pins as pins
from basalama import deepseek_stage_weights as plans


def sha(data):
    return hashlib.sha256(data).digest()


def test_multi_shard_pin_respects_order_and_is_not_rehashed(monkeypatch, tmp_path):
    source, shard = ((tmp_path / name).resolve() for name in ("first.gguf", "second.gguf"))
    source.write_bytes(b"hello")
    shard.write_bytes(b"world")
    plan = SimpleNamespace(shards=[(source, 5), (shard, 5)])
    monkeypatch.setattr(plans, "plan_deepseek1214_stage_weights", Mock(return_value=plan))
    stream_hash = Mock(wraps=hashlib.file_digest)
    monkeypatch.setattr(hashlib, "file_digest", stream_hash)

    expected = sha(sha(b"hello") + sha(b"world")).hex()
    assert pins.bind_stage_source(source, "front").pin() == expected
    assert pins.bind_stage_source(source, "front").pin() == expected
    assert stream_hash.call_count == 2

    snap = pins.bind_stage_source(source, "front")
    prev = shard.stat()
    shard.write_bytes(b"other")  # Same length; ordinary on-disk update invalidates.
    os.utime(shard, ns=(prev.st_atime_ns, prev.st_mtime_ns + 3_000_000_000))
    with pytest.raises(ValueError, match="changed during preparation"):
        snap.pin()
    assert pins.bind_stage_source(source, "front").pin() == sha(sha(b"hello") + sha(b"other")).hex()
    assert stream_hash.call_count == 4


def test_change_between_header_plan_and_stamp_is_rejected(monkeypatch, tmp_path):
    source = (tmp_path / "model.gguf").resolve()
    source.write_bytes(b"a")

    def change(path, role, *, cut):
        before = path.stat()
        path.write_bytes(b"b")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 3_000_000_000))
        return SimpleNamespace(shards=[(path, 1)])

    monkeypatch.setattr(plans, "plan_deepseek1214_stage_weights", change)
    with pytest.raises(ValueError, match="changed while reading its header"):
        pins.bind_stage_source(source, "rear")
