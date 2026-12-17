"""Opt-in, one-GPU plain versus two-process greedy decode. Never opens a network socket."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import re
import secrets
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from basalama import native_stage as wire
from basalama.engine_session import _load_basalt_tokenizer, format_chatml_prompt
from basalama.gguf_meta import read_gguf_header
from basalama.manager_native_split import ManagerNativeSplit, NativeSplitSettings
from basalama.reference_loader import open_model_reference
from basalama.stage_worker import prepare


class MemoryPeer:
    """Only replace the socket. Keep the signed frames and real worker/session operations."""
    def __init__(self, adapter, key):
        self.link = wire.WorkerLink(adapter)
        self.key, self.nonce = key, secrets.token_bytes(32)
        self.buffer, self.predictions = bytearray(), []
        self.index = 0

    def settimeout(self, seconds):
        pass

    def sendall(self, data):
        self.buffer.extend(data)

    def recv(self, count):
        chunk = bytes(self.buffer[:count])
        del self.buffer[:count]
        return chunk

    def exchange(self, row, tag):
        wire.signed_send(self, row, self.key, self.nonce, tag, 5)
        return wire.signed_read(self, self.key, self.nonce, tag, 5)

    def call(self, req):
        tag = struct.pack("!Q", self.index)
        self.index += 1
        reply = self.link.handle(self.exchange(req, b"Q" + tag))
        result = self.exchange(reply, b"A" + tag)
        if req["op"] == "step":
            self.predictions.append(result["token"])
        return result

    def close(self):
        assert not self.buffer


def verify(engine, path, cut, cache):
    model = read_gguf_header(path)
    if model["arch"] not in {"gemma4", "qwen35"} or model["structure"] != "dense":
        raise ValueError("Expected one Gemma4 or Qwen35 dense file")
    model.update(path=str(path), id="fixture")
    config = SimpleNamespace(default_engine_exe=engine, cache_dir=cache)
    catalog = SimpleNamespace(refresh=lambda: None, get=lambda name: model if name == "fixture" else None)
    session = SimpleNamespace(reserve_idle_engine=lambda: nullcontext((config, catalog)))
    settings = NativeSplitSettings("fixture", "127.0.0.1", 1, cut, 1024, secrets.token_bytes(32))
    manager = ManagerNativeSplit(session, settings)
    prompt = "List the integers from one to fifty in order."
    text = format_chatml_prompt([{"role": "user", "content": prompt}], think=False, arch=model["arch"])
    tok = _load_basalt_tokenizer(path)
    ids = tok.encode(text, parse_special=True)
    count = 16
    with open_model_reference(model, None, cache / "plain") as ref:
        cmd = [str(engine), "--model", str(ref.manifest_path), "--kv", "fp16", "--max-context", "1024",
               "--spec", "1", "--greedy", "--diag-serial-prompt", "--tokens", ",".join(map(str, ids)),
               "--max-new", str(count)]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, timeout=300)
        plain = [int(v) for v in re.findall(rb"(?m)^T (\d+)", result.stdout)]
        if result.returncode or len(plain) != count:
            raise RuntimeError("plain decode did not complete")
    print("plain complete", len(plain), flush=True)
    with prepare(config, settings, catalog) as worker:
        for repeat in range(2):
            peer = MemoryPeer(worker, settings.key)
            manager._peer = lambda: peer
            result = manager.generate(prompt, count)
            steps = len(peer.predictions)
            generated = peer.predictions[len(ids)-1:]
            print(model["arch"], repeat, worker.native.shape, "steps", steps,
                  "matches", sum(a == b for a, b in zip(generated, plain)), flush=True)
            if (not result["executed_layers"] or result["prompt_tokens"] != len(ids)
                    or generated != plain or result["text"] != tok.decode(plain)):
                raise RuntimeError("manager decode differs from plain")
            if worker.owner is not None or worker.pos or not worker.model_ready():
                raise RuntimeError("worker was not released and reset")
    if worker.native.process.poll() is None or list(cache.rglob("*.basalt")):
        raise RuntimeError("failed cleanup")
    print("PASS: two independent sessions and rear cleanup")


if __name__ == "__main__":
    def offline(event, args):
        if event.startswith("socket."):
            raise RuntimeError("offline only")

    sys.addaudithook(offline)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("cut", type=int)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        verify(args.engine.resolve(strict=True), args.model.resolve(strict=True), args.cut, Path(directory))
