"""Authenticated, position-checked split decoding for native Basalt processes.

Frames are length-prefixed and authenticated, not encrypted; use a private LAN
or tunnel. Worker sessions own all KV state until released or administratively
restarted. This is sequential greedy decoding, not speculative decoding.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import os
import queue
import secrets
import socket
import socketserver
import struct
import subprocess
import threading
import time
from pathlib import Path

MAX_FRAME = 2 * 1024 * 1024
MAX_ROW = 512 * 1024
MAX_TOKEN = 2**31 - 1


class StageError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise StageError(message)


def exact_int(value, low, high):
    require(type(value) is int and low <= value <= high, "invalid integer")
    return value


class NativeStage:
    def __init__(self, command, stage, timeout=120):
        require(stage in (1, 2), "invalid stage")
        self.stage = stage
        self.timeout = timeout
        self.broken = False
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.lines = queue.Queue(maxsize=64)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            fields = self._expect("STAGE_READY").split()
            require(len(fields) == 6 and fields[1] == "1", "native protocol mismatch")
            lo, hi, width, context = map(int, fields[2:])
            require(0 <= lo < hi and 0 < width <= MAX_ROW and context > 0, "invalid native shape")
            self.shape = dict(lo=lo, hi=hi, width=width, context=context)
        except BaseException:
            self.close()
            raise

    def _read(self):
        # Pipe reads happen off the request thread so startup and each command
        # have a deadline even if the child stalls halfway through a line.
        try:
            while True:
                raw = self.process.stdout.readline(2 * MAX_ROW + 128)
                if not raw or not raw.endswith(b"\n"):
                    break
                if raw.startswith(b"STAGE_"):
                    self.lines.put(raw.decode("ascii").strip())
        except (OSError, UnicodeError):
            pass
        self.lines.put(None)

    def _expect(self, name):
        try:
            line = self.lines.get(timeout=self.timeout)
        except queue.Empty as exc:
            raise StageError("native stage timed out") from exc
        require(line is not None, "native stage exited")
        require(line.split(" ", 1)[0] == name, line[:256])
        return line

    def _call(self, command, reply):
        require(not self.broken, "native stage requires restart")
        try:
            # Keep pipe writes bounded too: a stalled worker may stop reading.
            done = queue.Queue(maxsize=1)
            def write():
                try:
                    self.process.stdin.write(command.encode("ascii") + b"\n")
                    self.process.stdin.flush()
                    done.put(None)
                except (OSError, ValueError) as exc:
                    done.put(exc)
            threading.Thread(target=write, daemon=True).start()
            failure = done.get(timeout=self.timeout)
            if failure:
                raise failure
            return self._expect(reply)
        except (StageError, OSError, ValueError, queue.Empty) as exc:
            self.broken = True
            try:
                self.process.kill()
            except OSError:
                pass
            raise StageError("native stage failed: " + str(exc)) from exc

    def step(self, pos, token, hidden="-"):
        kind = "STAGE_HAND" if self.stage == 1 else "STAGE_TOKEN"
        try:
            fields = self._call(f"STEP {pos} {token} {hidden}", kind).split()
            require(len(fields) == 3 and int(fields[1]) == pos, "native position mismatch")
            if self.stage == 1:
                return valid_hidden(fields[2], self.shape["width"])
            return exact_int(int(fields[2]), 0, MAX_TOKEN)
        except (ValueError, StageError):
            self.broken = True
            raise

    def reset(self):
        require(self._call("RESET", "STAGE_RESET") == "STAGE_RESET", "invalid reset reply")

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait(timeout=5)
        self.process.stdin.close()
        self.process.stdout.close()
        self.reader.join(timeout=1)


def valid_hidden(value, width):
    require(isinstance(value, str) and len(value) == width * 2, "hidden-state size mismatch")
    require(all(c in "0123456789abcdefABCDEF" for c in value), "invalid hidden-state encoding")
    return value


def frame_read(sock, limit, timeout):
    end = time.monotonic() + timeout

    def take(n):
        data = bytearray()
        while len(data) < n:
            sock.settimeout(max(0.001, end - time.monotonic()))
            require(time.monotonic() < end, "frame timed out")
            part = sock.recv(n - len(data))
            if not part:
                raise EOFError("peer closed")
            data.extend(part)
        return bytes(data)

    size = struct.unpack("!I", take(4))[0]
    require(1 <= size <= limit, "frame size out of bounds")
    return take(size)


def frame_write(sock, payload, timeout):
    require(1 <= len(payload) <= MAX_FRAME, "frame size out of bounds")
    sock.settimeout(timeout)
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def signed_send(sock, value, key, nonce, tag, timeout):
    body = json.dumps(value, separators=(",", ":")).encode()
    mac = hmac.digest(key, nonce + tag + body, "sha256")
    frame_write(sock, mac + body, timeout)


def signed_read(sock, key, nonce, tag, timeout):
    raw = frame_read(sock, MAX_FRAME, timeout)
    require(len(raw) > 32, "invalid authentication frame")
    require(hmac.compare_digest(raw[:32], hmac.digest(key, nonce + tag + raw[32:], "sha256")),
            "authentication failed")
    value = json.loads(raw[32:])
    require(isinstance(value, dict), "invalid message")
    return value


class StageWorker:
    def __init__(self, native, model, layers, cut):
        self.native = native
        self.identity = {"protocol": 1, "model": model, "layers": layers, "cut": cut, **native.shape}
        require(0 < cut < layers and native.stage == 2 and
                native.shape["lo"] == cut and native.shape["hi"] == layers, "wrong worker range")
        self.lock = threading.Lock()
        self.owner = None
        self.last_id = -1
        self.last_request = self.last_response = None
        self.pos = 0
        self.poisoned = False

    def handle(self, req):
        if req.get("op") == "describe":
            return self.identity
        sid = req.get("session")
        require(isinstance(sid, str) and len(sid) == 32 and
                all(c in "0123456789abcdef" for c in sid), "invalid session")
        sequence = exact_int(req.get("id"), 0, 2**63 - 1)
        op = req.get("op")
        with self.lock:
            # Release replay may arrive after owner has been cleared.
            if self.last_request == req:
                return self.last_response
            if op == "open":
                require(self.owner is None and sequence == 0, "worker already owned or invalid open")
                require(req.get("identity") == self.identity, "model or topology mismatch")
                require(not self.poisoned, "worker requires restart")
                self.owner = sid
                self.pos = 0
                response = {"opened": True}
            else:
                require(sid == self.owner, "session does not own worker")
                require(sequence == self.last_id + 1, "stale or out-of-order request")
                if op == "step":
                    require(not self.poisoned, "worker stage poisoned, reset required")
                    pos = exact_int(req.get("pos"), 0, self.identity["context"] - 1)
                    token = exact_int(req.get("token"), 0, MAX_TOKEN)
                    hidden = valid_hidden(req.get("hidden"), self.identity["width"])
                    require(pos == self.pos, "wrong token position")
                    try:
                        response = {"token": self.native.step(pos, token, hidden)}
                    except (StageError, ValueError):
                        self.poisoned = True
                        response = {"error": "native step failed; reset or restart required", "consumed": True}
                    else:
                        self.pos += 1
                elif op in ("reset", "release"):
                    try:
                        self.native.reset()
                    except (StageError, ValueError):
                        self.poisoned = True
                        response = {"error": "worker reset failed; worker restart required", "consumed": True}
                    else:
                        self.pos = 0
                        self.poisoned = False
                        if op == "release":
                            self.owner = None
                        response = {"reset": True}
                else:
                    raise StageError("unknown operation")
            self.last_id = sequence
            self.last_request, self.last_response = dict(req), response
            return response


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        server = self.server
        nonce = secrets.token_bytes(32)
        try:
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            frame_write(self.request, nonce, server.timeout)
            # Per-connection counters also prevent replay on an active socket.
            for index in range(2**63):
                tag = struct.pack("!Q", index)
                request = signed_read(self.request, server.key, nonce, b"Q" + tag, server.timeout)
                try:
                    response = server.worker.handle(request)
                except StageError as exc:
                    response = {"error": str(exc)}
                signed_send(self.request, response, server.key, nonce, b"A" + tag, server.timeout)
        except (OSError, EOFError, StageError, ValueError):
            pass


class WorkerServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, worker, key, timeout=130):
        require(bool(key) or ipaddress.ip_address(address[0]).is_loopback,
                "non-loopback bind requires authentication key")
        self.worker, self.key, self.timeout = worker, key, timeout
        self.connections = threading.BoundedSemaphore(8)
        super().__init__(address, _Handler)

    def process_request(self, request, address):
        if not self.connections.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.connections.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.connections.release()


class Peer:
    def __init__(self, address, key, timeout=130):
        self.address, self.key, self.timeout = address, key, timeout
        self.sock = None
        self.index = 0

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def call(self, req):
        # Retry only the identical request on transport failure. Worker
        # remembers the last completed operation, including actual failures.
        failure = None
        for _ in range(2):
            try:
                if self.sock is None:
                    self.sock = socket.create_connection(self.address, timeout=self.timeout)
                    self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.nonce = frame_read(self.sock, 32, self.timeout)
                    require(len(self.nonce) == 32, "invalid peer challenge")
                    self.index = 0
                tag = struct.pack("!Q", self.index)
                signed_send(self.sock, req, self.key, self.nonce, b"Q" + tag, self.timeout)
                value = signed_read(self.sock, self.key, self.nonce, b"A" + tag, self.timeout)
                self.index += 1
                break
            except (OSError, EOFError, ValueError, StageError) as exc:
                failure = exc
                self.close()
        else:
            raise StageError("peer outcome uncertain: " + str(failure)) from failure
        return value


class Coordinator:
    def __init__(self, native, peer, model, layers, cut):
        self.native, self.peer = native, peer
        local = native.shape
        require(native.stage == 1 and local["lo"] == 0 and local["hi"] == cut and 0 < cut < layers,
                "wrong coordinator range")
        expected = dict(protocol=1, model=model, layers=layers, cut=cut, lo=cut, hi=layers,
                        width=local["width"], context=local["context"])
        require(peer.call({"op": "describe"}) == expected, "model or topology mismatch")
        self.session = secrets.token_hex(16)
        self.sequence = 0
        self.pos = 0
        self.poisoned = False
        self.pending = None
        self.closed = False
        try:
            self._op("open", identity=expected)
        except StageError:
            # If open's response was lost, resolve the same request then
            # release ownership, never open a second session in its place.
            try:
                self._sync()
                self._op("release")
            except StageError:
                pass
            raise

    def _op(self, op, **data):
        require(self.pending is None, "previous worker request unresolved")
        self.pending = dict(op=op, session=self.session, id=self.sequence, **data)
        return self._sync()

    def _sync(self):
        if self.pending is None:
            return None
        # Keep the exact request only if no authenticated response came back.
        value = self.peer.call(self.pending)
        self.pending = None
        if "error" not in value or value.get("consumed") is True:
            self.sequence += 1
        if "error" in value:
            raise StageError(value["error"])
        return value

    def step(self, token):
        require(not self.closed and not self.poisoned, "session closed or poisoned")
        exact_int(self.pos, 0, self.native.shape["context"] - 1)
        exact_int(token, 0, MAX_TOKEN)
        try:
            hidden = self.native.step(self.pos, token)
            value = self._op("step", pos=self.pos, token=token, hidden=hidden)
            result = exact_int(value.get("token"), 0, MAX_TOKEN)
        except (ValueError, StageError):
            self.poisoned = True
            raise
        self.pos += 1
        return result

    def reset(self, release=False):
        require(not self.closed, "session already closed")
        self.poisoned = True
        errors = []
        try:
            self.native.reset()
        except (ValueError, StageError) as exc:
            errors.append(str(exc))
        try:
            if self.pending:
                try:
                    self._sync()
                except StageError:
                    if self.pending:
                        raise
            self._op("release" if release else "reset")
        except (ValueError, StageError) as exc:
            errors.append(str(exc))
        require(not errors, "; ".join(errors))
        self.closed = release
        self.pos = 0
        self.poisoned = False

    def generate(self, prompt, count, stop=()):
        require(bool(prompt) and self.pos == 0, "reset required before new prompt")
        exact_int(count, 1, self.native.shape["context"] - len(prompt) + 1)
        for token in prompt:
            predicted = self.step(token)
        for index in range(count):
            yield predicted
            if predicted in stop or index + 1 == count:
                break
            predicted = self.step(predicted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("worker", "coordinator"))
    parser.add_argument("config", type=Path, help="JSON: command, host, port, model, layers, cut")
    parser.add_argument("--tokens", help="JSON array of input token IDs (coordinator)")
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    model = cfg["model"]
    require(isinstance(model, str) and 1 <= len(model) <= 256, "invalid model identity")
    cut, layers = int(cfg["cut"]), int(cfg["layers"])
    stage = 2 if args.role == "worker" else 1
    # Set BASALAMA_STAGE_KEY to the same long random secret on both PCs.
    key = os.environ.get("BASALAMA_STAGE_KEY", "").encode()
    host, port = cfg["host"], cfg["port"]
    require(key or ipaddress.ip_address(host).is_loopback, "remote peers require BASALAMA_STAGE_KEY")
    command = cfg["command"] + ["--serve", "--spec", "1", "--adapt-every", "0",
                                 "--exp", f"network-stage={stage}", "--exp", f"network-cut={cut}"]
    native = NativeStage(command, stage, cfg.get("native_timeout", 120))
    try:
        if stage == 2:
            worker = StageWorker(native, model, layers, cut)
            with WorkerServer((host, port), worker, key, cfg.get("timeout", 130)) as server:
                print(f"worker ready {host}:{port} layers [{cut},{layers})", flush=True)
                server.serve_forever()
        else:
            peer = Peer((host, port), key, cfg.get("timeout", 130))
            try:
                session = Coordinator(native, peer, model, layers, cut)
                try:
                    require(args.tokens is not None, "missing --tokens")
                    for token in session.generate(json.loads(args.tokens), args.count, cfg.get("stop", [])):
                        print(token, flush=True)
                finally:
                    session.reset(release=True)
            finally:
                peer.close()
    finally:
        native.close()


if __name__ == "__main__":
    main()
