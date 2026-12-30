"""Authenticated, position-checked split decoding for native Basalt processes.

Frames are length-prefixed and authenticated, not encrypted; use a private LAN
or tunnel. Worker sessions own all KV state until released or until their idle
lease expires and a new session successfully resets the native state. This is
sequential decoding, not speculative decoding.
"""
from __future__ import annotations

import argparse
import base64
import binascii
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
import io
import ipaddress
import math
import json
import os
import queue
import secrets
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

if __package__:
    from .stage_trace import phase, mark
else:
    from stage_trace import phase, mark

LINK_PROTOCOL = 1
MAX_FRAME = 32 * 1024 * 1024
MAX_BATCH_BYTES = 96 * 1024 * 1024  # total across individually authenticated frames
MAX_ROW = 512 * 1024
MAX_TOKEN = 2**31 - 1
MAX_PREFILL = 32
PENALTY_WINDOW = 64
SAMPLER_UNAVAILABLE = "샘플링 설정을 적용하려면 출력 구간의 분산 엔진을 업데이트하세요."
MAX_LEASE_SECONDS = 86400
RETIRED_SESSIONS = 256


class StageError(RuntimeError):
    pass


class _PeerFrameError(StageError):
    pass


class _PeerAuthError(StageError):
    pass


class _PeerFrameTimeout(StageError):
    pass


class _PeerEOF(EOFError):
    def __init__(self, at_frame_boundary):
        super().__init__("peer closed")
        self.at_frame_boundary = at_frame_boundary


def require(condition, message):
    if not condition:
        raise StageError(message)


def exact_int(value, low, high):
    require(type(value) is int and low <= value <= high, "invalid integer")
    return value


def split_sampling(options):
    """Normalize the sampler settings used by both Chat and the signed worker."""
    require(type(options) is dict, "잘못된 분산 샘플링 옵션입니다.")
    ranges = {
        "temperature": (0, 100, 1.0), "top_p": (0, 1, 0.95),
        "min_p": (0, 1, 0.0), "repeat_penalty": (0, 100, 1.0),
        "presence_penalty": (-100, 100, 0.0), "frequency_penalty": (-100, 100, 0.0),
        "dry_multiplier": (0, 5, 0.0), "dry_base": (1, 5, 1.75),
    }
    result = {}
    for key, (lo, hi, default) in ranges.items():
        value = options.get(key, default)
        require(type(value) in (int, float) and lo <= value <= hi and math.isfinite(value)
                and (key not in ("top_p", "repeat_penalty") or value > 0), f"잘못된 {key} 값입니다.")
        result[key] = float(value)
    top_k, seed = options.get("top_k", 20), options.get("seed")
    dry_length = options.get("dry_allowed_length", 2)
    require(type(top_k) is int and 0 <= top_k <= MAX_TOKEN, "잘못된 top_k 값입니다.")
    require(type(dry_length) is int and 0 <= dry_length <= 64, "잘못된 dry_allowed_length 값입니다.")
    require(seed is None or (type(seed) is int and 0 <= seed < 2**64), "잘못된 seed 값입니다.")
    result.update(top_k=top_k, dry_allowed_length=dry_length,
                  seed=secrets.randbits(64) if seed is None else seed)
    return result


def _prefill_limit(width, rows):
    return min(rows, MAX_PREFILL, (MAX_FRAME - 4096) // (2 * width))


def _prefill_chunks(prompt, end, cap):
    """Yield the nonempty prefix in the fewest batches, differing in size by at most one row."""
    count = (end + cap - 1) // cap
    rows, extra = divmod(end, count)
    start = 0
    for i in range(count):
        stop = start + rows + int(i < extra)
        yield prompt[start:stop]
        start = stop


def _prefill_rows(pos, tokens, context, limit):
    require(type(tokens) is list and 1 <= len(tokens) <= limit, "invalid prefill size")
    exact_int(pos, 0, context - len(tokens))
    for token in tokens:
        exact_int(token, 0, MAX_TOKEN)


def _stage_process_env(command):
    """Ensure Windows child processes can locate CUDA runtime DLLs (e.g. cublas64_13.dll) beside basalt.exe or in CUDA_PATH."""
    if os.name != "nt" or not command:
        return None
    env = os.environ.copy()
    extras = []
    try:
        exe_dir = Path(command[0]).resolve().parent
        if exe_dir.is_dir():
            extras.append(str(exe_dir))
    except OSError:
        pass
    cuda_path = env.get("CUDA_PATH")
    if cuda_path:
        for sub in ("bin\\x64", "bin"):
            cand = Path(cuda_path) / sub
            if cand.is_dir():
                extras.append(str(cand))
    toolkit_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if toolkit_root.is_dir():
        for ver in sorted(toolkit_root.iterdir(), reverse=True):
            for sub in ("bin\\x64", "bin"):
                cand = ver / sub
                if cand.is_dir():
                    extras.append(str(cand))
    if not extras:
        return None
    cur = env.get("PATH", "")
    prefix = os.pathsep.join(dict.fromkeys(extras))
    env["PATH"] = f"{prefix}{os.pathsep}{cur}" if cur else prefix
    return env


class NativeStage:
    def __init__(self, command, stage, timeout=120):
        require(stage in (1, 2, 3), "invalid stage")
        self.stage = stage
        self.timeout = timeout
        self.broken = False
        from .expert_activity import ExpertActivity
        self.expert_activity = ExpertActivity()
        self.expert_activity_supported = False
        self.batch_bytes = False
        self.prefill_next = False  # private front pipe only, never a peer capability
        with phase("native_spawn"):
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            env=_stage_process_env(command))
        mark("native_pid", "observed", self.process.pid)
        self.lines = queue.Queue(maxsize=64)
        self._write_q = queue.Queue(maxsize=1)
        self._write_done = queue.Queue(maxsize=1)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.writer = threading.Thread(target=self._write_loop, daemon=True)
        self.writer.start()
        try:
            with phase("STAGE_READY"):
                fields = self._expect("STAGE_READY").split()
                caps = fields.pop() if fields[-1].startswith("caps=") else ""
                self.sampler = False
                self.prefill = 1
                self.verify = False
                self.batch_prefill = 0
                self.mtp_draft_max = 0
                self.verify_commit = False
                self.commit_piggyback = False
                self.last_mtp_drafts = []
                self._deferred_commits = {}
                self._unconfirmed_verify = set()
                self._placement_waiters = 0
                self._commit_cond = threading.Condition(self.expert_activity.control.lock)
                if caps:
                    try:
                        cap_parts = [int(x) for x in caps[5:].split(",")]
                        require(2 <= len(cap_parts) <= 8, "invalid native capabilities")
                        self.sampler = bool(exact_int(cap_parts[0], 0, 1))
                        self.prefill = exact_int(cap_parts[1], 1, MAX_PREFILL)
                        if len(cap_parts) >= 3:
                            self.verify = bool(exact_int(cap_parts[2], 0, 1))
                        if len(cap_parts) >= 4:
                            self.batch_prefill = exact_int(cap_parts[3], 0, 2048)
                        if len(cap_parts) >= 5:
                            self.mtp_draft_max = exact_int(cap_parts[4], 0, MAX_PREFILL)
                        if len(cap_parts) >= 6:
                            self.verify_commit = bool(exact_int(cap_parts[5], 0, 1))
                        if len(cap_parts) >= 7:
                            self.commit_piggyback = bool(exact_int(cap_parts[6], 0, 1))
                        if len(cap_parts) >= 8:
                            self.batch_bytes = bool(exact_int(cap_parts[7], 0, 1))
                    except ValueError:
                        raise StageError("invalid native capabilities") from None
                if len(fields) == 6 and fields[1] == "1":
                    try:
                        lo, hi, width, context = map(int, fields[2:])
                    except ValueError:
                        raise StageError("invalid native shape") from None
                    require(0 <= lo < hi and 0 < width <= MAX_ROW and context > 0, "invalid native shape")
                    self.segments = [(lo, hi)]
                    if self.batch_bytes:
                        require(32 <= self.batch_prefill and width * self.batch_prefill <= MAX_BATCH_BYTES,
                                "invalid native batch geometry")
                    self.shape = dict(lo=lo, hi=hi, width=width, context=context)
                elif len(fields) == 5 and fields[1] == "2" and not self.batch_bytes:
                    try:
                        segs = []
                        prev = 0
                        for item in fields[2].split(","):
                            a, b = map(int, item.split(":"))
                            require(prev <= a < b, "invalid native shape")
                            segs.append((a, b))
                            prev = b
                        width, context = int(fields[3]), int(fields[4])
                    except ValueError:
                        raise StageError("invalid native shape") from None
                    require(bool(segs) and 0 < width <= MAX_ROW and context > 0, "invalid native shape")
                    self.segments = segs
                    self.shape = dict(lo=segs[0][0], hi=segs[-1][1], width=width, context=context,
                                      segments=[[a, b] for a, b in segs])
                else:
                    raise StageError("native protocol mismatch")
            control = self.expert_activity.control
            if control.ready.is_set() and control.policy_explicit:
                control.execute(self.process, {"action": "policy", "pid": self.process.pid, **control.policy})
        except BaseException:
            self.close()
            raise

    def _read(self):
        # Pipe reads happen off the request thread so startup and each command
        # have a deadline even if the child stalls halfway through a line.
        try:
            while True:
                raw = self.process.stdout.readline(MAX_FRAME)
                if not raw or not raw.endswith(b"\n"):
                    break
                if self.batch_bytes and raw.startswith(b"STAGE_BATCH_PREFILL ") and raw.rstrip().endswith(b" raw"):
                    fields = raw.split()
                    if len(fields) != 4 or not fields[2].isdigit() or len(fields[2]) > 4:
                        break
                    count = int(fields[2])
                    if self.stage != 1 or not 1 <= count <= self.batch_prefill:
                        break
                    size = count * self.shape["width"]
                    payload = self.process.stdout.read(size)
                    if len(payload) != size:
                        break
                    self.lines.put((raw.decode("ascii").strip(), payload))
                    del payload
                elif raw.startswith(b"STAGE_"):
                    self.lines.put(raw.decode("ascii").strip())
                elif raw.strip() == b"INFO prefill_next=1" and self.stage == 1:
                    self.prefill_next = True
                elif raw.strip() == b"INFO placement=1":
                    self.expert_activity.control.ready.set()
                elif raw.startswith(b"PLACEMENT_REPLY "):
                    self.expert_activity.control.reply(raw.decode("utf8", "replace").strip())
                elif raw.startswith(b"EXPERT_ACTIVITY "):
                    self.expert_activity.feed(raw.decode("ascii", "ignore").strip())
                elif raw.startswith(b"INFO cards="):
                    self.expert_activity.feed_cards(raw.decode("ascii", "ignore").strip()[len("INFO cards="):])
                elif raw.strip() == b"INFO expert_activity=1":
                    self.expert_activity_supported = True
                    try:
                        if self.process.stdin is not None:
                            self.process.stdin.write(b"EXPERT_ACTIVITY\n")
                            self.process.stdin.flush()
                    except OSError:
                        pass
        except (OSError, UnicodeError):
            pass
        self.lines.put(None)

    def _expect(self, name):
        try:
            line = self.lines.get(timeout=self.timeout)
        except queue.Empty as exc:
            if name == "STAGE_READY":
                mark("native_ready_timeout", "failed")
            raise StageError("native stage timed out") from exc
        if line is None and name == "STAGE_READY":
            mark("native_ready_eof", "failed")
        require(line is not None, "native stage exited")
        header = line[0] if isinstance(line, tuple) else line
        require(header.split(" ", 1)[0] == name, "unexpected native reply")
        return line

    def _write_loop(self):
        while True:
            payload = self._write_q.get()
            if payload is None:
                return
            try:
                if isinstance(payload, tuple):
                    self.process.stdin.write(payload[0])
                    self.process.stdin.write(payload[1])
                else:
                    self.process.stdin.write(payload)
                self.process.stdin.flush()
                del payload
                self._write_done.put(None)
            except (OSError, ValueError) as exc:
                self._write_done.put(exc)

    def _call(self, command, reply):
        # Keep each stage transaction together. Placement can enter between steps;
        # its output goes directly to Control, never to the inference reply queue.
        with self._commit_cond:
            while self._placement_waiters > 0 and not self._unconfirmed_verify and not self.broken:
                self._commit_cond.wait(timeout=0.05)
            return self._exchange_stage(command, reply)

    def _exchange_stage(self, command, reply):
        require(not self.broken, "native stage requires restart")
        try:
            # Persistent writer thread avoids per-command OS thread creation while keeping writes bounded.
            outbound = command if isinstance(command, tuple) else command.encode("ascii") + b"\n"
            self._write_q.put(outbound, timeout=self.timeout)
            failure = self._write_done.get(timeout=self.timeout)
            if failure:
                raise failure
            return self._expect(reply)
        except (StageError, OSError, ValueError, queue.Empty, queue.Full) as exc:
            self.broken = True
            try:
                self.process.kill()
            except OSError:
                pass
            raise StageError("native stage failed: " + str(exc)) from exc

    @staticmethod
    def _parse_draft_tail(fields, base_len):
        if len(fields) == base_len:
            return []
        require(len(fields) >= base_len + 2 and fields[base_len] == "DRAFT", "invalid native draft suffix")
        n = exact_int(int(fields[base_len + 1]), 0, MAX_PREFILL)
        require(len(fields) == base_len + 2 + n, "invalid native draft suffix length")
        return [exact_int(int(fields[base_len + 2 + i]), 0, MAX_TOKEN) for i in range(n)]

    def defer_commit_segment(self, seg_idx, keep):
        require(0 <= seg_idx < len(self.segments), "invalid native segment")
        require(self.verify, "native stage does not support speculative commit")
        exact_int(keep, 1, MAX_PREFILL)
        if not self.commit_piggyback:
            return self.commit_segment(seg_idx, keep)
        with self._commit_cond:
            self._unconfirmed_verify.discard(seg_idx)
            if seg_idx in self._deferred_commits:
                prev_keep = self._deferred_commits.pop(seg_idx)
                self._send_commit_segment_locked(seg_idx, prev_keep)
            self._deferred_commits[seg_idx] = keep
            if self._placement_waiters > 0 and not self._unconfirmed_verify:
                self._commit_cond.notify_all()
        return None

    def _send_commit_segment_locked(self, seg_idx, keep):
        fields = self._exchange_stage(f"COMMIT {seg_idx} {keep}", "STAGE_COMMIT").split()
        require(len(fields) >= 2, "invalid native commit reply")
        self.last_mtp_drafts = self._parse_draft_tail(fields, 2)
        return exact_int(int(fields[1]), 0, self.shape["context"])

    def _flush_deferred_commits_locked(self, seg_idx=None):
        if not self._deferred_commits:
            return
        if seg_idx is not None:
            keep = self._deferred_commits.pop(seg_idx, None)
            if keep is not None:
                self._send_commit_segment_locked(seg_idx, keep)
            return
        for s_idx in list(self._deferred_commits.keys()):
            keep = self._deferred_commits.pop(s_idx)
            self._send_commit_segment_locked(s_idx, keep)

    def flush_deferred_commits(self, seg_idx=None):
        with self._commit_cond:
            self._flush_deferred_commits_locked(seg_idx)

    def execute_placement(self, request, spans=(), *, wait_unconfirmed=True):
        deadline = time.monotonic() + 15.0
        with self._commit_cond:
            self._placement_waiters += 1
            try:
                while self._unconfirmed_verify and not self.broken and self.process.poll() is None:
                    if not wait_unconfirmed:
                        raise ValueError("stage busy")
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise ValueError("stage busy")
                    self._commit_cond.wait(timeout=min(0.05, rem))
                if self.broken or self.process.poll() is not None:
                    raise ValueError("실행 중인 엔진의 배치 제어를 확인하십시오.")
                if self._deferred_commits:
                    self._flush_deferred_commits_locked()
                return self.expert_activity.control.execute(self.process, request, spans)
            finally:
                self._placement_waiters -= 1
                self._commit_cond.notify_all()

    def step(self, pos, token, hidden="-"):
        kind = "STAGE_HAND" if self.stage == 1 else "STAGE_TOKEN"
        try:
            with self._commit_cond:
                while self._placement_waiters > 0 and not self._unconfirmed_verify and not self.broken:
                    self._commit_cond.wait(timeout=0.05)
                piggy = self._deferred_commits.pop(0, None) if (self.stage == 1 and self.commit_piggyback) else None
                if self._deferred_commits:
                    self._flush_deferred_commits_locked()
                cmd = (f"COMMIT_STEP 0 {piggy} {pos} {token} {hidden}" if piggy is not None
                       else f"STEP {pos} {token} {hidden}")
                fields = self._exchange_stage(cmd, kind).split()
            if self.stage == 1:
                require(len(fields) == 3 and int(fields[1]) == pos, "native position mismatch")
                self.last_mtp_drafts = []
                return valid_hidden(fields[2], self.shape["width"])
            require(len(fields) >= 3 and int(fields[1]) == pos, "native position mismatch")
            self.last_mtp_drafts = self._parse_draft_tail(fields, 3)
            return exact_int(int(fields[2]), 0, MAX_TOKEN)
        except (ValueError, StageError):
            self.broken = True
            raise

    def step_segment(self, seg_idx, pos, token, hidden="-", *, emits_token=False):
        require(0 <= seg_idx < len(self.segments), "invalid native segment")
        kind = "STAGE_TOKEN" if emits_token else "STAGE_HAND"
        try:
            with self._commit_cond:
                while self._placement_waiters > 0 and not self._unconfirmed_verify and not self.broken:
                    self._commit_cond.wait(timeout=0.05)
                piggy = (self._deferred_commits.pop(seg_idx, None)
                         if (not emits_token and self.commit_piggyback) else None)
                if piggy is None and seg_idx in self._deferred_commits:
                    self._flush_deferred_commits_locked(seg_idx)
                if piggy is not None:
                    cmd = f"COMMIT_STEP {seg_idx} {piggy} {pos} {token} {hidden}"
                else:
                    cmd = (f"STEP {pos} {token} {hidden}" if len(self.segments) == 1 and seg_idx == 0
                           else f"STEP_SEG {seg_idx} {pos} {token} {hidden}")
                fields = self._exchange_stage(cmd, kind).split()
            if not emits_token:
                require(len(fields) == 3 and int(fields[1]) == pos, "native position mismatch")
                self.last_mtp_drafts = []
                return valid_hidden(fields[2], self.shape["width"])
            require(len(fields) >= 3 and int(fields[1]) == pos, "native position mismatch")
            self.last_mtp_drafts = self._parse_draft_tail(fields, 3)
            return exact_int(int(fields[2]), 0, MAX_TOKEN)
        except (ValueError, StageError):
            self.broken = True
            raise

    def configure_sampler(self, pos, settings):
        require(self.sampler, SAMPLER_UNAVAILABLE)
        self.flush_deferred_commits()
        keys = ("temperature", "top_k", "top_p", "min_p", "repeat_penalty")
        window = PENALTY_WINDOW if (settings["repeat_penalty"] != 1 or settings["presence_penalty"]
                                    or settings["frequency_penalty"] or settings["dry_multiplier"]) else 0
        penalties = ("presence_penalty", "frequency_penalty", "dry_multiplier", "dry_base", "dry_allowed_length")
        values = [settings[key] for key in keys] + [window, settings["seed"], 0]
        values.extend(settings[key] for key in penalties)
        fields = self._call("SAMPLE_RUN " + " ".join(map(str, values)), "STAGE_SAMPLER").split()
        require(fields == ["STAGE_SAMPLER", str(pos)], "native sampler position mismatch")

    def prefill_segment(self, seg_idx, pos, tokens, hidden="-", *, emits_token=False):
        require(0 <= seg_idx < len(self.segments), "invalid native segment")
        self.flush_deferred_commits(seg_idx)
        _prefill_rows(pos, tokens, self.shape["context"], _prefill_limit(self.shape["width"], self.prefill))
        encoded = " ".join(map(str, tokens))
        fields = self._call(f"PREFILL {seg_idx} {pos} {len(tokens)} {encoded} {hidden}", "STAGE_PREFILL").split()
        require(len(fields) == 4 and fields[1:3] == [str(pos), str(len(tokens))], "native prefill position mismatch")
        if emits_token:
            require(fields[3] == "-", "invalid native prefill reply")
            return "-"
        return valid_hidden(fields[3], len(tokens) * self.shape["width"])

    def batch_prefill_segment(self, seg_idx, pos, tokens, hidden="-", *, emits_token=False, next_tokens=None):
        require(0 <= seg_idx < len(self.segments), "invalid native segment")
        require(self.batch_prefill >= 32, "native stage does not support batched prefill")
        self.flush_deferred_commits(seg_idx)
        _prefill_rows(pos, tokens, self.shape["context"], self.batch_prefill)
        encoded = " ".join(map(str, tokens))
        op = "BATCH_PREFILL"
        if next_tokens is not None:
            require(self.prefill_next and self.batch_bytes and self.stage == 1 and seg_idx == 0 and
                    not emits_token and hidden == "-", "invalid front prefill preview")
            _prefill_rows(pos + len(tokens), next_tokens, self.shape["context"], self.batch_prefill)
            op = "BATCH_PREFILL_NEXT"
            encoded += f" {len(next_tokens)} " + " ".join(map(str, next_tokens))
        cmd = f"{op} {seg_idx} {pos} {len(tokens)} {encoded} "
        if self.batch_bytes and emits_token:
            valid_batch_hidden(hidden, len(tokens) * self.shape["width"])
            request = ((cmd + "raw\n").encode("ascii"), hidden)
        else:
            require(not self.batch_bytes or hidden == "-", "invalid front batch payload")
            request = cmd + hidden
        response = self._call(request, "STAGE_BATCH_PREFILL")
        line, data = response if isinstance(response, tuple) else (response, None)
        fields = line.split()
        require(len(fields) == 4 and fields[1:3] == [str(pos), str(len(tokens))],
                "native batch prefill position mismatch")
        if emits_token:
            require(fields[3] == "-" and data is None, "invalid native batch prefill reply")
            return "-"
        if self.batch_bytes:
            require(fields[3] == "raw", "missing binary batch reply")
            return valid_batch_hidden(data, len(tokens) * self.shape["width"])
        return valid_batch_hidden(fields[3])

    def verify_segment(self, seg_idx, pos, tokens, hidden="-", *, emits_token=False):
        require(0 <= seg_idx < len(self.segments), "invalid native segment")
        require(self.verify, "native stage does not support speculative verify")
        _prefill_rows(pos, tokens, self.shape["context"], _prefill_limit(self.shape["width"], self.prefill))
        encoded = " ".join(map(str, tokens))
        expected_tag = "STAGE_VERIFY_TOKENS" if emits_token else "STAGE_VERIFY"
        with self._commit_cond:
            while self._placement_waiters > 0 and not self._unconfirmed_verify and not self.broken:
                self._commit_cond.wait(timeout=0.05)
            piggy = (self._deferred_commits.pop(seg_idx, None)
                     if (not emits_token and self.commit_piggyback) else None)
            if piggy is None and seg_idx in self._deferred_commits:
                self._flush_deferred_commits_locked(seg_idx)
            cmd = (f"COMMIT_VERIFY {seg_idx} {piggy} {pos} {len(tokens)} {encoded} {hidden}"
                   if piggy is not None
                   else f"VERIFY {seg_idx} {pos} {len(tokens)} {encoded} {hidden}")
            fields = self._exchange_stage(cmd, expected_tag).split()
            if not emits_token:
                self._unconfirmed_verify.add(seg_idx)
        if emits_token:
            require(len(fields) == 3 + len(tokens) and fields[1:3] == [str(pos), str(len(tokens))],
                    "native verify token reply mismatch")
            return [exact_int(int(tok), 0, MAX_TOKEN) for tok in fields[3:]]
        require(len(fields) == 4 and fields[1:3] == [str(pos), str(len(tokens))], "native verify handoff mismatch")
        return valid_hidden(fields[3], len(tokens) * self.shape["width"])

    def verify_commit_segment(self, seg_idx, pos, tokens, hidden="-"):
        require(0 <= seg_idx < len(self.segments), "invalid native segment")
        require(self.verify_commit, "native stage does not support fused verify_commit")
        self.flush_deferred_commits(seg_idx)
        _prefill_rows(pos, tokens, self.shape["context"], _prefill_limit(self.shape["width"], self.prefill))
        encoded = " ".join(map(str, tokens))
        fields = self._call(f"VERIFY_COMMIT {seg_idx} {pos} {len(tokens)} {encoded} {hidden}",
                            "STAGE_VERIFY_COMMIT").split()
        base_len = 4 + len(tokens)
        require(len(fields) >= base_len and fields[1:3] == [str(pos), str(len(tokens))],
                "native verify_commit reply mismatch")
        keep = exact_int(int(fields[3]), 1, len(tokens))
        picks = [exact_int(int(tok), 0, MAX_TOKEN) for tok in fields[4:base_len]]
        self.last_mtp_drafts = self._parse_draft_tail(fields, base_len)
        return picks, keep

    def commit_segment(self, seg_idx, keep):
        require(0 <= seg_idx < len(self.segments), "invalid native segment")
        require(self.verify, "native stage does not support speculative commit")
        exact_int(keep, 1, MAX_PREFILL)
        with self._commit_cond:
            self._unconfirmed_verify.discard(seg_idx)
            self._flush_deferred_commits_locked(seg_idx)
            result = self._send_commit_segment_locked(seg_idx, keep)
            if self._placement_waiters > 0 and not self._unconfirmed_verify:
                self._commit_cond.notify_all()
            return result

    def reset(self):
        with self._commit_cond:
            self._deferred_commits.clear()
            self._unconfirmed_verify.clear()
            reply = self._exchange_stage("RESET", "STAGE_RESET")
            self._commit_cond.notify_all()
        require(reply == "STAGE_RESET", "invalid reset reply")

    def close(self):
        with phase("native_exit"):
            if self.process.poll() is None:
                mark("native_stop", "requested")
                self.process.kill()
            # Windows can spend >5s releasing a large pinned GGUF and its CUDA
            # allocations. Keep the engine reservation until the child has left.
            code = self.process.wait(timeout=30)
            mark("native_return", "observed", code)
        self.process.stdin.close()
        self.process.stdout.close()
        try:
            self._write_q.put_nowait(None)
        except queue.Full:
            pass
        self.reader.join(timeout=1)
        self.writer.join(timeout=1)


def valid_batch_hidden(value, byte_count=None):
    if byte_count is not None:
        require(type(value) is bytes and 0 < len(value) == byte_count <= MAX_BATCH_BYTES,
                "invalid binary batch hidden-state size")
        return value
    require(isinstance(value, str) and value.startswith("b:") and 2 < len(value) <= MAX_FRAME,
            "invalid batch hidden-state size")
    try:
        base64.b64decode(value[2:], validate=True)
    except (binascii.Error, ValueError):
        raise StageError("invalid batch hidden-state encoding") from None
    return value


def valid_hidden(value, width):
    require(isinstance(value, str), "hidden-state size mismatch")
    if value.startswith("b:"):
        b64 = value[2:]
        expected_bytes = width // 2
        expected_len = ((expected_bytes + 2) // 3) * 4
        require(len(b64) == expected_len, "hidden-state size mismatch")
        # Fast-path: check padding consistency without allocating a full decoded buffer on every hop.
        pad = (3 - (expected_bytes % 3)) % 3
        if pad:
            require(b64.endswith("=" * pad), "hidden-state size mismatch")
        return value
    require(len(value) == width * 2, "hidden-state size mismatch")
    try:
        binascii.unhexlify(value)
    except ValueError:
        raise StageError("invalid hidden-state encoding") from None
    return value


def frame_read(sock, limit, timeout):
    end = time.monotonic() + timeout

    def take(n, *, header=False):
        data = bytearray()
        while len(data) < n:
            sock.settimeout(max(0.001, end - time.monotonic()))
            if not time.monotonic() < end:
                raise _PeerFrameTimeout("frame timed out")
            part = sock.recv(n - len(data))
            if not part:
                raise _PeerEOF(at_frame_boundary=header and not data)
            data.extend(part)
        return bytes(data)

    size = struct.unpack("!I", take(4, header=True))[0]
    if not 1 <= size <= limit:
        raise _PeerFrameError("frame size out of bounds")
    return take(size)


def frame_write(sock, payload, timeout):
    if not 1 <= len(payload) <= MAX_FRAME:
        raise _PeerFrameError("frame size out of bounds")
    sock.settimeout(timeout)
    sock.sendall(struct.pack("!I", len(payload)) + payload)


# The JSON request signs the total length. Each body frame is independently
# bound to that request, direction, connection, sequence and byte offset.
def _batch_mac(key, nonce, tag, header_mac, offset, block):
    digest = hmac.new(key, nonce + tag + b"batch" + header_mac + struct.pack("!I", offset), "sha256")
    digest.update(block)
    return digest.digest()


def _batch_blocks(size):
    if type(size) is not int or not 0 < size <= MAX_BATCH_BYTES:
        raise _PeerFrameError("binary batch size out of bounds")
    for pos in range(0, size, MAX_FRAME - 32):
        yield pos, min(size - pos, MAX_FRAME - 32)


def _batch_read(sock, size, key, nonce, tag, header_mac, timeout):
    deadline = time.monotonic() + timeout

    def fill(view):
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _PeerFrameTimeout("binary batch timed out")
            sock.settimeout(remaining)
            count = sock.recv_into(view)
            if not count:
                raise _PeerEOF(at_frame_boundary=False)
            view = view[count:]

    # Receive each authenticated fragment straight into its final position. The
    # signed size is bounded by _batch_blocks before the first allocation.
    result = None
    header = bytearray(36)
    for offset, length in _batch_blocks(size):
        fill(memoryview(header))
        if struct.unpack_from("!I", header)[0] != length + 32:
            raise _PeerFrameError("binary batch frame length mismatch")
        if result is None:
            # Keep an exact-sized backing store. With all writable views released,
            # CPython can hand its bytes directly to the pipe and the replay cache.
            result = io.BytesIO(bytes(size))
        with result.getbuffer() as data, data[offset:offset + length] as block:
            fill(block)
            if not hmac.compare_digest(header[4:], _batch_mac(key, nonce, tag, header_mac, offset, block)):
                raise _PeerAuthError("authentication failed")
    return result.getvalue()


def signed_send(sock, value, key, nonce, tag, timeout):
    payload = None
    if value.get("op") == "batch_prefill" and type(value.get("hidden")) is bytes:
        payload = memoryview(value["hidden"])
        if not tag.startswith(b"Q") or not 0 < len(payload) <= MAX_BATCH_BYTES:
            raise _PeerFrameError("invalid binary batch request")
        value = dict(value, hidden={"bytes": len(payload)})
    body = json.dumps(value, separators=(",", ":")).encode()
    mac = hmac.digest(key, nonce + tag + body, "sha256")
    frame_write(sock, mac + body, timeout)
    if payload is not None:
        deadline = time.monotonic() + timeout
        for offset, length in _batch_blocks(len(payload)):
            block = payload[offset:offset + length]
            signature = _batch_mac(key, nonce, tag, mac, offset, block)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _PeerFrameTimeout("binary batch timed out")
            sock.settimeout(remaining)
            sock.sendall(struct.pack("!I", length + 32) + signature)
            sock.sendall(block)


def signed_read(sock, key, nonce, tag, timeout):
    raw = frame_read(sock, MAX_FRAME, timeout)
    if len(raw) <= 32:
        raise _PeerFrameError("invalid authentication frame")
    if not hmac.compare_digest(raw[:32], hmac.digest(key, nonce + tag + raw[32:], "sha256")):
        raise _PeerAuthError("authentication failed")
    value = json.loads(raw[32:])
    if not isinstance(value, dict):
        raise _PeerFrameError("invalid message")
    if value.get("op") == "batch_prefill" and type(value.get("hidden")) is dict:
        if not tag.startswith(b"Q") or value["hidden"].keys() != {"bytes"}:
            raise _PeerFrameError("invalid binary batch request")
        value["hidden"] = _batch_read(sock, value["hidden"]["bytes"], key, nonce, tag, raw[:32], timeout)
    return value


class StageWorker:
    def __init__(self, native, model, layers, cut, *, segments=None, lease_seconds=None, clock=time.monotonic):
        self.native = native
        self.layers = layers
        if segments is None:
            self.segments = [(cut, layers)]
            self.identity = {"protocol": 1, "model": model, "layers": layers, "cut": cut, **native.shape}
            require(0 < cut < layers and native.stage == 2 and
                    native.shape["lo"] == cut and native.shape["hi"] == layers, "wrong worker range")
        else:
            segs = [(int(lo), int(hi)) for lo, hi in segments]
            require(bool(segs) and native.stage in (1, 2, 3), "wrong worker range")
            prev = 0
            for lo, hi in segs:
                require(prev <= lo < hi <= layers, "wrong worker range")
                prev = hi
            native_segs = getattr(native, "segments", [(native.shape["lo"], native.shape["hi"])])
            require(list(native_segs) == segs, "wrong worker range")
            self.segments = segs
            self.identity = {"protocol": 2, "model": model, "layers": layers,
                             "segments": [[lo, hi] for lo, hi in segs],
                             "width": native.shape["width"], "context": native.shape["context"]}
        if getattr(native, "sampler", False) is True and self.segments[-1][1] == layers:
            self.identity["sampler"] = True
        prefill = getattr(native, "prefill", 1)
        if type(prefill) is int and 1 < prefill <= MAX_PREFILL:
            self.identity["prefill"] = prefill
        if getattr(native, "verify", False) is True:
            self.identity["verify"] = True
        bp = getattr(native, "batch_prefill", 0)
        if type(bp) is int and 32 <= bp <= 2048:
            self.identity["batch_prefill"] = bp
        mtp_max = getattr(native, "mtp_draft_max", 0)
        if type(mtp_max) is int and 1 <= mtp_max <= MAX_PREFILL and self.segments[-1][1] == layers:
            self.identity["mtp_draft_max"] = mtp_max
        if getattr(native, "verify_commit", False) is True and self.segments[-1][1] == layers:
            self.identity["verify_commit"] = True
        if lease_seconds is None:
            # Leave room for a peer doing its own bounded pipe write/read and
            # retrying the transport between two rear-stage operations.
            lease_seconds = max(300, 2 * getattr(native, "timeout", 120) + 60)
        require(type(lease_seconds) in (int, float) and 0 < lease_seconds <= MAX_LEASE_SECONDS,
                "invalid worker idle lease")
        self.lease_seconds = lease_seconds
        self.clock = clock
        self.lock = threading.Lock()
        self._placement_cond = threading.Condition(self.lock)
        self._placement_waiters = 0
        self._generation = 0
        self._closing = False
        self._placement_claims = {}
        self._placement_cancelled = {}
        self.owner = None
        self.lease_until = None
        self.retired = deque(maxlen=RETIRED_SESSIONS)
        self.last_id = -1
        self.last_request = self.last_response = None
        self.pos = 0
        self.seg_pos = [0] * len(self.segments)
        self.pending_verify = [0] * len(self.segments)
        self.poisoned = False
        self.recovery_failed = False

    def model_ready(self):
        # Availability of the loaded adapter is distinct from session ownership.
        return (not self.poisoned and not self.recovery_failed and not self.native.broken
                and self.native.process.poll() is None)

    def _renew(self):
        self.lease_until = self.clock() + self.lease_seconds

    def abort_waiting_placements(self):
        with self._placement_cond:
            self._closing = True
            self._placement_cond.notify_all()

    def _clear_owner(self):
        self.retired.append(self.owner)
        self.owner = None
        self.lease_until = None
        self._generation += 1

    def _reset_native(self):
        try:
            self.native.reset()
        except (StageError, ValueError, OSError):
            self.poisoned = self.recovery_failed = True
            self._generation += 1
            self._placement_cond.notify_all()
            return False
        self.pos = 0
        self.seg_pos = [0] * len(self.segments)
        self.pending_verify = [0] * len(self.segments)
        self.poisoned = False
        self._generation += 1
        self._placement_cond.notify_all()
        return True

    @staticmethod
    def _remember_bounded(store, key, value, limit=128):
        store[key] = value
        while len(store) > limit:
            store.pop(next(iter(store)))

    @staticmethod
    def _placement_sig(request):
        normalized = {k: v for k, v in request.items() if k != "request_id"}
        return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def handle(self, req):
        op = req.get("op")
        if op == "describe":
            require(req.keys() == {"op"}, "invalid description request")
            return self.identity
        if op in ("prepare", "unload"):
            return {"error": "remote preparation is disabled"}
        if op == "placement":
            require(req.keys() == {"op", "request"} and type(req["request"]) is dict, "invalid placement")
            deadline = time.monotonic() + 15.0
            with self._placement_cond:
                require(not self._closing and self.model_ready(), "stage unavailable")
                request = req["request"]
                process = self.native.process
                allowed_owned = ("move", "policy", "policy_auto", "policy_rollback", "activation_rollback",
                                 "limits", "snapshot")
                if self.owner is not None:
                    require(request.get("action") in allowed_owned
                            and request.get("pid") == process.pid, "stage is in use")
                if request.get("action") in ("policy", "policy_auto", "policy_rollback", "activation_rollback",
                                             "snapshot", "restore", "activate") and "pid" not in request:
                    request = dict(request, pid=process.pid)
                req_id = request.get("request_id")
                has_req_id = isinstance(req_id, str) and bool(req_id)
                sig = self._placement_sig(request) if has_req_id else None
                if has_req_id and req_id in self._placement_cancelled:
                    c_sig, reason = self._placement_cancelled[req_id]
                    require(c_sig == sig, "요청 ID와 요청 내용이 일치하지 않습니다.")
                    raise StageError(reason)
                control = getattr(getattr(self.native, "expert_activity", None), "control", None)
                if has_req_id and control is not None and control.has_cached_reply(req_id):
                    try:
                        return control.execute(process, request, self.segments)
                    except (ValueError, OSError) as exc:
                        raise StageError(str(exc)) from exc
                if has_req_id:
                    claim = self._placement_claims.get(req_id)
                    if claim is not None:
                        prev_sig, orig_owner, orig_gen = claim
                        require(prev_sig == sig, "요청 ID와 요청 내용이 일치하지 않습니다.")
                        if self.owner != orig_owner or self._generation != orig_gen:
                            self._remember_bounded(self._placement_cancelled, req_id, (sig, "stage session changed"))
                            raise StageError("stage session changed")
                        wait_owner, wait_gen = orig_owner, orig_gen
                    else:
                        wait_owner, wait_gen = self.owner, self._generation
                        self._remember_bounded(self._placement_claims, req_id, (sig, wait_owner, wait_gen))
                else:
                    wait_owner, wait_gen = self.owner, self._generation
                self._placement_waiters += 1
                try:
                    while (any(self.pending_verify) or bool(getattr(self.native, "_unconfirmed_verify", ()))) \
                            and not self._closing and self.model_ready() \
                            and self.owner == wait_owner and self._generation == wait_gen:
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise StageError("stage busy")
                        self._placement_cond.wait(timeout=min(0.05, rem))
                    if self._closing or not self.model_ready():
                        if self._closing and has_req_id:
                            self._remember_bounded(self._placement_cancelled, req_id, (sig, "stage unavailable"))
                        raise StageError("stage unavailable")
                    if self.owner != wait_owner or self._generation != wait_gen:
                        if has_req_id:
                            self._remember_bounded(self._placement_cancelled, req_id, (sig, "stage session changed"))
                        raise StageError("stage session changed")
                    process = self.native.process
                    if self.owner is not None:
                        require(request.get("action") in allowed_owned
                                and request.get("pid") == process.pid, "stage is in use")
                    try:
                        run_placement = getattr(self.native, "execute_placement", None)
                        if callable(run_placement):
                            return run_placement(request, self.segments, wait_unconfirmed=False)
                        return self.native.expert_activity.control.execute(process, request, self.segments)
                    except (ValueError, OSError) as exc:
                        raise StageError(str(exc)) from exc
                finally:
                    self._placement_waiters -= 1
                    self._placement_cond.notify_all()
        sid = req.get("session")
        require(isinstance(sid, str) and len(sid) == 32 and
                all(c in "0123456789abcdef" for c in sid), "invalid session")
        # Validate the typed fields before consulting the replay cache:
        # Python dict equality considers true, 1 and 1.0 equal.
        common = {"op", "session"}
        if op == "heartbeat":
            require(req.keys() == common, "invalid heartbeat request")
        elif op == "open":
            require(req.keys() == common | {"id", "identity"}, "invalid open request")
            identity = req["identity"]
            require(type(identity) is dict and identity.keys() == self.identity.keys() and
                    all(type(identity[k]) is type(v) and identity[k] == v for k, v in self.identity.items()),
                    "model or topology mismatch")
        elif op == "step":
            require(req.keys() == common | {"id", "pos", "token", "hidden"}, "invalid step request")
            pos = exact_int(req["pos"], 0, self.identity["context"] - 1)
            token = exact_int(req["token"], 0, MAX_TOKEN)
            hidden = valid_hidden(req["hidden"], self.identity["width"])
        elif op == "step_seg":
            require(req.keys() == common | {"id", "seg", "pos", "token", "hidden"}, "invalid step_seg request")
            seg = exact_int(req["seg"], 0, len(self.segments) - 1)
            pos = exact_int(req["pos"], 0, self.identity["context"] - 1)
            token = exact_int(req["token"], 0, MAX_TOKEN)
            seg_lo, seg_hi = self.segments[seg]
            if seg_lo == 0:
                require(req["hidden"] == "-", "invalid hidden-state encoding")
                hidden = "-"
            else:
                hidden = valid_hidden(req["hidden"], self.identity["width"])
        elif op == "sampler":
            require(req.keys() == common | {"id", "pos", "settings"} and self.identity.get("sampler") is True,
                    SAMPLER_UNAVAILABLE)
            pos = exact_int(req["pos"], 0, self.identity["context"] - 1)
            raw = req["settings"]
            require(type(raw) is dict and type(raw.get("seed")) is int, "invalid sampler request")
            settings = split_sampling(raw)
            require(raw.keys() == settings.keys(), "invalid sampler request")
        elif op == "prefill":
            require(req.keys() == common | {"id", "seg", "pos", "tokens", "hidden"} and "prefill" in self.identity,
                    "invalid prefill request")
            seg = exact_int(req["seg"], 0, len(self.segments) - 1)
            pos, tokens = req["pos"], req["tokens"]
            width = self.identity["width"]
            _prefill_rows(pos, tokens, self.identity["context"], _prefill_limit(width, self.identity["prefill"]))
            seg_lo, seg_hi = self.segments[seg]
            if seg_lo == 0:
                require(req["hidden"] == "-", "invalid hidden-state encoding")
                hidden = "-"
            else:
                hidden = valid_hidden(req["hidden"], len(tokens) * width)
        elif op == "batch_prefill":
            require(req.keys() == common | {"id", "seg", "pos", "tokens", "hidden"} and "batch_prefill" in self.identity,
                    "invalid batch_prefill request")
            seg = exact_int(req["seg"], 0, len(self.segments) - 1)
            pos, tokens = req["pos"], req["tokens"]
            _prefill_rows(pos, tokens, self.identity["context"], self.identity["batch_prefill"])
            seg_lo, seg_hi = self.segments[seg]
            if seg_lo == 0:
                require(req["hidden"] == "-", "invalid hidden-state encoding")
                hidden = "-"
            else:
                raw_size = len(tokens) * self.identity["width"] if getattr(self.native, "batch_bytes", False) else None
                hidden = valid_batch_hidden(req["hidden"], raw_size)
        elif op == "verify":
            require(req.keys() == common | {"id", "seg", "pos", "tokens", "hidden"} and self.identity.get("verify") is True,
                    "invalid verify request")
            seg = exact_int(req["seg"], 0, len(self.segments) - 1)
            pos, tokens = req["pos"], req["tokens"]
            width = self.identity["width"]
            _prefill_rows(pos, tokens, self.identity["context"], _prefill_limit(width, self.identity.get("prefill", 1)))
            seg_lo, seg_hi = self.segments[seg]
            if seg_lo == 0:
                require(req["hidden"] == "-", "invalid hidden-state encoding")
                hidden = "-"
            else:
                hidden = valid_hidden(req["hidden"], len(tokens) * width)
        elif op == "verify_commit":
            require(req.keys() == common | {"id", "seg", "pos", "tokens", "hidden"}
                    and self.identity.get("verify_commit") is True,
                    "invalid verify_commit request")
            seg = exact_int(req["seg"], 0, len(self.segments) - 1)
            pos, tokens = req["pos"], req["tokens"]
            width = self.identity["width"]
            _prefill_rows(pos, tokens, self.identity["context"], _prefill_limit(width, self.identity.get("prefill", 1)))
            seg_lo, seg_hi = self.segments[seg]
            require(seg_hi == self.layers, "verify_commit requires final stage")
            if seg_lo == 0:
                require(req["hidden"] == "-", "invalid hidden-state encoding")
                hidden = "-"
            else:
                hidden = valid_hidden(req["hidden"], len(tokens) * width)
        elif op == "commit":
            require(req.keys() == common | {"id", "seg", "keep"} and self.identity.get("verify") is True,
                    "invalid commit request")
            seg = exact_int(req["seg"], 0, len(self.segments) - 1)
            keep = exact_int(req["keep"], 1, MAX_PREFILL)
        else:
            require(op in ("reset", "release"), "unknown operation")
            require(req.keys() == common | {"id"}, "invalid reset or release request")
        with self._placement_cond:
            if op in ("verify", "verify_commit", "step", "step_seg"):
                while self._placement_waiters > 0 and not any(self.pending_verify) and not self.poisoned:
                    self._placement_cond.wait(timeout=0.05)
            expired = self.owner is not None and self.clock() >= self.lease_until
            if op == "heartbeat":
                require(sid == self.owner and not expired and not self.recovery_failed,
                        "session does not own a live worker lease")
                self._renew()
                return {"alive": True}
            sequence = exact_int(req.get("id"), 0, 2**63 - 1)
            # A successful release replay is safe even with no owner. No
            # cached reply or stale heartbeat may resurrect an expired owner.
            if self.last_request == req:
                if self.owner == sid:
                    if not expired:
                        if not self.recovery_failed:
                            self._renew()
                        return self.last_response
                    if op in ("step", "step_seg", "prefill", "batch_prefill", "verify", "verify_commit", "commit", "sampler"):
                        # The step already consumed this sequence. Let the
                        # old coordinator release it without reviving the lease.
                        return {"error": "worker lease expired", "consumed": True}
                if op == "release" and self.owner is None:
                    return self.last_response
            if op == "open":
                require(sequence == 0 and sid not in self.retired and
                        (self.owner is None or (expired and sid != self.owner)),
                        "worker already owned or invalid open")
                require(not self.recovery_failed, "worker restart required")
                if expired:
                    # STEP, RESET, and takeover all hold this lock. A lease
                    # can't expire under a new owner while a native step is
                    # still in flight. Never hand out uncleared KV state.
                    require(self._reset_native(), "worker takeover reset failed; worker restart required")
                    self._clear_owner()
                require(not self.poisoned, "worker requires restart")
                self.owner = sid
                self._generation += 1
                self.pos = 0
                self.seg_pos = [0] * len(self.segments)
                self.pending_verify = [0] * len(self.segments)
                self._placement_cond.notify_all()
                response = {"opened": True}
            else:
                require(sid == self.owner, "session does not own worker")
                # Cleanup can relinquish an expired lease, but can never
                # reset the new owner's state after a takeover.
                require(not expired or op == "release", "worker lease expired")
                require(not self.recovery_failed, "worker restart required")
                require(sequence == self.last_id + 1, "stale or out-of-order request")
                if op == "step":
                    require(not self.poisoned, "worker stage poisoned, reset required")
                    require(pos == self.pos, "wrong token position")
                    try:
                        tok_out = exact_int(self.native.step(pos, token, hidden), 0, MAX_TOKEN)
                        response = {"token": tok_out}
                        dr = getattr(self.native, "last_mtp_drafts", None)
                        if isinstance(dr, (list, tuple)) and dr:
                            response["drafts"] = list(dr)
                    except (StageError, ValueError):
                        self.poisoned = True
                        response = {"error": "native step failed; reset or restart required", "consumed": True}
                    else:
                        self.pos += 1
                        self.seg_pos[0] = self.pos
                elif op == "step_seg":
                    require(not self.poisoned, "worker stage poisoned, reset required")
                    require(pos == self.seg_pos[seg], "wrong token position")
                    emits_token = (seg_hi == self.layers)
                    try:
                        out = self.native.step_segment(seg, pos, token, hidden, emits_token=emits_token)
                        if emits_token:
                            response = {"token": exact_int(out, 0, MAX_TOKEN)}
                            dr = getattr(self.native, "last_mtp_drafts", None)
                            if dr:
                                response["drafts"] = list(dr)
                        else:
                            response = {"hidden": valid_hidden(out, self.identity["width"])}
                    except (StageError, ValueError):
                        self.poisoned = True
                        response = {"error": "native step failed; reset or restart required", "consumed": True}
                    else:
                        self.seg_pos[seg] += 1
                        if seg == 0:
                            self.pos = self.seg_pos[0]
                elif op == "sampler":
                    require(not self.poisoned and pos == self.seg_pos[-1], "wrong sampler position")
                    try:
                        self.native.configure_sampler(pos, settings)
                    except (StageError, ValueError):
                        self.poisoned = True
                        response = {"error": "native sampler failed; reset or restart required", "consumed": True}
                    else:
                        response = {"configured": True}
                elif op == "prefill":
                    require(not self.poisoned and pos == self.seg_pos[seg] and self.pending_verify[seg] == 0,
                            "wrong prefill position")
                    try:
                        out = self.native.prefill_segment(seg, pos, tokens, hidden, emits_token=seg_hi == self.layers)
                        if seg_hi == self.layers:
                            require(out == "-", "invalid native prefill reply")
                        else:
                            out = valid_hidden(out, len(tokens) * self.identity["width"])
                    except (StageError, ValueError):
                        self.poisoned = True
                        response = {"error": "native prefill failed; reset or restart required", "consumed": True}
                    else:
                        response = {"hidden": out}
                        self.seg_pos[seg] += len(tokens)
                        if seg == 0:
                            self.pos = self.seg_pos[0]
                elif op == "batch_prefill":
                    require(not self.poisoned and pos == self.seg_pos[seg] and self.pending_verify[seg] == 0,
                            "wrong batch_prefill position")
                    try:
                        out = self.native.batch_prefill_segment(seg, pos, tokens, hidden, emits_token=seg_hi == self.layers)
                        if seg_hi == self.layers:
                            require(out == "-", "invalid native batch prefill reply")
                        else:
                            out = valid_batch_hidden(out)
                    except (StageError, ValueError):
                        self.poisoned = True
                        response = {"error": "native batch prefill failed; reset or restart required", "consumed": True}
                    else:
                        response = {"hidden": out}
                        self.seg_pos[seg] += len(tokens)
                        if seg == 0:
                            self.pos = self.seg_pos[0]
                elif op == "verify":
                    require(not self.poisoned and pos == self.seg_pos[seg] and self.pending_verify[seg] == 0,
                            "wrong verify position")
                    emits_token = (seg_hi == self.layers)
                    try:
                        out = self.native.verify_segment(seg, pos, tokens, hidden, emits_token=emits_token)
                        if emits_token:
                            response = {"tokens": [exact_int(t, 0, MAX_TOKEN) for t in out]}
                        else:
                            response = {"hidden": valid_hidden(out, len(tokens) * self.identity["width"])}
                    except (StageError, ValueError):
                        self.poisoned = True
                        response = {"error": "native verify failed; reset or restart required", "consumed": True}
                    else:
                        self.pending_verify[seg] = len(tokens)
                elif op == "verify_commit":
                    require(not self.poisoned and pos == self.seg_pos[seg] and self.pending_verify[seg] == 0,
                            "wrong verify_commit position")
                    try:
                        picks, keep = self.native.verify_commit_segment(seg, pos, tokens, hidden)
                        response = {"tokens": [exact_int(t, 0, MAX_TOKEN) for t in picks], "keep": keep}
                        dr = getattr(self.native, "last_mtp_drafts", None)
                        if isinstance(dr, (list, tuple)) and dr:
                            response["drafts"] = list(dr)
                    except (StageError, ValueError):
                        self.poisoned = True
                        response = {"error": "native verify_commit failed; reset or restart required", "consumed": True}
                    else:
                        self.seg_pos[seg] += keep
                        if seg == 0:
                            self.pos = self.seg_pos[0]
                elif op == "commit":
                    require(not self.poisoned and 1 <= keep <= self.pending_verify[seg], "wrong commit count")
                    try:
                        new_pos = self.native.commit_segment(seg, keep)
                    except (StageError, ValueError):
                        self.poisoned = True
                        response = {"error": "native commit failed; reset or restart required", "consumed": True}
                    else:
                        self.seg_pos[seg] = new_pos
                        self.pending_verify[seg] = 0
                        if seg == 0:
                            self.pos = self.seg_pos[0]
                        response = {"pos": new_pos}
                        dr = getattr(self.native, "last_mtp_drafts", None)
                        if isinstance(dr, (list, tuple)) and dr:
                            response["drafts"] = list(dr)
                        if self._placement_waiters > 0 and not any(self.pending_verify):
                            self._placement_cond.notify_all()
                elif op in ("reset", "release"):
                    if not self._reset_native():
                        response = {"error": "worker reset failed; worker restart required", "consumed": True}
                    else:
                        if op == "release":
                            self._clear_owner()
                        response = {"reset": True}
                    self._placement_cond.notify_all()
            self.last_id = sequence
            self.last_request, self.last_response = dict(req), response
            if self.owner is not None and not self.recovery_failed:
                self._renew()
            return response


class _WorkerPeerDiagnostics:
    def __init__(self):
        self.lock = threading.Lock()
        self.counts = {}

    def record(self, operation, exc):
        if os.environ.get("BASALAMA_STAGE_TRACE") != "1" or sys.stderr is None:
            return
        if operation == "request_handle":
            reason = "handler"
        elif isinstance(exc, _PeerAuthError):
            reason = "authentication"
        elif isinstance(exc, (_PeerFrameError, json.JSONDecodeError, UnicodeDecodeError)):
            reason = "framing"
        elif isinstance(exc, (_PeerFrameTimeout, TimeoutError)):
            reason = "timeout"
        elif isinstance(exc, EOFError):
            reason = "eof"
        elif isinstance(exc, OSError):
            reason = "socket"
        else:
            reason = "handler"
        identity = (operation, reason)
        with self.lock:
            # Keep a failing peer from flooding the worker's local log.
            count = self.counts.get(identity, 0)
            if count >= 4:
                return
            self.counts[identity] = count + 1
        try:
            mark(f"worker_peer_{operation}", reason)
        except Exception:
            # An optional diagnostic must not escape the connection handler.
            pass


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        server = self.server
        nonce = secrets.token_bytes(32)
        operation = "socket_setup"
        sent_reply = False
        try:
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            operation = "challenge_send"
            frame_write(self.request, nonce, server.timeout)
            # Per-connection counters also prevent replay on an active socket.
            for index in range(2**63):
                tag = struct.pack("!Q", index)
                operation = "request_read"
                request = signed_read(self.request, server.key, nonce, b"Q" + tag, server.timeout)
                operation = "request_handle"
                try:
                    response = server.worker.handle(request)
                except StageError as exc:
                    response = {"error": str(exc)}
                operation = "response_send"
                signed_send(self.request, response, server.key, nonce, b"A" + tag, server.timeout)
                sent_reply = True
        except (OSError, EOFError, StageError, ValueError) as exc:
            # A clean close between completed requests is not a protocol error.
            if not (sent_reply and operation == "request_read"
                    and isinstance(exc, _PeerEOF) and exc.at_frame_boundary):
                server._peer_diagnostics.record(operation, exc)


class WorkerLink:
    """Authenticated calls reach this boundary before any model-specific operation."""

    def __init__(self, adapter=None):
        self.adapter = adapter

    def handle(self, req):
        adapter = self.adapter
        if req.get("op") == "hello":
            nonce = req.get("challenge")
            require(req.keys() == {"op", "protocol", "challenge"}
                    and type(req["protocol"]) is int and isinstance(nonce, str)
                    and len(nonce) == 64 and all(c in "0123456789abcdef" for c in nonce),
                    "invalid probe")
            return {"protocol": LINK_PROTOCOL, "challenge": nonce,
                    "model_ready": adapter is not None and adapter.model_ready()}
        require(adapter is not None, "model not ready")
        if req.get("op") == "describe":
            require(adapter.model_ready(), "model not ready")
        return adapter.handle(req)


class WorkerServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def verify_request(self, request, client_address):
        if self.allowed_host is None:
            return True
        if isinstance(self.allowed_host, (set, frozenset, tuple, list)):
            return client_address[0] in self.allowed_host
        return client_address[0] == self.allowed_host

    def __init__(self, address, worker, key, timeout=130, *, allowed_host=None):
        require(bool(key) or ipaddress.ip_address(address[0]).is_loopback,
                "non-loopback bind requires authentication key")
        if worker is None:
            require(bool(allowed_host) and len(key) >= 32, "probe worker requires a configured front and key")
        self.allowed_host = allowed_host
        self.worker, self.key, self.timeout = WorkerLink(worker), key, timeout
        self.connections = threading.BoundedSemaphore(8)
        self._peer_diagnostics = _WorkerPeerDiagnostics()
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
        self.connected_once = False

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def call(self, req):
        if req.get("op") == "describe":
            with phase("peer_describe"):
                return self._exchange(req, describe=True)
        return self._exchange(req)

    def _exchange(self, req, *, describe=False):
        # Retry only the identical request on transport failure. Worker
        # remembers the last completed operation, including actual failures.
        failure = None
        attempts = 1 if req.get("op") == "hello" else 2
        for _ in range(attempts):
            try:
                if self.sock is None:
                    with phase("peer_connect"):
                        self.sock = socket.create_connection(self.address, timeout=self.timeout)
                    if not self.connected_once:
                        mark("first_peer_connection", "done")
                        self.connected_once = True
                    self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    with phase("peer_challenge"):
                        self.nonce = frame_read(self.sock, 32, self.timeout)
                        if len(self.nonce) != 32:
                            raise _PeerFrameError("invalid peer challenge")
                    self.index = 0
                tag = struct.pack("!Q", self.index)
                if describe:
                    with phase("peer_describe_send"):
                        signed_send(self.sock, req, self.key, self.nonce, b"Q" + tag, self.timeout)
                    with phase("peer_describe_reply"):
                        value = signed_read(self.sock, self.key, self.nonce, b"A" + tag, self.timeout)
                else:
                    signed_send(self.sock, req, self.key, self.nonce, b"Q" + tag, self.timeout)
                    value = signed_read(self.sock, self.key, self.nonce, b"A" + tag, self.timeout)
                self.index += 1
                break
            except (OSError, EOFError, ValueError, StageError) as exc:
                failure = exc
                self.close()
            except BaseException:
                # The in-flight request might have reached the worker.
                # Resolve it later on a fresh frame counter, never this socket.
                self.close()
                raise
        else:
            raise StageError("peer outcome uncertain: " + str(failure)) from failure
        return value


def _peer_shape(row, expected, width):
    allow_any_model = expected.get("model") is None
    strict_expected = {k: v for k, v in expected.items() if not (allow_any_model and k == "model")}
    required_keys = set(expected) | {"width"}
    require(type(row) is dict and required_keys <= row.keys()
            and row.keys() <= required_keys | {"sampler", "prefill", "verify", "batch_prefill", "mtp_draft_max", "verify_commit"}
            and all(type(row[k]) is type(v) and row[k] == v for k, v in strict_expected.items()),
            "model or topology mismatch")
    if allow_any_model:
        require(isinstance(row.get("model"), str) and bool(row["model"].strip()), "model or topology mismatch")
    peer_width = row["width"]
    require(type(peer_width) is int and 1 <= peer_width <= MAX_ROW and (width is None or peer_width == width),
            "model or topology mismatch")
    require("sampler" not in row or row["sampler"] is True, "invalid peer sampler capability")
    require("verify" not in row or row["verify"] is True, "invalid peer verify capability")
    require("verify_commit" not in row or row["verify_commit"] is True, "invalid peer verify_commit capability")
    if "prefill" in row:
        exact_int(row["prefill"], 2, MAX_PREFILL)
    if "batch_prefill" in row:
        exact_int(row["batch_prefill"], 32, 2048)
    if "mtp_draft_max" in row:
        exact_int(row["mtp_draft_max"], 1, MAX_PREFILL)


def validate_peer_description(row, *, model, layers, cut, context, width=None):
    """Check the signed v1 contract, optionally against the live front width."""
    expected = dict(protocol=1, model=model, layers=layers, cut=cut, lo=cut, hi=layers, context=context)
    _peer_shape(row, expected, width)


def validate_peer_segments(row, *, model, layers, segments, context, width=None):
    """Check a v2 multi-segment (or arbitrary-range) worker description."""
    expected_segs = [[int(lo), int(hi)] for lo, hi in segments]
    expected = dict(protocol=2, model=model, layers=layers, segments=expected_segs, context=context)
    _peer_shape(row, expected, width)


class PipelinePeer:
    """Session-owning client for one remote PC in an N-PC / multi-segment pipeline."""
    def __init__(self, peer, model, layers, segments, context, width=None):
        self.peer = peer
        self.segments = [(int(lo), int(hi)) for lo, hi in segments]
        expected = peer.call({"op": "describe"})
        validate_peer_segments(expected, model=model, layers=layers, segments=self.segments,
                               context=context, width=width)
        self.width = expected["width"]
        self.context = expected["context"]
        self.sampler = expected.get("sampler", False)
        self.prefill = expected.get("prefill", 1)
        self.verify = expected.get("verify", False)
        self.batch_prefill = expected.get("batch_prefill", 0)
        self.mtp_draft_max = expected.get("mtp_draft_max", 0)
        self.verify_commit = expected.get("verify_commit", False)
        self.last_mtp_drafts = []
        self.session = secrets.token_hex(16)
        self.sequence = 0
        self.pending = None
        self.closed = False
        try:
            reply = self._op("open", identity=expected)
            require(reply.keys() == {"opened"} and reply["opened"] is True, "invalid worker open reply")
        except BaseException:
            try:
                self._sync()
                if self.sequence:
                    self._op("release")
            except (StageError, ValueError, OSError):
                pass
            raise

    def _op(self, op, **data):
        require(self.pending is None, "previous worker request unresolved")
        self.pending = dict(op=op, session=self.session, id=self.sequence, **data)
        return self._sync()

    def _sync(self):
        if self.pending is None:
            return None
        request = self.pending
        value = self.peer.call(request)
        require(type(value) is dict, "invalid worker reply")
        if "error" not in value or value.get("consumed") is True:
            self.sequence = request["id"] + 1
        self.pending = None
        if "error" in value:
            raise StageError(value["error"])
        return value

    def step_segment(self, seg_idx, pos, token, hidden="-", *, emits_token=False):
        require(not self.closed, "session closed")
        value = self._op("step_seg", seg=seg_idx, pos=pos, token=token, hidden=hidden)
        if emits_token:
            require("token" in value and value.keys() <= {"token", "drafts"}, "invalid worker step reply")
            raw_dr = value.get("drafts")
            self.last_mtp_drafts = ([exact_int(t, 0, MAX_TOKEN) for t in raw_dr]
                                    if isinstance(raw_dr, list) else [])
            return exact_int(value["token"], 0, MAX_TOKEN)
        require(value.keys() == {"hidden"}, "invalid worker step reply")
        self.last_mtp_drafts = []
        return valid_hidden(value["hidden"], self.width)

    def configure_sampler(self, pos, settings):
        require(self.sampler, SAMPLER_UNAVAILABLE)
        require(self._op("sampler", pos=pos, settings=settings) == {"configured": True}, "invalid sampler reply")

    def prefill_segment(self, seg_idx, pos, tokens, hidden="-", *, emits_token=False):
        value = self._op("prefill", seg=seg_idx, pos=pos, tokens=tokens, hidden=hidden)
        return _prefill_reply(value, len(tokens), self.width, emits_token)

    def batch_prefill_segment(self, seg_idx, pos, tokens, hidden="-", *, emits_token=False):
        require(self.batch_prefill >= 32, "worker does not support batched prefill")
        value = self._op("batch_prefill", seg=seg_idx, pos=pos, tokens=tokens, hidden=hidden)
        require(value.keys() == {"hidden"}, "invalid worker batch prefill reply")
        if emits_token:
            require(value["hidden"] == "-", "invalid worker batch prefill reply")
            return "-"
        return valid_batch_hidden(value["hidden"])

    def verify_segment(self, seg_idx, pos, tokens, hidden="-", *, emits_token=False):
        require(self.verify, "worker does not support speculative verify")
        value = self._op("verify", seg=seg_idx, pos=pos, tokens=tokens, hidden=hidden)
        if emits_token:
            require(value.keys() == {"tokens"} and type(value["tokens"]) is list
                    and len(value["tokens"]) == len(tokens), "invalid worker verify reply")
            return [exact_int(t, 0, MAX_TOKEN) for t in value["tokens"]]
        require(value.keys() == {"hidden"}, "invalid worker verify reply")
        return valid_hidden(value["hidden"], len(tokens) * self.width)

    def verify_commit_segment(self, seg_idx, pos, tokens, hidden="-"):
        require(self.verify_commit, "worker does not support fused verify_commit")
        value = self._op("verify_commit", seg=seg_idx, pos=pos, tokens=tokens, hidden=hidden)
        require("tokens" in value and "keep" in value and value.keys() <= {"tokens", "keep", "drafts"}
                and type(value["tokens"]) is list and len(value["tokens"]) == len(tokens),
                "invalid worker verify_commit reply")
        keep = exact_int(value["keep"], 1, len(tokens))
        raw_dr = value.get("drafts")
        self.last_mtp_drafts = ([exact_int(t, 0, MAX_TOKEN) for t in raw_dr]
                                if isinstance(raw_dr, list) else [])
        return [exact_int(t, 0, MAX_TOKEN) for t in value["tokens"]], keep

    def commit_segment(self, seg_idx, keep):
        require(self.verify, "worker does not support speculative commit")
        value = self._op("commit", seg=seg_idx, keep=keep)
        require("pos" in value and value.keys() <= {"pos", "drafts"}, "invalid worker commit reply")
        raw_dr = value.get("drafts")
        self.last_mtp_drafts = ([exact_int(t, 0, MAX_TOKEN) for t in raw_dr]
                                if isinstance(raw_dr, list) else [])
        return exact_int(value["pos"], 0, self.context)

    def reset(self, release=False):
        if self.closed:
            return
        target = "release" if release else "reset"
        recovered = None
        if self.pending:
            pending_op = self.pending["op"]
            try:
                reply = self._sync()
            except StageError:
                if self.pending or pending_op in ("reset", "release"):
                    raise
            else:
                if pending_op == target or pending_op == "release":
                    recovered = pending_op, reply
        ack_op, reply = recovered if recovered is not None else (target, self._op(target))
        require(reply.keys() == {"reset"} and reply["reset"] is True, "invalid worker reset reply")
        self.closed = ack_op == "release"


def _prefill_reply(value, count, width, emits_token):
    require(value.keys() == {"hidden"}, "invalid worker prefill reply")
    if emits_token:
        require(value["hidden"] == "-", "invalid worker prefill reply")
        return "-"
    return valid_hidden(value["hidden"], count * width)


def _lookup_draft(history, k):
    """Suffix n-gram lookup drafter: match longest suffix (4 down to 2) in token history and propose up to k tokens."""
    n = len(history)
    if k <= 0 or n < 3:
        return []
    for ngram in (4, 3, 2):
        if n < ngram + 1:
            continue
        needle = history[n - ngram :]
        # Search backwards for the most recent occurrence before the tail.
        limit = n - ngram - 1
        start = max(0, limit - 4096)
        for i in range(limit, start - 1, -1):
            if history[i : i + ngram] == needle:
                draft_start = i + ngram
                draft_end = min(draft_start + k, n - 1)
                if draft_end > draft_start:
                    return list(history[draft_start:draft_end])
    return []


def _generate(coordinator, prompt, count, stop, check_cancel, sampling, *,
              spec_lookup=False, draft_target=4, draft_stats=None):
    require(bool(prompt) and coordinator.pos == 0, "reset required before new prompt")
    exact_int(count, 1, coordinator.context - len(prompt) + 1)
    if sampling is not None:
        require(coordinator.sampler, SAMPLER_UNAVAILABLE)
    pos, end = 0, len(prompt) - 1
    bp_limit = getattr(coordinator, "batch_prefill_limit", 0)
    if bp_limit >= 32 and end > bp_limit and getattr(coordinator, "overlap_prefill", False):
        coordinator.prefill_batches(prompt, end, check_cancel)
        pos = coordinator.pos
    while pos < end:
        if check_cancel:
            check_cancel()
        rem = end - pos
        if bp_limit >= 32 and rem >= 32:
            n = min(bp_limit, rem)
            coordinator.batch_prefill(prompt[pos:pos + n])
            pos += n
            continue
        n = min(coordinator.prefill_limit, rem)
        if n <= 1:
            coordinator.step(prompt[pos])
        else:
            coordinator.prefill(prompt[pos:pos + n])
        pos += n
    if check_cancel:
        check_cancel()
    if sampling is not None:
        coordinator.configure_sampler(sampling)
    predicted = coordinator.step(prompt[-1])
    mtp_cap = getattr(coordinator, "mtp_draft_max", 0)
    use_spec = bool((spec_lookup or mtp_cap >= 1) and getattr(coordinator, "verify_capable", False)
                    and coordinator.prefill_limit >= 2)
    if not use_spec:
        for index in range(count):
            yield predicted
            if predicted in stop or index + 1 == count:
                break
            if check_cancel:
                check_cancel()
            predicted = coordinator.step(predicted)
        return

    # Dynamic speculative target: when neural MTP is active and user didn't cap draft_target,
    # let MTP's own DraftCumAdapt gate the chain up to min(mtp_cap, 5); lookup defaults to 4.
    if draft_target is None:
        mtp_cap_limit = min(mtp_cap, coordinator.prefill_limit - 1, 5) if mtp_cap >= 1 else 4
        lookup_cap = min(4, coordinator.prefill_limit - 1, 15)
    else:
        mtp_cap_limit = min(max(1, int(draft_target)), coordinator.prefill_limit - 1, 15)
        lookup_cap = mtp_cap_limit
    cur_target = lookup_cap
    low_streak = 0
    history = list(prompt) + [predicted]
    emitted = 1
    yield predicted
    if predicted in stop or emitted >= count:
        return

    total_offered = 0
    total_accepted = 0
    total_windows = 0
    pos_counts = []  # [[accepted, offered], ...]

    while emitted < count:
        if check_cancel:
            check_cancel()
        rem_ctx = coordinator.context - coordinator.pos
        rem_out = count - emitted
        k_max = min(mtp_cap_limit, rem_ctx - 1, rem_out - 1)
        raw_mtp_dr = getattr(coordinator, "last_mtp_drafts", None)
        mtp_dr = list(raw_mtp_dr) if isinstance(raw_mtp_dr, (list, tuple)) else []
        if mtp_dr and k_max >= 1:
            drafts = mtp_dr[:k_max]
            if spec_lookup:
                lk_cap = min(cur_target, k_max)
                if len(drafts) < lk_cap:
                    extra = _lookup_draft(history + drafts, lk_cap - len(drafts))
                    if extra:
                        drafts = drafts + extra
        elif spec_lookup:
            k = min(cur_target, rem_ctx - 1, rem_out - 1)
            drafts = _lookup_draft(history, k) if k >= 1 else []
        else:
            drafts = []
        if not drafts:
            predicted = coordinator.step(predicted)
            history.append(predicted)
            emitted += 1
            yield predicted
            if predicted in stop or emitted >= count:
                break
            continue

        window = [predicted] + drafts
        if hasattr(coordinator, "verify_and_commit") and getattr(coordinator, "verify_commit_capable", False):
            picks, keep = coordinator.verify_and_commit(window)
            acc = keep - 1
        else:
            picks = coordinator.verify(window)
            acc = 0
            for i, d_tok in enumerate(drafts):
                if picks[i] == d_tok:
                    acc += 1
                else:
                    break
            keep = acc + 1
            coordinator.commit(keep)

        offered_now = len(drafts)
        total_offered += offered_now
        total_accepted += acc
        total_windows += 1
        while len(pos_counts) < offered_now:
            pos_counts.append([0, 0])
        for j in range(offered_now):
            pos_counts[j][1] += 1
            if j < acc:
                pos_counts[j][0] += 1

        # Adaptive target adjustment for lookup fallback
        if acc == offered_now:
            low_streak = 0
            cur_target = min(lookup_cap, cur_target + 1)
        elif acc == 0:
            low_streak += 1
            if low_streak >= 2:
                cur_target = max(1, cur_target - 1)
                low_streak = 0
        else:
            low_streak = 0
            if cur_target < lookup_cap and acc * 2 >= offered_now:
                cur_target = min(lookup_cap, cur_target + 1)

        if draft_stats is not None and total_offered > 0:
            verified_counts = [{"accepted": a, "offered": o} for a, o in pos_counts if o > 0]
            draft_stats.clear()
            draft_stats.update(
                draft_n=total_offered,
                draft_n_accepted=total_accepted,
                draft_n_rejected=total_offered - total_accepted,
                draft_verif_steps=total_windows,
                draft_decode_windows=total_windows,
                draft_mean_len=total_accepted / total_windows,
                draft_proposed_per_window=total_offered / total_windows,
                draft_accepted_per_window=total_accepted / total_windows,
                draft_metric_scope="aggregate",
                draft_position_counts=verified_counts,
                draft_acc_per_pos=[p["accepted"] / p["offered"] for p in verified_counts],
            )

        out_tokens = picks[:keep]
        stopped = False
        for tok in out_tokens:
            history.append(tok)
            emitted += 1
            predicted = tok
            yield tok
            if tok in stop or emitted >= count:
                stopped = True
                break
        if stopped:
            break


class PipelineCoordinator:
    """Multi-PC / multi-segment pipeline supporting arbitrary order and grouped same-PC segments (e.g. 1-2-3-1, 1-2-1-3)."""
    def __init__(self, steps, layers, context, width):
        require(bool(steps) and layers > 0 and context > 0 and 0 < width <= MAX_ROW, "invalid pipeline")
        cursor = 0
        for _ep, _seg, lo, hi in steps:
            require(lo == cursor and lo < hi <= layers, "pipeline segments must cover [0, layers) contiguously")
            cursor = hi
        require(cursor == layers, "pipeline segments must cover [0, layers) contiguously")
        self.steps = list(steps)
        self.layers = layers
        self.context = context
        self.width = width
        self.pos = 0
        self.poisoned = False
        self.closed = False
        self._unique_endpoints = []
        seen = set()
        for ep, *_ in self.steps:
            if id(ep) not in seen:
                seen.add(id(ep))
                self._unique_endpoints.append(ep)
        self.sampler = getattr(self.steps[-1][0], "sampler", False) is True
        caps = (getattr(ep, "prefill", 1) for ep in self._unique_endpoints)
        self.prefill_limit = _prefill_limit(width, min(cap if type(cap) is int else 1 for cap in caps))
        self.verify_capable = all(getattr(ep, "verify", False) is True for ep in self._unique_endpoints)
        bp_caps = [getattr(ep, "batch_prefill", 0) for ep in self._unique_endpoints]
        self.batch_prefill_limit = min(c if type(c) is int else 0 for c in bp_caps) if bp_caps else 0
        self.mtp_draft_max = getattr(self.steps[-1][0], "mtp_draft_max", 0)
        self.verify_commit_capable = bool(self.verify_capable and getattr(self.steps[-1][0], "verify_commit", False) is True)
        self.last_mtp_drafts = []

    def configure_sampler(self, settings):
        self.steps[-1][0].configure_sampler(self.pos, settings)

    def batch_prefill(self, tokens):
        require(not self.closed and not self.poisoned and self.batch_prefill_limit >= 32,
                "session closed, poisoned, or batch_prefill unsupported")
        _prefill_rows(self.pos, tokens, self.context, self.batch_prefill_limit)
        hidden = "-"
        try:
            for ep, seg_idx, _, hi in self.steps:
                hidden = ep.batch_prefill_segment(seg_idx, self.pos, tokens, hidden, emits_token=hi == self.layers)
        except BaseException:
            self.poisoned = True
            raise
        self.pos += len(tokens)

    def verify(self, tokens):
        require(not self.closed and not self.poisoned and self.verify_capable, "session closed, poisoned, or verify unsupported")
        _prefill_rows(self.pos, tokens, self.context, self.prefill_limit)
        hidden = "-"
        try:
            for ep, seg_idx, _, hi in self.steps:
                emits_token = (hi == self.layers)
                out = ep.verify_segment(seg_idx, self.pos, tokens, hidden, emits_token=emits_token)
                if emits_token:
                    result = [exact_int(t, 0, MAX_TOKEN) for t in out]
                else:
                    hidden = valid_hidden(out, len(tokens) * self.width)
        except BaseException:
            self.poisoned = True
            raise
        return result

    def verify_and_commit(self, tokens):
        require(not self.closed and not self.poisoned and self.verify_commit_capable,
                "session closed, poisoned, or verify_commit unsupported")
        _prefill_rows(self.pos, tokens, self.context, self.prefill_limit)
        hidden = "-"
        try:
            for ep, seg_idx, _, hi in self.steps:
                if hi == self.layers:
                    picks, keep = ep.verify_commit_segment(seg_idx, self.pos, tokens, hidden)
                    raw_dr = getattr(ep, "last_mtp_drafts", None)
                    self.last_mtp_drafts = list(raw_dr) if isinstance(raw_dr, (list, tuple)) else []
                else:
                    hidden = valid_hidden(
                        ep.verify_segment(seg_idx, self.pos, tokens, hidden, emits_token=False),
                        len(tokens) * self.width,
                    )
            for ep, seg_idx, _, hi in self.steps:
                if hi != self.layers:
                    if getattr(ep, "commit_piggyback", False) and hasattr(ep, "defer_commit_segment"):
                        ep.defer_commit_segment(seg_idx, keep)
                    else:
                        ep.commit_segment(seg_idx, keep)
        except BaseException:
            self.poisoned = True
            raise
        self.pos += keep
        return picks, keep

    def flush_commits(self):
        for ep in self._unique_endpoints:
            flush = getattr(ep, "flush_deferred_commits", None)
            if callable(flush):
                flush()

    def commit(self, keep):
        require(not self.closed and not self.poisoned and self.verify_capable, "session closed, poisoned, or commit unsupported")
        exact_int(keep, 1, self.prefill_limit)
        try:
            for ep, seg_idx, _, _ in self.steps:
                ep.commit_segment(seg_idx, keep)
            raw_dr = getattr(self.steps[-1][0], "last_mtp_drafts", None)
            self.last_mtp_drafts = list(raw_dr) if isinstance(raw_dr, (list, tuple)) else []
        except BaseException:
            self.poisoned = True
            raise
        self.pos += keep

    def prefill(self, tokens):
        require(not self.closed and not self.poisoned, "session closed or poisoned")
        _prefill_rows(self.pos, tokens, self.context, self.prefill_limit)
        hidden = "-"
        try:
            for ep, seg_idx, _, hi in self.steps:
                hidden = ep.prefill_segment(seg_idx, self.pos, tokens, hidden, emits_token=hi == self.layers)
        except BaseException:
            self.poisoned = True
            raise
        self.pos += len(tokens)

    def step(self, token):
        require(not self.closed and not self.poisoned, "session closed or poisoned")
        exact_int(self.pos, 0, self.context - 1)
        exact_int(token, 0, MAX_TOKEN)
        hidden = "-"
        try:
            for ep, seg_idx, lo, hi in self.steps:
                emits_token = (hi == self.layers)
                out = ep.step_segment(seg_idx, self.pos, token, hidden, emits_token=emits_token)
                if emits_token:
                    result = exact_int(out, 0, MAX_TOKEN)
                    raw_dr = getattr(ep, "last_mtp_drafts", None)
                    self.last_mtp_drafts = list(raw_dr) if isinstance(raw_dr, (list, tuple)) else []
                else:
                    hidden = valid_hidden(out, self.width)
        except BaseException:
            self.poisoned = True
            raise
        self.pos += 1
        return result

    def reset(self, release=False):
        require(not self.closed, "session already closed")
        self.poisoned = True
        errors = []
        for ep in self._unique_endpoints:
            try:
                if isinstance(ep, PipelinePeer):
                    ep.reset(release=release)
                else:
                    ep.reset()
            except (ValueError, StageError, OSError) as exc:
                errors.append(str(exc))
        if release:
            self.closed = True
        require(not errors, "; ".join(errors))
        self.pos = 0
        self.poisoned = False

    def generate(self, prompt, count, stop=(), *, check_cancel=None, sampling=None,
                 spec_lookup=False, draft_target=4, draft_stats=None):
        self._t_front_v = self._t_rear_rpc = self._t_front_c = 0.0
        self._t_win_n = 0
        try:
            yield from _generate(self, prompt, count, stop, check_cancel, sampling,
                                 spec_lookup=spec_lookup, draft_target=draft_target, draft_stats=draft_stats)
        finally:
            if not self.poisoned and not self.closed:
                try:
                    self.flush_commits()
                except BaseException:
                    self.poisoned = True
            if self._t_win_n > 0:
                n = self._t_win_n
                fv = self._t_front_v * 1000.0 / n
                rr = self._t_rear_rpc * 1000.0 / n
                fc = self._t_front_c * 1000.0 / n
                print(
                    f"[basalama-split] {n} windows: front_verify={fv:.1f}ms, rear_rpc+mtp={rr:.1f}ms, "
                    f"front_commit={fc:.1f}ms, total={fv+rr+fc:.1f}ms/win",
                    flush=True,
                )


class Coordinator:
    def __init__(self, native, peer, model, layers, cut):
        self.native, self.peer = native, peer
        self.overlap_prefill = False
        local = native.shape
        require(native.stage == 1 and local["lo"] == 0 and local["hi"] == cut and 0 < cut < layers,
                "wrong coordinator range")
        with phase("peer_topology"):
            expected = peer.call({"op": "describe"})
            validate_peer_description(expected, model=model, layers=layers, cut=cut,
                                      context=local["context"], width=local["width"])
        self.context = local["context"]
        self.sampler = expected.get("sampler", False)
        local_prefill = getattr(native, "prefill", 1)
        self.prefill_limit = _prefill_limit(local["width"], min(
            local_prefill if type(local_prefill) is int else 1, expected.get("prefill", 1)))
        self.verify_capable = bool(getattr(native, "verify", False) is True and expected.get("verify", False) is True)
        local_bp = getattr(native, "batch_prefill", 0)
        peer_bp = expected.get("batch_prefill", 0)
        self.batch_prefill_limit = min(local_bp if type(local_bp) is int else 0,
                                       peer_bp if type(peer_bp) is int else 0)
        self.mtp_draft_max = expected.get("mtp_draft_max", 0)
        self.verify_commit_capable = bool(self.verify_capable and expected.get("verify_commit", False) is True)
        self.last_mtp_drafts = []
        self.session = secrets.token_hex(16)
        self.sequence = 0
        self.pos = 0
        self.poisoned = False
        self.pending = None
        self.closed = False
        self._t_front_v = 0.0
        self._t_rear_rpc = 0.0
        self._t_front_c = 0.0
        self._t_win_n = 0
        try:
            reply = self._op("open", identity=expected)
            require(reply.keys() == {"opened"} and reply["opened"] is True, "invalid worker open reply")
        except BaseException:
            # The constructor may be cancelled before the caller's cleanup
            # runs. Resolve the exact OPEN if needed and release only if consumed.
            try:
                self._sync()
                if self.sequence:
                    self._op("release")
            except (StageError, ValueError, OSError):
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
        request = self.pending
        value = self.peer.call(request)
        require(type(value) is dict, "invalid worker reply")
        if "error" not in value or value.get("consumed") is True:
            # Set from the operation's id so interruption before clearing
            # pending does not advance the sequence a second time on replay.
            self.sequence = request["id"] + 1
        self.pending = None
        if "error" in value:
            raise StageError(value["error"])
        return value

    def configure_sampler(self, settings):
        require(self._op("sampler", pos=self.pos, settings=settings) == {"configured": True}, "invalid sampler reply")

    def _batch_front(self, pos, tokens, next_tokens=None):
        _prefill_rows(pos, tokens, self.context, self.batch_prefill_limit)
        if next_tokens and getattr(self.native, "prefill_next", False) and self.native.batch_bytes:
            hidden = self.native.batch_prefill_segment(0, pos, tokens, next_tokens=next_tokens)
        else:
            hidden = self.native.batch_prefill_segment(0, pos, tokens)
        size = len(tokens) * self.native.shape["width"] if getattr(self.native, "batch_bytes", False) else None
        return valid_batch_hidden(hidden, size)

    def _batch_rear(self, tokens, hidden):
        reply = self._op("batch_prefill", seg=0, pos=self.pos, tokens=tokens, hidden=hidden)
        require(reply.keys() == {"hidden"} and reply["hidden"] == "-", "invalid worker batch prefill reply")
        self.pos += len(tokens)

    def batch_prefill(self, tokens):
        require(not self.closed and not self.poisoned and self.batch_prefill_limit >= 32,
                "session closed, poisoned, or batch_prefill unsupported")
        try:
            self._batch_rear(tokens, self._batch_front(self.pos, tokens))
        except BaseException:
            self.poisoned = True
            raise

    def prefill_batches(self, prompt, end, check_cancel):
        """Run at most one local chunk ahead. Only the caller owns the peer and its replay cursor."""
        cap = self.batch_prefill_limit
        require(not self.closed and not self.poisoned and self.pos == 0 and cap >= 32 and cap < end < len(prompt),
                "invalid pipelined prefill")
        # Repeatedly rounding up can leave a single row at the end of a long prompt.
        chunks = _prefill_chunks(prompt, end, cap)
        try:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="stage-prompt") as pool:
                if check_cancel:
                    check_cancel()
                tokens = next(chunks)
                following = next(chunks, None)
                future = pool.submit(self._batch_front, 0, tokens, following)
                while True:
                    hidden = future.result()
                    if check_cancel:
                        check_cancel()
                    ahead = self.pos + len(tokens)
                    # Only the token IDs are previewed. There is still one front task in flight.
                    preview = next(chunks, None) if following else None
                    if following:
                        future = pool.submit(self._batch_front, ahead, following, preview)
                    self._batch_rear(tokens, hidden)
                    del hidden  # Drop the acknowledged body before waiting for the next front result.
                    if not following:
                        break
                    tokens, following = following, preview
        except BaseException:
            # The executor is joined before reset or release can touch the advanced front.
            self.poisoned = True
            raise

    def prefill(self, tokens):
        require(not self.closed and not self.poisoned, "session closed or poisoned")
        _prefill_rows(self.pos, tokens, self.context, self.prefill_limit)
        width = self.native.shape["width"]
        try:
            hidden = valid_hidden(self.native.prefill_segment(0, self.pos, tokens), len(tokens) * width)
            reply = self._op("prefill", seg=0, pos=self.pos, tokens=tokens, hidden=hidden)
            _prefill_reply(reply, len(tokens), width, True)
        except BaseException:
            self.poisoned = True
            raise
        self.pos += len(tokens)

    def verify(self, tokens):
        require(not self.closed and not self.poisoned and self.verify_capable, "session closed, poisoned, or verify unsupported")
        _prefill_rows(self.pos, tokens, self.context, self.prefill_limit)
        width = self.native.shape["width"]
        try:
            hidden = valid_hidden(self.native.verify_segment(0, self.pos, tokens), len(tokens) * width)
            reply = self._op("verify", seg=0, pos=self.pos, tokens=tokens, hidden=hidden)
            require(reply.keys() == {"tokens"} and type(reply["tokens"]) is list
                    and len(reply["tokens"]) == len(tokens), "invalid worker verify reply")
            return [exact_int(t, 0, MAX_TOKEN) for t in reply["tokens"]]
        except BaseException:
            self.poisoned = True
            raise

    def verify_and_commit(self, tokens):
        require(not self.closed and not self.poisoned and self.verify_commit_capable,
                "session closed, poisoned, or verify_commit unsupported")
        _prefill_rows(self.pos, tokens, self.context, self.prefill_limit)
        width = self.native.shape["width"]
        try:
            t0 = time.perf_counter()
            hidden = valid_hidden(self.native.verify_segment(0, self.pos, tokens), len(tokens) * width)
            t1 = time.perf_counter()
            reply = self._op("verify_commit", seg=0, pos=self.pos, tokens=tokens, hidden=hidden)
            t2 = time.perf_counter()
            require("tokens" in reply and "keep" in reply and reply.keys() <= {"tokens", "keep", "drafts"}
                    and type(reply["tokens"]) is list and len(reply["tokens"]) == len(tokens),
                    "invalid worker verify_commit reply")
            keep = exact_int(reply["keep"], 1, len(tokens))
            raw_dr = reply.get("drafts")
            self.last_mtp_drafts = ([exact_int(t, 0, MAX_TOKEN) for t in raw_dr]
                                    if isinstance(raw_dr, list) else [])
            picks = [exact_int(t, 0, MAX_TOKEN) for t in reply["tokens"]]
            if getattr(self.native, "commit_piggyback", False) and hasattr(self.native, "defer_commit_segment"):
                self.native.defer_commit_segment(0, keep)
            else:
                self.native.commit_segment(0, keep)
            t3 = time.perf_counter()
            self._t_front_v += (t1 - t0)
            self._t_rear_rpc += (t2 - t1)
            self._t_front_c += (t3 - t2)
            self._t_win_n += 1
        except BaseException:
            self.poisoned = True
            raise
        self.pos += keep
        return picks, keep

    def flush_commits(self):
        flush = getattr(self.native, "flush_deferred_commits", None)
        if callable(flush):
            flush()

    def commit(self, keep):
        require(not self.closed and not self.poisoned and self.verify_capable, "session closed, poisoned, or commit unsupported")
        exact_int(keep, 1, self.prefill_limit)
        try:
            self.native.commit_segment(0, keep)
            reply = self._op("commit", seg=0, keep=keep)
            require("pos" in reply and reply.keys() <= {"pos", "drafts"}, "invalid worker commit reply")
            raw_dr = reply.get("drafts")
            self.last_mtp_drafts = ([exact_int(t, 0, MAX_TOKEN) for t in raw_dr]
                                    if isinstance(raw_dr, list) else [])
        except BaseException:
            self.poisoned = True
            raise
        self.pos += keep

    def step(self, token):
        require(not self.closed and not self.poisoned, "session closed or poisoned")
        exact_int(self.pos, 0, self.context - 1)
        exact_int(token, 0, MAX_TOKEN)
        try:
            hidden = valid_hidden(self.native.step(self.pos, token), self.native.shape["width"])
            value = self._op("step", pos=self.pos, token=token, hidden=hidden)
            require("token" in value and value.keys() <= {"token", "drafts"}, "invalid worker step reply")
            raw_dr = value.get("drafts")
            self.last_mtp_drafts = ([exact_int(t, 0, MAX_TOKEN) for t in raw_dr]
                                    if isinstance(raw_dr, list) else [])
            result = exact_int(value.get("token"), 0, MAX_TOKEN)
        except BaseException:
            # Cancellation may leave one side ahead or a reply in flight.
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
        except (ValueError, StageError, OSError) as exc:
            errors.append(str(exc))
        try:
            target = "release" if release else "reset"
            recovered = None
            if self.pending:
                pending_op = self.pending["op"]
                try:
                    reply = self._sync()
                except StageError:
                    # A definitively rejected STEP still lets us clean up.
                    # Do not repeat a failed RESET or RELEASE at a new id.
                    if self.pending or pending_op in ("reset", "release"):
                        raise
                else:
                    if pending_op == target or pending_op == "release":
                        recovered = pending_op, reply
            ack_op, reply = recovered if recovered is not None else (target, self._op(target))
            require(reply.keys() == {"reset"} and reply["reset"] is True, "invalid worker reset reply")
            # The remote lease is gone even if resetting the local stage failed.
            self.closed = ack_op == "release"
            require(release or not self.closed, "session already released")
        except (ValueError, StageError, OSError) as exc:
            errors.append(str(exc))
        require(not errors, "; ".join(errors))
        self.pos = 0
        self.poisoned = False

    def generate(self, prompt, count, stop=(), *, check_cancel=None, sampling=None,
                 spec_lookup=False, draft_target=4, draft_stats=None):
        self._t_front_v = self._t_rear_rpc = self._t_front_c = 0.0
        self._t_win_n = 0
        try:
            yield from _generate(self, prompt, count, stop, check_cancel, sampling,
                                 spec_lookup=spec_lookup, draft_target=draft_target, draft_stats=draft_stats)
        finally:
            if not self.poisoned and not self.closed:
                try:
                    self.flush_commits()
                except BaseException:
                    self.poisoned = True
            if self._t_win_n > 0:
                n = self._t_win_n
                fv = self._t_front_v * 1000.0 / n
                rr = self._t_rear_rpc * 1000.0 / n
                fc = self._t_front_c * 1000.0 / n
                print(
                    f"[basalama-split] {n} windows: front_verify={fv:.1f}ms, rear_rpc+mtp={rr:.1f}ms, "
                    f"front_commit={fc:.1f}ms, total={fv+rr+fc:.1f}ms/win",
                    flush=True,
                )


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
            worker = StageWorker(native, model, layers, cut,
                                 lease_seconds=cfg.get("worker_idle_lease_seconds"))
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
