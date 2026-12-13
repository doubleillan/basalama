"""Basalt engine runner for basalama (supports --serve READY->GEN->T->DONE->QUIT and CLI generation)."""

from __future__ import annotations

import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .config import REPO_ROOT


def _build_env() -> dict[str, str]:
    env = dict(os.environ)
    cuda_path = env.get("CUDA_PATH")
    if cuda_path:
        cuda = Path(cuda_path)
        prepend = [str(cuda / "bin" / "x64"), str(cuda / "bin")]
        env["PATH"] = os.pathsep.join(prepend) + os.pathsep + env.get("PATH", "")
    return env


def default_expert_profile(arch: str, layers: Optional[int], experts: Optional[int]) -> Optional[Path]:
    if not arch or not layers or not experts:
        return None
    candidate = REPO_ROOT / "data" / "profiles" / f"{arch}-{layers}x{experts}.prof"
    return candidate if candidate.is_file() else None


@dataclass
class ServeTaskResult:
    label: str
    prompt_tokens: int
    output_tokens: int
    token_ids: list[int]
    first_token_s: float
    total_s: float
    decode_tok_s: float
    ms_per_token: float
    done_line: str


@dataclass
class ServeRunResult:
    engine_path: str
    ready_line: str
    load_s: float
    tasks: list[ServeTaskResult] = field(default_factory=list)
    log_lines: list[str] = field(default_factory=list)


_T_RE = re.compile(r"^T\s+(-?\d+)")


def run_serve_tasks(
    engine_exe: Path,
    manifest_path: Path,
    tasks: list[tuple[str, list[int], int]],
    *,
    kv: str = "fp16",
    max_context: int = 16384,
    prefill: Optional[int] = None,
    spec: int = 0,
    ple_io: Optional[str] = None,
    expert_profile: Optional[Path] = None,
    decode_timing: bool = False,
    log_path: Optional[Path] = None,
    ready_timeout: float = 180.0,
    gen_timeout: float = 180.0,
    on_ready: Optional[Any] = None,
) -> ServeRunResult:
    """Run one or more greedy generation tasks through Basalt `--serve` (READY -> GEN -> T -> DONE -> QUIT)."""
    if not engine_exe.is_file():
        raise FileNotFoundError(f"Basalt executable not found: {engine_exe}")

    max_new = max((n for _, _, n in tasks), default=64)
    cmd = [
        str(engine_exe.resolve()),
        "--model",
        str(manifest_path.resolve()),
        "--spec",
        str(spec),
        "--max-context",
        str(max_context),
        "--max-new",
        str(max_new),
        "--kv",
        kv,
        "--serve",
    ]
    if prefill:
        cmd.extend(["--prefill", str(prefill), "--stats"])
    if ple_io:
        cmd.extend(["--ple-io", ple_io])
    if decode_timing:
        cmd.append("--decode-timing")
    if expert_profile and expert_profile.is_file():
        cmd.extend(["--expert-profile", str(expert_profile.resolve())])

    env = _build_env()
    messages: queue.Queue[str] = queue.Queue()
    log_lines: list[str] = []
    log_file = log_path.open("w", encoding="utf-8") if log_path else None

    t_start = time.monotonic()
    try:
        with subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as proc:
            assert proc.stdin is not None and proc.stdout is not None

            def drain() -> None:
                for line in proc.stdout:
                    log_lines.append(line.rstrip("\r\n"))
                    if log_file:
                        log_file.write(line)
                        log_file.flush()
                    if line.startswith(("READY", "T ", "DONE", "ERR")):
                        messages.put(line.rstrip("\r\n"))
                messages.put("EOF")

            t = threading.Thread(target=drain, daemon=True)
            t.start()

            try:
                ready = messages.get(timeout=ready_timeout)
                load_s = time.monotonic() - t_start
                if not ready.startswith("READY"):
                    head = "\n".join(log_lines[:15])
                    tail = "\n".join(log_lines[-15:])
                    raise RuntimeError(f"Engine did not reach READY: {ready}\n--- head ---\n{head}\n--- tail ---\n{tail}")
                if callable(on_ready):
                    on_ready()

                results: list[ServeTaskResult] = []
                for label, prompt_ids, n_new in tasks:
                    ids_str = ",".join(str(x) for x in prompt_ids)
                    t0 = time.monotonic()
                    first_t: Optional[float] = None
                    out_ids: list[int] = []
                    proc.stdin.write(f"GEN {n_new} temperature=0 {ids_str}\n")
                    proc.stdin.flush()

                    while True:
                        msg = messages.get(timeout=gen_timeout)
                        if msg.startswith("T "):
                            if first_t is None:
                                first_t = time.monotonic()
                            m = _T_RE.match(msg)
                            if m:
                                out_ids.append(int(m.group(1)))
                        elif msg.startswith("DONE"):
                            t1 = time.monotonic()
                            count = len(out_ids)
                            if first_t is None:
                                first_t = t1
                            decode_span = max(t1 - first_t, 1e-9)
                            rate = (count - 1) / decode_span if count > 1 else 0.0
                            ms_tok = (1000.0 / rate) if rate > 0 else 0.0
                            results.append(
                                ServeTaskResult(
                                    label=label,
                                    prompt_tokens=len(prompt_ids),
                                    output_tokens=count,
                                    token_ids=out_ids,
                                    first_token_s=first_t - t0,
                                    total_s=t1 - t0,
                                    decode_tok_s=rate,
                                    ms_per_token=ms_tok,
                                    done_line=msg,
                                )
                            )
                            break
                        elif msg == "EOF" or msg.startswith("ERR"):
                            raise RuntimeError(f"{label} failed: {msg}")

                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                rc = proc.wait(timeout=30)
                if rc != 0:
                    raise RuntimeError(f"Engine exited with non-zero code {rc}")
                return ServeRunResult(
                    engine_path=str(engine_exe.resolve()),
                    ready_line=ready,
                    load_s=load_s,
                    tasks=results,
                    log_lines=log_lines,
                )
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
    finally:
        if log_file:
            log_file.close()


def run_prompt_oneshot(
    engine_exe: Path,
    manifest_path: Path,
    prompt: str,
    *,
    model_gguf_path: Optional[Path] = None,
    max_new: int = 32,
    kv: str = "fp16",
    max_context: int = 16384,
    prefill: Optional[int] = None,
    spec: int = 0,
    expert_profile: Optional[Path] = None,
    timeout: float = 180.0,
    on_ready: Optional[Any] = None,
) -> dict[str, Any]:
    """Run a single greedy text prompt via Basalt --serve using tools/tokenizer.py."""
    import sys

    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import tokenizer as basalt_tok  # type: ignore

    tok_src = model_gguf_path or manifest_path
    tok = basalt_tok.Tokenizer.from_gguf(str(tok_src))
    if "<|turn>" in (tok.special_tokens or {}):
        chat_prompt = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
    else:
        chat_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prompt_ids = tok.encode(chat_prompt, parse_special=True)
    res = run_serve_tasks(
        engine_exe,
        manifest_path,
        [("prompt", prompt_ids, max_new)],
        kv=kv,
        max_context=max_context,
        prefill=prefill,
        spec=spec,
        expert_profile=expert_profile,
        ready_timeout=timeout,
        gen_timeout=timeout,
        on_ready=on_ready,
    )
    tr = res.tasks[0]
    decoded = tok.decode(tr.token_ids)
    return {
        "returncode": 0,
        "elapsed_s": res.load_s + tr.total_s,
        "stdout": f"{decoded}\n[prompt={tr.prompt_tokens} out={tr.output_tokens} decode_tok_s={tr.decode_tok_s:.2f} ms_per_token={tr.ms_per_token:.2f}]\n",
        "stderr": "",
        "token_ids": tr.token_ids,
        "decoded": decoded,
    }
