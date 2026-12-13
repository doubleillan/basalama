"""Persistent Basalt --serve engine session with tokenizer, streaming UTF-8 decode,
thinking (<think>) split, Continue support, and clean mid-generation cancellation.
"""

from __future__ import annotations

import codecs
import os
import queue
import re
import subprocess
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

from .catalog import ModelCatalog
from .config import BasalamaConfig
from .modules import apply as apply_modules
from .modules import view as view_modules
from .reference_loader import open_model_reference
from .runner import _build_env, default_expert_profile


def _load_basalt_tokenizer(gguf_path: Path):
    import sys

    tools_dir = str(Path(__file__).resolve().parent.parent / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import tokenizer as basalt_tok  # type: ignore

    return basalt_tok.Tokenizer.from_gguf(str(gguf_path))


def format_chatml_prompt(
    messages: list[dict[str, Any]],
    *,
    think: Optional[Any] = None,
    continue_final: Optional[str] = None,
    add_generation_prompt: bool = True,
    arch: str = "",
) -> str:
    """Format OpenAI-style messages into ChatML (Qwen) or Gemma 4 turn format."""
    if arch == "gemma4":
        parts = ["<bos>"]
        for msg in messages:
            role = str(msg.get("role") or "user")
            if role == "assistant":
                role = "model"
            raw_content = msg.get("content", "")
            if isinstance(raw_content, list):
                content = "\n".join(
                    str(item.get("text", ""))
                    for item in raw_content
                    if isinstance(item, dict) and item.get("type") == "text"
                )
            else:
                content = str(raw_content or "")
            parts.append(f"<|turn>{role}\n{content}<turn|>\n")
        if continue_final is not None:
            if parts and parts[-1].endswith("<turn|>\n"):
                parts[-1] = parts[-1][: -len("<turn|>\n")]
            return "".join(parts)
        if add_generation_prompt:
            parts.append("<|turn>model\n")
        return "".join(parts)

    parts = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        raw_content = msg.get("content", "")
        if isinstance(raw_content, list):
            text_chunks = [
                str(item.get("text", ""))
                for item in raw_content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            content = "\n".join(text_chunks)
        else:
            content = str(raw_content or "")
        reasoning = str(msg.get("reasoning_content") or msg.get("thinking") or "")
        if role == "assistant" and reasoning and "<think>" not in content:
            content = f"<think>\n{reasoning}\n</think>\n{content}"
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    if continue_final is not None:
        # Continue generating from the end of an assistant message (or reasoning block)
        if continue_final == "reasoning_content" and parts and parts[-1].startswith("<|im_start|>assistant\n"):
            # Strip trailing <|im_end|>\n and </think>\n if present so generation continues inside <think>
            last = parts.pop()
            body = last[len("<|im_start|>assistant\n") :]
            if body.endswith("<|im_end|>\n"):
                body = body[: -len("<|im_end|>\n")]
            if body.rstrip().endswith("</think>"):
                idx = body.rfind("</think>")
                body = body[:idx]
            elif "<think>" not in body:
                body = "<think>\n" + body
            parts.append("<|im_start|>assistant\n" + body)
        else:
            if parts and parts[-1].endswith("<|im_end|>\n"):
                parts[-1] = parts[-1][: -len("<|im_end|>\n")]
        return "".join(parts)

    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
        if think is False or str(think).lower() in ("false", "off", "none", "0"):
            parts.append("<think>\n\n</think>\n\n")
    return "".join(parts)


_T_RE = re.compile(r"^T\s+(-?\d+)")


def resolve_basalt_kv(arch: str, kv_k: str, kv_v: Optional[str] = None) -> str:
    """Resolve separate K and V KV-cache selections into Basalt's `--kv` mode."""
    k = (kv_k or "fp16").strip().lower()
    v_raw = (kv_v or "").strip().lower()
    if not v_raw and k in ("k8v4", "k8v5"):
        mode = k
    else:
        v = v_raw or k
        if k == v:
            mode = k
        elif k == "int8" and v == "q4_0":
            mode = "k8v4"
        elif k == "int8" and v == "q5_1":
            mode = "k8v5"
        else:
            raise ValueError(
                f"{arch} 모델은 K={k}, V={v} 비대칭 KV 조합을 지원하지 않습니다 "
                "(지원 비대칭 조합: K=int8+V=q4_0, K=int8+V=q5_1)"
            )
    allowed_by_arch = {
        "gemma4": {"fp16", "fp8"},
        "qwen35": {"fp16", "int8", "nvfp4", "k8v5"},
        "qwen35moe": {"fp16", "int8", "nvfp4", "k8v5"},
        "qwen4exp": {"fp16", "int8", "q4_0", "nvfp4", "k8v4", "k8v5"},
    }
    allowed = allowed_by_arch.get(arch)
    if allowed is not None and mode not in allowed:
        raise ValueError(f"{arch} 모델은 KV 형식 '{mode}'(K={k}, V={v_raw or k})을 지원하지 않습니다. 지원: {sorted(allowed)}")
    return mode


class _ThinkStreamSplitter:
    """Incrementally splits `<think>...</think>` and Gemma 4 `<|channel>thought\\n...<channel|>` blocks."""

    _OPEN_TAGS = ("<think>", "<|channel>thought\n", "<|channel>thought")
    _CLOSE_TAGS = ("</think>", "<channel|>")

    def __init__(self, starts_in_think: bool = False):
        self.in_think = starts_in_think
        self.saw_think_close = False
        self.buf = ""

    def feed(self, text: str) -> tuple[str, str]:
        if not text:
            return "", ""
        self.buf += text
        r_out: list[str] = []
        c_out: list[str] = []

        while self.buf:
            if not self.in_think:
                best_idx = -1
                best_tag = ""
                for tag in self._OPEN_TAGS:
                    idx = self.buf.find(tag)
                    if idx != -1 and (best_idx == -1 or idx < best_idx or (idx == best_idx and len(tag) > len(best_tag))):
                        best_idx = idx
                        best_tag = tag
                if best_idx != -1:
                    if best_idx > 0:
                        c_out.append(self.buf[:best_idx])
                    self.buf = self.buf[best_idx + len(best_tag) :]
                    self.in_think = True
                    continue
                keep = max(self._partial_suffix(self.buf, tag) for tag in self._OPEN_TAGS)
                if keep:
                    if len(self.buf) > keep:
                        c_out.append(self.buf[:-keep])
                        self.buf = self.buf[-keep:]
                    break
                c_out.append(self.buf)
                self.buf = ""
            else:
                best_idx = -1
                best_tag = ""
                for tag in self._CLOSE_TAGS:
                    idx = self.buf.find(tag)
                    if idx != -1 and (best_idx == -1 or idx < best_idx):
                        best_idx = idx
                        best_tag = tag
                if best_idx != -1:
                    if best_idx > 0:
                        r_out.append(self.buf[:best_idx])
                    self.buf = self.buf[best_idx + len(best_tag) :]
                    self.in_think = False
                    self.saw_think_close = True
                    continue
                keep = max(self._partial_suffix(self.buf, tag) for tag in self._CLOSE_TAGS)
                if keep:
                    if len(self.buf) > keep:
                        r_out.append(self.buf[:-keep])
                        self.buf = self.buf[-keep:]
                    break
                r_out.append(self.buf)
                self.buf = ""

        return "".join(r_out), "".join(c_out)

    def flush(self) -> tuple[str, str]:
        if not self.buf:
            return "", ""
        rem = self.buf
        self.buf = ""
        return (rem, "") if self.in_think else ("", rem)

    @staticmethod
    def _partial_suffix(text: str, tag: str) -> int:
        max_k = min(len(text), len(tag) - 1)
        for k in range(max_k, 0, -1):
            if text.endswith(tag[:k]):
                return k
        return 0


@dataclass
class LoadedState:
    model_id: str
    model_path: str
    engram_path: str
    context: int
    kv: str
    load_s: float
    ready_line: str
    engine_exe: str


class BasalamaEngineSession:
    """Manages one resident Basalt `--serve` engine process with clean load/unload/stream/cancel."""

    def __init__(self, config: BasalamaConfig, catalog: ModelCatalog):
        self.config = config
        self.catalog = catalog
        self._lock = threading.RLock()
        self._gen_lock = threading.Lock()
        self._stack: Optional[ExitStack] = None
        self._proc: Optional[subprocess.Popen[str]] = None
        self._messages: Optional[queue.Queue[str]] = None
        self._log_tail: list[str] = []
        self._tokenizer = None
        self._eos_ids: set[int] = set()
        self._stop_tokens: set[int] = set()
        self.state: Optional[LoadedState] = None
        self.phase: str = "idle"
        self.last_error: str = ""
        # Per-model explicit module overrides selected via Manager UI (model_id -> {engram-module: ...})
        self.module_selections: dict[str, dict[str, str]] = {}
        # Live runtime controls (zero overhead when paused=False and live_tps_limit=None)
        self._pause_event = threading.Event()
        self._pause_event.set()  # set = running, cleared = paused
        self.live_tps_limit: Optional[float] = None
        self.pending_live_input: Optional[str] = None
        self.active_modules: dict[str, str] = {}
        self.spec_mode: str = "off"
        self.saved_settings_getter = None

    def set_paused(self, paused: bool) -> dict[str, Any]:
        if paused:
            self._pause_event.clear()
        else:
            self._pause_event.set()
        return {"paused": not self._pause_event.is_set()}

    def set_tps_limit(self, tps: Optional[float]) -> dict[str, Any]:
        self.live_tps_limit = float(tps) if tps and float(tps) > 0 else None
        return {"tps_limit": self.live_tps_limit}

    def inject_live_input(self, text: str) -> dict[str, Any]:
        self.pending_live_input = str(text)
        self._pause_event.set()
        self.cancel_active()
        return {"accepted": True, "text": self.pending_live_input}

    def reload_config(self, config: BasalamaConfig, catalog: ModelCatalog) -> None:
        with self._lock:
            self.config = config
            self.catalog = catalog

    def status(self) -> dict[str, Any]:
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            if not alive and self.state is not None:
                self.state = None
                self.phase = "idle"
            return {
                "service": "basalama",
                "online": True,
                "loaded": bool(self.state and alive),
                "phase": self.phase,
                "model": self.state.model_id if self.state and alive else "",
                "engram": Path(self.state.engram_path).name if self.state and alive else "",
                "context": self.state.context if self.state and alive else 0,
                "kv": self.state.kv if self.state and alive else "",
                "load_s": round(self.state.load_s, 2) if self.state and alive else 0.0,
                "engine_exe": self.state.engine_exe if self.state and alive else (str(self.config.default_engine_exe) if self.config.default_engine_exe else ""),
                "paused": not self._pause_event.is_set(),
                "tps_limit": self.live_tps_limit,
                "spec_mode": self.spec_mode,
                "active_modules": dict(self.active_modules),
                "error": self.last_error,
            }

    def pick_default_engram(self, model: dict[str, Any]) -> Optional[str]:
        """Return explicit user selection if set, or single compatible engram if unambiguous."""
        sel = self.module_selections.get(model["id"], {}).get("engram-module")
        if sel:
            return sel
        mv = view_modules(self.catalog, model)
        compat = [row for row in mv["engram"] if row["compatibility"] == "compatible"]
        if len(compat) == 1:
            return compat[0]["id"]
        return None

    def load(
        self,
        model_id: str,
        *,
        engram: Optional[str] = None,
        mmproj: Optional[str] = None,
        mtp: Optional[str] = None,
        rank: Optional[str] = None,
        spec_mode: Optional[str] = None,
        context: Optional[int] = None,
        kv: Optional[str] = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.catalog.refresh()
            model = self.catalog.get(model_id)
            if not model:
                raise ValueError(f"모델을 찾을 수 없습니다: {model_id}")

            saved_all = self.saved_settings_getter(model["id"]) if callable(self.saved_settings_getter) else {}
            saved_sel = self.module_selections.get(model["id"], {})
            engram_sel = engram or saved_sel.get("engram-module") or (self.pick_default_engram(model) if model["arch"] == "qwen4exp" else None)
            mmproj_sel = mmproj or saved_sel.get("mmproj-module")
            mtp_sel = mtp or saved_sel.get("mtp-module")
            rank_sel = rank or saved_sel.get("rank-module")

            eff_kv = resolve_basalt_kv(
                model["arch"],
                str(kv or saved_all.get("kv-cache") or "fp16"),
                None if kv else (str(saved_all.get("kv-cache-v") or "") or None),
            )
            eff_ctx = int(context or saved_all.get("context") or 16384)
            if spec_mode is None:
                eff_spec = "lookup" if saved_all.get("draft") is True else "off"
            else:
                eff_spec = str(spec_mode)

            opts = {
                "engram-module": engram_sel,
                "mmproj-module": mmproj_sel,
                "mtp-module": mtp_sel,
                "rank-module": rank_sel,
            }
            applied = apply_modules(self.catalog, model, opts, allow_unchecked=False)
            engram_path = applied.get("engram_path") or ""

            # Reuse if already loaded with identical config
            if (
                self.state
                and self._proc
                and self._proc.poll() is None
                and self.state.model_id == model["id"]
                and self.state.engram_path == engram_path
                and self.state.context == eff_ctx
                and self.state.kv == eff_kv
                and self.spec_mode == eff_spec
            ):
                return self.status()

            self.unload()
            self.phase = "loading"
            self.last_error = ""

            engine_exe = self.config.default_engine_exe
            if not engine_exe or not engine_exe.is_file():
                self.phase = "error"
                self.last_error = "Basalt 실행 파일이 없습니다. build.bat으로 빌드하십시오."
                raise RuntimeError(self.last_error)

            profile = (
                Path(applied["rank_path"]).resolve()
                if applied.get("rank_path") and str(applied["rank_path"]).lower().endswith(".prof")
                else default_expert_profile(model["arch"], model.get("layers"), model.get("expert_count"))
            )
            draft_max = int(saved_all.get("draft-max") or 4)
            spec_n = draft_max if eff_spec in ("mtp", "dflash", "lookup") else 0

            stack = ExitStack()
            try:
                t0 = time.monotonic()
                tok = _load_basalt_tokenizer(Path(applied["path"]))
                ref = stack.enter_context(open_model_reference(applied, engram_path or None, self.config.cache_dir))

                cmd = [
                    str(engine_exe.resolve()),
                    "--model",
                    str(ref.manifest_path.resolve()),
                    "--spec",
                    str(spec_n),
                    "--max-context",
                    str(eff_ctx),
                    "--max-new",
                    "2048",
                    "--kv",
                    eff_kv,
                    "--serve",
                ]
                if model["arch"] == "qwen4exp":
                    prefill_b = int(saved_all.get("batch") or 512)
                    cmd.extend(["--prefill", str(prefill_b), "--stats"])
                    if saved_all.get("threads"):
                        cmd.extend(["--pool-workers", str(int(saved_all["threads"]))])
                if applied.get("mmproj_path"):
                    cmd.append("--vision-external")
                if profile and profile.is_file():
                    cmd.extend(["--expert-profile", str(profile.resolve())])

                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    env=_build_env(),
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                msg_q: queue.Queue[str] = queue.Queue()
                log_tail: list[str] = []

                def _drain() -> None:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        clean = line.rstrip("\r\n")
                        log_tail.append(clean)
                        if len(log_tail) > 200:
                            del log_tail[:100]
                        if clean.startswith(("READY", "T ", "DONE", "ERR")):
                            msg_q.put(clean)
                    msg_q.put("EOF")

                threading.Thread(target=_drain, daemon=True).start()
                ready = msg_q.get(timeout=180.0)
                if not ready.startswith("READY"):
                    tail = "\n".join(log_tail[-20:])
                    raise RuntimeError(f"엔진 READY 실패: {ready}\n{tail}")
                ref.release_ram_mappings()

                load_s = time.monotonic() - t0
                eos_ids: set[int] = set()
                for special in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<turn|>", "<eos>"):
                    if special in tok.special_tokens:
                        eos_ids.add(tok.special_tokens[special])
                    elif special in tok.ids:
                        eos_ids.add(tok.ids[special])

                self._stack = stack
                self._proc = proc
                self._messages = msg_q
                self._log_tail = log_tail
                self._tokenizer = tok
                self._eos_ids = eos_ids
                self.state = LoadedState(
                    model_id=model["id"],
                    model_path=applied["path"],
                    engram_path=engram_path,
                    context=eff_ctx,
                    kv=eff_kv,
                    load_s=load_s,
                    ready_line=ready,
                    engine_exe=str(engine_exe.resolve()),
                )
                self.spec_mode = eff_spec
                self.active_modules = {k: v["label"] for k, v in applied.get("applied_modules", {}).items()}
                self.phase = "ready"
                return self.status()
            except Exception as exc:
                self.phase = "error"
                self.last_error = str(exc)
                stack.close()
                raise

    def unload(self) -> dict[str, Any]:
        with self._lock:
            proc = self._proc
            stack = self._stack
            self._proc = None
            self._stack = None
            self._messages = None
            self._tokenizer = None
            self.state = None
            self.phase = "idle"
            if proc is not None and proc.poll() is None:
                try:
                    if proc.stdin:
                        proc.stdin.write("QUIT\n")
                        proc.stdin.flush()
                    proc.wait(timeout=15)
                except Exception:
                    try:
                        proc.terminate()
                        proc.wait(timeout=10)
                    except Exception:
                        proc.kill()
            if stack is not None:
                try:
                    stack.close()
                except Exception:
                    pass
            return self.status()

    def cancel_active(self) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is None and proc.stdin:
            try:
                proc.stdin.write("STOP\n")
                proc.stdin.flush()
            except OSError:
                pass

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model_id: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: Optional[float] = 0.7,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        min_p: Optional[float] = None,
        repeat_penalty: Optional[float] = None,
        seed: Optional[int] = None,
        stop: Optional[list[str]] = None,
        think: Optional[Any] = None,
        continue_final: Optional[str] = None,
        tps_limit: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream token deltas from the resident Basalt engine."""
        if model_id:
            if not self.state or self.state.model_id != model_id or not self._proc or self._proc.poll() is not None:
                self.load(model_id)
        if not self.state or not self._proc or self._proc.poll() is not None or not self._tokenizer or not self._messages:
            raise RuntimeError("모델이 로드되지 않았습니다.")

        with self._gen_lock:
            self.phase = "generating"
            try:
                prompt_text = format_chatml_prompt(
                    messages,
                    think=think,
                    continue_final=continue_final,
                    add_generation_prompt=(continue_final is None),
                    arch=self.state.arch,
                )
                prompt_ids = self._tokenizer.encode(prompt_text, parse_special=True)
                if not prompt_ids:
                    raise ValueError("프롬프트 토큰이 비어 있습니다.")

                # Build GEN command
                opts: list[str] = []
                if temperature is not None:
                    opts.append(f"temperature={float(temperature)}")
                if top_p is not None:
                    opts.append(f"top_p={float(top_p)}")
                if top_k is not None:
                    opts.append(f"top_k={int(top_k)}")
                if min_p is not None:
                    opts.append(f"min_p={float(min_p)}")
                if repeat_penalty is not None:
                    opts.append(f"repeat_penalty={float(repeat_penalty)}")
                if seed is not None:
                    opts.append(f"seed={int(seed)}")

                n_new = max(1, min(int(max_tokens or 1024), self.state.context - len(prompt_ids) - 1))
                ids_csv = ",".join(str(x) for x in prompt_ids)
                opt_str = (" " + " ".join(opts)) if opts else ""
                cmd_line = f"GEN {n_new}{opt_str} {ids_csv}\n"

                assert self._proc.stdin is not None
                self._proc.stdin.write(cmd_line)
                self._proc.stdin.flush()

                utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                starts_in_think = prompt_text.rstrip().endswith("<think>") or (continue_final == "reasoning_content")
                splitter = _ThinkStreamSplitter(starts_in_think=starts_in_think)

                t0 = time.monotonic()
                first_t: Optional[float] = None
                gen_count = 0
                finish_reason = "stop"
                stop_sent = False
                stop_seqs = [s for s in (stop or []) if isinstance(s, str) and s]
                acc_text = ""

                while True:
                    if cancel_event and cancel_event.is_set() and not stop_sent:
                        self.cancel_active()
                        stop_sent = True
                        finish_reason = "cancelled"

                    try:
                        msg = self._messages.get(timeout=0.1)
                    except queue.Empty:
                        if self._proc.poll() is not None:
                            raise RuntimeError("Basalt 엔진 프로세스가 예기치 않게 종료되었습니다.")
                        continue

                    if msg.startswith("T "):
                        m = _T_RE.match(msg)
                        if not m:
                            continue
                        tid = int(m.group(1))
                        if tid in self._eos_ids:
                            if not stop_sent:
                                self.cancel_active()
                                stop_sent = True
                            continue

                        if first_t is None:
                            first_t = time.monotonic()
                        gen_count += 1

                        # Honor live pause cleanly without dropping KV state or connection
                        while not self._pause_event.is_set():
                            if cancel_event and cancel_event.is_set():
                                break
                            time.sleep(0.05)

                        piece = utf8_dec.decode(self._tokenizer.token_bytes(tid), final=False)
                        if piece:
                            r_delta, c_delta = splitter.feed(piece)
                            acc_text += c_delta
                            if stop_seqs and any(s in acc_text for s in stop_seqs):
                                if not stop_sent:
                                    self.cancel_active()
                                    stop_sent = True
                                    finish_reason = "stop"
                            if r_delta or c_delta:
                                yield {"reasoning": r_delta, "content": c_delta}

                        # Optional TPS pacing (zero overhead when unset)
                        eff_tps = self.live_tps_limit if self.live_tps_limit is not None else tps_limit
                        if eff_tps and eff_tps > 0 and first_t is not None:
                            target_elapsed = gen_count / float(eff_tps)
                            actual_elapsed = time.monotonic() - first_t
                            if target_elapsed > actual_elapsed:
                                time.sleep(min(target_elapsed - actual_elapsed, 0.5))

                    elif msg.startswith("DONE"):
                        tail_str = utf8_dec.decode(b"", final=True)
                        if tail_str:
                            r_d, c_d = splitter.feed(tail_str)
                            if r_d or c_d:
                                yield {"reasoning": r_d, "content": c_d}
                        r_f, c_f = splitter.flush()
                        if r_f or c_f:
                            yield {"reasoning": r_f, "content": c_f}

                        t1 = time.monotonic()
                        if first_t is None:
                            first_t = t1
                        decode_s = max(t1 - first_t, 1e-6)
                        tps = (gen_count - 1) / decode_s if gen_count > 1 else (gen_count / decode_s if gen_count else 0.0)
                        parts = msg.split()
                        if len(parts) >= 6 and finish_reason != "cancelled":
                            raw_fr = parts[5]
                            finish_reason = "length" if raw_fr == "length" else "stop"
                        yield {
                            "done": True,
                            "finish_reason": finish_reason,
                            "usage": {
                                "prompt_tokens": len(prompt_ids),
                                "completion_tokens": gen_count,
                                "total_tokens": len(prompt_ids) + gen_count,
                            },
                            "timings": {
                                "prompt_n": len(prompt_ids),
                                "prompt_ms": round((first_t - t0) * 1000.0, 2),
                                "predicted_n": gen_count,
                                "predicted_ms": round(decode_s * 1000.0, 2),
                                "predicted_per_second": round(tps, 2),
                            },
                        }
                        break
                    elif msg == "EOF" or msg.startswith("ERR"):
                        raise RuntimeError(f"엔진 생성 오류: {msg}")
            finally:
                if self.state and self._proc and self._proc.poll() is None:
                    self.phase = "ready"
                else:
                    self.phase = "idle"
