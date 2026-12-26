"""Persistent Basalt --serve engine session with tokenizer, streaming UTF-8 decode,
thinking (<think>) split, Continue support, and clean mid-generation cancellation.
"""

from __future__ import annotations

import codecs
import math
import sys
import os
import queue
import re
import secrets
import subprocess
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Optional

from serve.api.grammar import engine_key, grammar_spec

from .catalog import ModelCatalog
from .named_cache import NamedCache, cache_options, specification
from .chat_vision import encode_request, expand_rows, has_images, vision_config
from .config import BasalamaConfig
from .expert_activity import ExpertActivity, stage_activity
from .gguf_meta import read_gguf_header
from .modules import apply as apply_modules
from .modules import basalt_expert_profile
from .modules import view as view_modules
from .monitor import _dedicated_memory
from .native_spec_metrics import DraftPositions
from .native_thinking import DEEPSEEK_ARCH, MUSEGLIMMER_ARCH, local_thinking_wire
from .reference_loader import open_model_reference
from .runner import _build_env, default_expert_profile


def response_grammar(response_format: Any) -> dict | None:
    """Validate the API's response format before handing it to the native grammar guard."""
    if response_format is None:
        return None
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be an object")
    kind = response_format.get("type")
    if kind == "text":
        return None
    if kind == "json_schema":
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), (dict, bool)):
            raise ValueError("response_format.json_schema.schema must be a JSON Schema object or boolean")
    elif kind != "json_object":
        raise ValueError("response_format.type must be text, json_object or json_schema")
    grammar = grammar_spec(True, None, None, None, response_format)
    if grammar:
        # The lightweight adapter decodes structured content verbatim, without the
        # full Basalt server's reasoning-channel parser. Do not open a reasoning phase.
        grammar["think"] = False
    # Fail before starting an SSE response for values that JSON cannot represent.
    engine_key(grammar)
    return grammar


def _apply_done_timings(parts: list[str], timings: dict[str, Any]) -> None:
    """Translate the Basalt DONE frame into the metrics already used by the chat UI."""
    if len(parts) < 6 or parts[0] != "DONE":
        return
    try:
        generated, total_prompt = int(parts[1]), int(parts[2])
        prompt_ms, decode_ms = float(parts[3]), float(parts[4])
    except ValueError:
        return
    if min(generated, total_prompt) < 0 or not all(math.isfinite(v) and v >= 0 for v in (prompt_ms, decode_ms)):
        return
    fresh = total_prompt
    if len(parts) >= 15:
        try:
            cached, read = int(parts[8]), int(parts[14])
            if 0 <= cached <= total_prompt and 0 <= read <= total_prompt - cached:
                timings["cache_n"], fresh = cached, read
        except ValueError:
            pass
    timings.update(prompt_n=fresh, prompt_ms=prompt_ms, predicted_n=generated, predicted_ms=decode_ms,
                   prompt_per_second=1000 * fresh / prompt_ms if prompt_ms else 0.0,
                   predicted_per_second=1000 * generated / decode_ms if decode_ms else 0.0)
    if len(parts) >= 8:
        try:
            accepted, offered = int(parts[6]), int(parts[7])
            if offered and 0 <= accepted <= offered:
                timings.update(draft_n_accepted=accepted, draft_n=offered)
                if len(parts) >= 17 and (windows := int(parts[16])) > 0:
                    timings["draft_verif_steps"] = windows
        except ValueError:
            pass


def _load_basalt_tokenizer(gguf_path: Path):
    import sys

    tools_dir = str(Path(__file__).resolve().parent.parent / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import tokenizer as basalt_tok  # type: ignore

    metadata = basalt_tok._gguf_metadata(str(gguf_path))
    tok = basalt_tok.Tokenizer.from_metadata(metadata)
    tok.gguf_template = metadata.get("tokenizer.chat_template")
    tok.template_tokens = {}
    for key in ("bos", "eos"):
        idx = metadata.get(f"tokenizer.ggml.{key}_token_id")
        if isinstance(idx, int) and 0 <= idx < len(metadata["tokenizer.ggml.tokens"]):
            tok.template_tokens[key + "_token"] = metadata["tokenizer.ggml.tokens"][idx]
    return tok


def deepseek_text_messages(messages, *, think=None, continue_final=None):
    """Validate and normalize the text-only DeepSeek session request."""
    clean = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("Each DeepSeek message must be an object.")
        role = msg.get("role")
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant"):
            raise ValueError("This DeepSeek path supports system, user and assistant text messages.")
        if msg.get("images") or msg.get("tool_calls"):
            raise ValueError("This DeepSeek path supports text only, without tool calls or images.")
        content = msg.get("content")
        if isinstance(content, list):
            if any(not isinstance(item, dict) or item.get("type") != "text"
                   or not isinstance(item.get("text"), str) for item in content):
                raise ValueError("This DeepSeek path supports only text content blocks.")
            content = "\n\n".join(item["text"] for item in content)
        reasoning = msg.get("reasoning_content") or msg.get("thinking") or ""
        if (content is not None and not isinstance(content, str)) or not isinstance(reasoning, str):
            raise ValueError("DeepSeek message content and reasoning must be text.")
        clean.append({"role": role, "content": content or "", "reasoning_content": reasoning})
    if continue_final is not None:
        if continue_final not in ("content", "reasoning_content") or not clean or clean[-1]["role"] != "assistant":
            raise ValueError("DeepSeek continuation requires a final assistant message.")
        if continue_final == "reasoning_content" and (think is False or clean[-1]["content"]):
            raise ValueError("DeepSeek reasoning continuation requires an unfinished reasoning-only message.")
        clean[-1]["wo_eos"] = True
    return clean


def _deepseek_text_prompt(messages, *, think=None, continue_final=None,
                          add_generation_prompt=True, control_tokens=None):
    from serve.frontend import mark_think_literals, unmark_think_literals
    from serve.models.deepseek41 import DeepSeek41, DeepseekTemplate, THINK_END

    effort = local_thinking_wire({"think": think}, arch=DEEPSEEK_ARCH)
    clean = deepseek_text_messages(messages, think=effort, continue_final=continue_final)
    literals = None
    if control_tokens is not None:
        literals = DeepSeek41().literal_tags(control_tokens)
        clean, _, _ = mark_think_literals(clean, None, literals)
    prompt = DeepseekTemplate().render(clean, add_generation_prompt=add_generation_prompt,
                                       enable_thinking=(effort is not False),
                                       reasoning_effort=None if effort is False else effort)
    if continue_final == "reasoning_content":
        if not prompt.endswith(THINK_END):
            raise ValueError("DeepSeek prompt has no reasoning boundary to continue.")
        prompt = prompt[:-len(THINK_END)]
    if literals is not None:
        return unmark_think_literals(prompt, literals)
    return prompt, []


def native_stop_ids(tokenizer, arch: str) -> set[int]:
    if arch == DEEPSEEK_ARCH:
        from serve.models.deepseek41 import EOS
        endings = (EOS,)
    elif arch == MUSEGLIMMER_ARCH:
        endings = ("<|eot|>", "<|end_of_text|>")
    else:
        endings = ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<turn|>", "<eos>")
    return {tokenizer.special_tokens[s] if s in tokenizer.special_tokens else tokenizer.ids[s]
            for s in endings if s in tokenizer.special_tokens or s in tokenizer.ids}


def tokenize_chat_prompt(tokenizer, messages, *, think=None, continue_final=None, arch="", media=None):
    """Return native prompt IDs and whether the generation starts inside reasoning."""
    if arch == DEEPSEEK_ARCH:
        from serve.models.deepseek41_encoding import ASSISTANT_SP_TOKEN, thinking_start_token
        prompt, plain = _deepseek_text_prompt(messages, think=think, continue_final=continue_final,
                                              add_generation_prompt=(continue_final is None),
                                              control_tokens=tuple(tokenizer.special_tokens))
        in_think = (continue_final == "reasoning_content" or
                    (continue_final is None and prompt.endswith(ASSISTANT_SP_TOKEN + thinking_start_token)
                     and bool(messages) and messages[-1].get("role") in ("user", "system", "developer")))
        args = {"plain": plain} if plain else {}
        return tokenizer.encode(prompt, parse_special=True, **args), in_think

    if arch == MUSEGLIMMER_ARCH:
        from serve.frontend import mark_think_literals, unmark_think_literals
        from serve.models.museglimmer import MuseGlimmer
        dialect = MuseGlimmer()
        tags = dialect.literal_tags(tuple(tokenizer.special_tokens))
        rows, _, _ = mark_think_literals(messages, None, tags)
        opts = {}
        if think is False:
            opts["reasoning_effort"] = "low"
        elif isinstance(think, str):
            opts["reasoning_effort"] = dialect.effort_level(think)
        for m in rows:
            if m.get("thinking") and not m.get("reasoning_content"):
                m["reasoning_content"] = m["thinking"]
        prompt = tokenizer.muse_template.render(rows, add_generation_prompt=continue_final is None, **opts)
        if continue_final:
            tail = rows[-1].get(continue_final)
            if not tail or tail not in prompt:
                raise ValueError("Muse Glimmer 이어쓰기 위치를 확인할 수 없습니다.")
            prompt = prompt[:prompt.rindex(tail) + len(tail)]
        for marker, expansion in media or ():
            if prompt.count(marker) != 1:
                raise ValueError("Muse Glimmer 템플릿에서 미디어 위치가 일치하지 않습니다.")
            prompt = prompt.replace(marker, expansion)
        prompt, plain = unmark_think_literals(prompt, tags)
        return tokenizer.encode(prompt, parse_special=True, plain=plain), continue_final == "reasoning_content"

    template = getattr(tokenizer, "__dict__", {}).get("selected_template")
    if template is not None:
        rows = []
        for m in messages:
            content = m.get("content", "")
            if isinstance(content, list):
                content = "\n".join(p["text"] for p in content if p.get("type") in ("text", "input_text"))
            rows.append({**m, "content": content, "reasoning_content": m.get("reasoning_content") or m.get("thinking", "")})
        options = dict(tokenizer.template_tokens)
        if think is not None:
            options["enable_thinking"] = bool(think)
            if isinstance(think, str):
                options["reasoning_effort"] = think
        prompt = template.render(rows, add_generation_prompt=continue_final is None, **options)
        if continue_final:
            tail = rows[-1].get(continue_final) or rows[-1]["content"]
            if not tail or tail not in prompt:
                raise ValueError("GGUF 템플릿에서 이어쓰기 위치를 확인할 수 없습니다.")
            prompt = prompt[:prompt.rindex(tail) + len(tail)]
        return tokenizer.encode(prompt, parse_special=True), (prompt.rstrip().endswith("<think>") or
                                                             continue_final == "reasoning_content")

    from .native_thinking import FLASH_EFFORTS
    if arch == "qwen4exp" and isinstance(think, str) and think in FLASH_EFFORTS:
        if continue_final:
            raise ValueError("이어 쓰는 답변의 사고 강도는 바꿀 수 없습니다.")
        from serve.frontend import literal_tags, mark_think_literals, unmark_think_literals
        tags = literal_tags(tuple(tokenizer.special_tokens))
        clean, _, _ = mark_think_literals(messages, None, tags)
        prompt = _flash_thinking_template().render(clean, reasoning_effort=think, enable_thinking=True)
        prompt, plain = unmark_think_literals(prompt, tags)
        return tokenizer.encode(prompt, parse_special=True, plain=plain), prompt.rstrip().endswith("<think>")

    prompt = format_chatml_prompt(messages, think=think, continue_final=continue_final,
                                  add_generation_prompt=(continue_final is None), arch=arch)
    return (tokenizer.encode(prompt, parse_special=True),
            prompt.rstrip().endswith("<think>") or continue_final == "reasoning_content")


@lru_cache(maxsize=1)
def _flash_thinking_template():
    from serve.frontend import ChatTemplate
    return ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "serve" / "chat_template.jinja")


def format_chatml_prompt(
    messages: list[dict[str, Any]],
    *,
    think: Optional[Any] = None,
    continue_final: Optional[str] = None,
    add_generation_prompt: bool = True,
    arch: str = "",
    plain_spans: list[tuple[int, int]] | None = None,
) -> str:
    """Format OpenAI-style messages using the selected model's turn format."""
    if arch == DEEPSEEK_ARCH:
        prompt, _ = _deepseek_text_prompt(messages, think=think, continue_final=continue_final,
                                         add_generation_prompt=add_generation_prompt)
        return prompt
    def turn(prefix, content, suffix):
        if plain_spans is not None and content:
            start = sum(map(len, parts)) + len(prefix)
            plain_spans.append((start, start + len(content)))
        parts.append(prefix + content + suffix)

    if arch == MUSEGLIMMER_ARCH:
        parts = ["<|begin_of_text|>"]
        effort = think if isinstance(think, str) and think in ("low", "medium", "high", "xhigh") else None
        for msg in messages:
            role = str(msg.get("role") or "user")
            raw_content = msg.get("content", "")
            if isinstance(raw_content, list):
                content = "\n".join(str(p.get("text") or "") for p in raw_content if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
            else:
                content = str(raw_content or "")
            if role == "assistant":
                reasoning = str(msg.get("reasoning_content") or msg.get("thinking") or "").strip()
                if reasoning:
                    turn("<|start|>assistant to=self<|message|>", reasoning, "<|eom|>")
                turn("<|start|>assistant to=user<|message|>", content, "<|eot|>")
            else:
                turn(f"<|start|>{role}<|message|>", content, "<|eot|>")
        if add_generation_prompt:
            if effort:
                parts.append(f"<|start|>developer<|message|>Reasoning: {effort}<|eot|>")
            parts.append("<|start|>assistant")
        return "".join(parts)

    if arch == "gemma4":
        parts = ["<bos>"]
        want_think = think is True
        injected_think = False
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
            if want_think and not injected_think and role == "system":
                turn(f"<|turn>{role}\n<|think|>", content, "<turn|>\n")
                injected_think = True
            else:
                turn(f"<|turn>{role}\n", content, "<turn|>\n")
        if want_think and not injected_think:
            parts.insert(1, "<|turn>system\n<|think|><turn|>\n")
            if plain_spans is not None:
                shift = len("<|turn>system\n<|think|><turn|>\n")
                plain_spans[:] = [(a + shift, b + shift) for a, b in plain_spans]
        if continue_final is not None:
            if parts and parts[-1].endswith("<turn|>\n"):
                parts[-1] = parts[-1][: -len("<turn|>\n")]
            return "".join(parts)
        if add_generation_prompt:
            if think is False:
                parts.append("<|turn>model\n<|channel>thought\n<channel|>")
            else:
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
        turn(f"<|im_start|>{role}\n", content, "<|im_end|>\n")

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
        if think is True:
            parts.append("<think>\n")
        elif think is False or (isinstance(think, str) and think.lower() in ("false", "off", "none", "0")):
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
        DEEPSEEK_ARCH: {"fp16", "fp8"},
        "gemma4": {"fp16", "fp8"},
        MUSEGLIMMER_ARCH: {"fp16", "fp8", "int8", "nvfp4"},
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


class _MuseStreamSplitter:
    """Keep the recipient even when protocol tokens arrive in separate chunks."""
    def __init__(self, state="header"):
        from serve.models.museglimmer import GlimmerParser
        self.parser = GlimmerParser()
        self.parser.state = state

    @staticmethod
    def _pieces(events):
        return tuple("".join(e.text for e in events if e.kind == kind) for kind in ("reasoning", "content"))

    def feed(self, text):
        return self._pieces(self.parser.feed(text))

    def flush(self):
        return self._pieces(self.parser.finish())


@dataclass(frozen=True)
class _DecodeTextCheckpoint:
    """The bytes/tag parser state at a native token boundary, before either flushes."""

    utf8_state: tuple[bytes, int]
    in_think: bool
    saw_think_close: bool
    pending_tag: str
    muse_state: str = ""

    @classmethod
    def capture(cls, decoder: codecs.IncrementalDecoder, splitter: _ThinkStreamSplitter) -> "_DecodeTextCheckpoint":
        if isinstance(splitter, _MuseStreamSplitter):
            return cls(decoder.getstate(), False, False, splitter.parser.buf, splitter.parser.state)
        return cls(decoder.getstate(), splitter.in_think, splitter.saw_think_close, splitter.buf)

    def restore(self) -> tuple[codecs.IncrementalDecoder, _ThinkStreamSplitter]:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        decoder.setstate(self.utf8_state)
        if self.muse_state:
            muse = _MuseStreamSplitter(self.muse_state)
            muse.parser.buf = self.pending_tag
            return decoder, muse
        splitter = _ThinkStreamSplitter(self.in_think)
        splitter.saw_think_close = self.saw_think_close
        splitter.buf = self.pending_tag
        return decoder, splitter


@dataclass
class LoadedState:
    model_id: str
    arch: str
    model_path: str
    engram_path: str
    context: int
    kv: str
    load_s: float
    ready_line: str
    engine_exe: str
    execution_signature: tuple[Any, ...]
    module_ids: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _ExactNativeCheckpoint:
    handle: str
    process: subprocess.Popen[str]
    signature: tuple[Any, ...]
    model_id: str
    native_id: int
    original_prompt_n: int
    token_ids: tuple[int, ...]
    text: _DecodeTextCheckpoint


class BasalamaEngineSession:
    """Manages one resident Basalt `--serve` engine process with clean load/unload/stream/cancel."""

    def __init__(self, config: BasalamaConfig, catalog: ModelCatalog):
        self.config = config
        self.catalog = catalog
        self._lock = threading.RLock()
        self._gen_lock = threading.RLock()
        self.placement_lock = threading.RLock()
        self._named_cache = None
        self._progress: dict[str, Any] = {}
        self.last_request_error = ""
        self._stack: Optional[ExitStack] = None
        self._proc: Optional[subprocess.Popen[str]] = None
        self._messages: Optional[queue.Queue[str]] = None
        self._log_tail: list[str] = []
        self._tokenizer = None
        self._expert_activity: Optional[ExpertActivity] = None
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
        self._control_lock = threading.RLock()
        self._chat_owner = None
        self.pending_settings = set()
        self._vision = None
        self._vision_config = None
        self._native_live_control = False
        self._native_exact_continue = False
        self._native_literal_input = False
        self._input_ready = False
        self._input_last: Optional[dict[str, Any]] = None
        self._next_input_edit = 0
        self._exact_record: Optional[_ExactNativeCheckpoint] = None
        self._next_control_id = 0
        self._control_id: Optional[int] = None
        self._native_pause_wanted = False
        self._native_paused = False
        self._native_inference_phase = "idle"
        self._request_tps_limit: Optional[float] = None
        self.live_tps_limit: Optional[float] = None
        self.active_modules: dict[str, str] = {}
        self.spec_mode: str = "off"
        self.saved_settings_getter = None
        self._split_resident: Optional[dict[str, Any]] = None

    def cache_status(self, body):
        if not isinstance(body, dict) or body.get("action") not in (None, "placements"):
            raise ValueError("Only cache listing and drop_ids are supported")
        if not self._gen_lock.acquire(blocking=False):
            raise RuntimeError("Inference is in progress")
        try:
            if not self.state or not self._proc or self._proc.poll() is not None:
                return {"session": None, "entries": []}
            if body.get("model") not in (None, self.state.model_id):
                raise ValueError("Loaded model changed")
            if self._named_cache is None:
                raise ValueError("Native engine lacks named RAM cache support")
            return dict(self._named_cache.status(self, body.get("drop_ids", [])), model=self.state.model_id)
        finally:
            self._gen_lock.release()

    def expert_rank_source(self, pid=None):
        """Resolve the profile actually passed to the resident process, never pending settings."""
        with self._lock:
            proc = self._proc
            segments = ()
            if proc is None or proc.poll() is not None:
                native = (self._split_resident or {}).get("native")
                if native is None or getattr(native, "broken", False):
                    return None, ()
                proc = native.process
                segments = tuple(tuple(pair) for pair in native.segments)
            if proc.poll() is not None or (pid is not None and proc.pid != pid):
                return None, ()
            args = getattr(proc, "args", ())
            if isinstance(args, (list, tuple)) and "--expert-profile" in args:
                index = args.index("--expert-profile") + 1
                if index < len(args):
                    return Path(args[index]), segments
            return None, segments

    def expert_activity(self) -> dict[str, Any]:
        st = self.status()
        activity = self._expert_activity
        if self.state is not None and self._proc is not None and self._proc.poll() is None and activity is not None:
            payload = activity.view()
            if self._expert_activity is activity and self.state is not None and self.state.model_id == st.get("model"):
                return {**payload, "model": st["model"], "pid": getattr(self._proc, "pid", None), "segments": []}
        with self._lock:
            entry = self._split_resident
        if entry is not None:
            native = entry.get("native")
            payload = stage_activity(native, entry["model_id"])
            if payload:
                return {**payload, "segments": list(native.segments)}
        return {"supported": False, "live": False, "source": "unavailable", "layers": []}

    @staticmethod
    def _proc_mem_bytes(pid: int) -> tuple[int, int]:
        """Return (ram_bytes, gpu_bytes) for a local process PID."""
        ram_b = 0
        gpu_b = 0
        if os.name == "nt":
            try:
                import ctypes
                from ctypes import wintypes

                class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                handle = ctypes.windll.kernel32.OpenProcess(0x0400 | 0x0010, False, int(pid))
                if handle:
                    try:
                        pmc = PROCESS_MEMORY_COUNTERS()
                        pmc.cb = ctypes.sizeof(pmc)
                        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                            ram_b = int(pmc.WorkingSetSize)
                    finally:
                        ctypes.windll.kernel32.CloseHandle(handle)
            except Exception:
                pass
            try:
                usage = _dedicated_memory()
                if pid in usage:
                    return ram_b, usage[pid]
            except (OSError, AttributeError):
                pass
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                timeout=2,
                text=True,
            )
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == int(pid):
                    gpu_b += int(float(parts[1])) * 1024 * 1024
        except Exception:
            pass
        return ram_b, gpu_b

    def residency_snapshot(self) -> dict[str, Any]:
        """Return `illama.residency.v1` snapshot for the local solo or distributed front engine."""
        from .stage_model import split_kv_cache
        procs: list[dict[str, Any]] = []
        with self._lock:
            solo_proc = self._proc if (self._proc is not None and self._proc.poll() is None and self.state is not None) else None
            solo_state = self.state if solo_proc is not None else None
            split_entry = self._split_resident
        if solo_proc is not None and solo_state is not None:
            ram_b, gpu_b = self._proc_mem_bytes(solo_proc.pid)
            kv_k, kv_v = split_kv_cache(solo_state.kv)
            procs.append({
                "pid": solo_proc.pid,
                "name": f"Basalt 단독 · {solo_state.model_id}",
                "gpu_bytes": gpu_b,
                "ram_bytes": ram_b,
                "components": [{
                    "kind": "layers",
                    "name": f"{solo_state.model_id} (전체 레이어)",
                    "model": solo_state.model_id,
                    "context": solo_state.context,
                    "cache_k": kv_k,
                    "cache_v": kv_v or kv_k,
                    "actual_locations": ["GPU 0", "RAM"] if ram_b > 0 else ["GPU 0"],
                    "gpu_bytes": gpu_b,
                    "ram_bytes": ram_b,
                    "allocation_source": "engine-allocator",
                }],
            })
        elif split_entry is not None:
            sn = split_entry.get("native")
            if sn is not None and not getattr(sn, "broken", False) and sn.process.poll() is None:
                ram_b, gpu_b = self._proc_mem_bytes(sn.process.pid)
                kv_k, kv_v = split_kv_cache(split_entry.get("kv") or "fp16")
                segs = getattr(sn, "segments", None) or [(sn.shape.get("lo", 0), sn.shape.get("hi", 0))]
                seg_label = ", ".join(f"{a}–{b - 1}층" for a, b in segs)
                procs.append({
                    "pid": sn.process.pid,
                    "role": "front",
                    "name": f"Basalt 분산 · {split_entry['model_id']} ({seg_label})",
                    "gpu_bytes": gpu_b,
                    "ram_bytes": ram_b,
                    "components": [{
                        "kind": "layers",
                        "name": f"{split_entry['model_id']} · {seg_label}",
                        "model": split_entry["model_id"],
                        "context": split_entry.get("context") or 0,
                        "cache_k": kv_k,
                        "cache_v": kv_v or kv_k,
                        "actual_locations": ["GPU 0", "RAM"] if ram_b > 0 else ["GPU 0"],
                        "gpu_bytes": gpu_b,
                        "ram_bytes": ram_b,
                        "allocation_source": "engine-allocator",
                    }],
                })
        host_ram, host_gpu = self._proc_mem_bytes(os.getpid())
        return {
            "schema": "illama.residency.v1",
            "state": "ready",
            "sampled_at": time.time(),
            "host_process": {
                "pid": os.getpid(),
                "name": "basalama 서버 · 매니저",
                "ram_bytes": host_ram,
                "gpu_bytes": host_gpu,
            },
            "processes": procs,
        }

    def cancel_chat(self, generation):
        with self._control_lock:
            if generation and generation == self._chat_owner and self._native_live_control:
                self.cancel_active()

    def control_chat(self, generation, *, paused=None, limit=None):
        with self._control_lock:
            if (not generation or self._chat_owner != generation or self._control_id is None
                    or not self._native_live_control or not self._proc or self._proc.poll() is not None):
                raise ValueError("제어할 수 있는 현재 단독 생성이 없습니다.")
            if paused is not None:
                if type(paused) is not bool:
                    raise ValueError("paused must be boolean")
                result = self.set_paused(paused)
                if not result.get("accepted"):
                    raise ValueError(result.get("error", "일시정지 제어 실패"))
                return
            if type(limit) is not int or not 0 <= limit <= 1000:
                raise ValueError("TPS 제한은 0~1000의 정수여야 합니다.")
            if not self._proc.stdin:
                raise ValueError("엔진 제어 연결이 없습니다.")
            self._proc.stdin.write(f"CONTROL {self._control_id} RATE {limit}\n")
            self._proc.stdin.flush()
            self._request_tps_limit = self._rate_limit(limit)

    def set_paused(self, paused: bool) -> dict[str, Any]:
        with self._control_lock:
            proc = self._proc
            if self._native_live_control and proc is not None and proc.poll() is None:
                if self._control_id is None or not proc.stdin:
                    return {"accepted": False, "paused": False, "scope": "inference",
                            "inference_paused": False, "error": "No active inference request."}
                try:
                    proc.stdin.write(f"CONTROL {self._control_id} {'PAUSE' if paused else 'RESUME'}\n")
                    proc.stdin.flush()
                except (OSError, ValueError):
                    return {"accepted": False, "paused": self._native_pause_wanted, "scope": "inference",
                            "inference_paused": self._native_paused, "error": "Engine control pipe is closed."}
                self._native_pause_wanted = bool(paused)
                return {"accepted": True, "paused": self._native_pause_wanted, "scope": "inference",
                        "inference_paused": self._native_paused,
                        "inference_phase": self._native_inference_phase,
                        "pending": self._native_pause_wanted != self._native_paused}
            if paused:
                self._pause_event.clear()
            else:
                self._pause_event.set()
            return {"paused": not self._pause_event.is_set(), "scope": "output", "inference_paused": False}

    def _control_state(self, proc: subprocess.Popen[str], line: str) -> None:
        fields = line.split()
        if len(fields) != 3 or len(fields[1]) > 20 or not fields[1].isdigit() or fields[2] not in ("paused", "running"):
            return
        with self._control_lock:
            if self._proc is proc and self._control_id == int(fields[1]):
                self._native_paused = fields[2] == "paused"
                self._native_inference_phase = "decode_paused" if self._native_paused else "decode"

    def _literal_input_frame(self, proc: subprocess.Popen[str], line: str) -> None:
        fields = line.split()
        if len(fields) not in (2, 7) or any(not x.isascii() or not x.isdecimal() or len(x) > 20
                                            for x in (fields[1:2] if len(fields) == 2 else
                                                      [fields[i] for i in (1, 2, 4, 5)])):
            return
        job = int(fields[1])
        with self._control_lock:
            if self._proc is not proc or self._control_id != job or not self._native_literal_input:
                return
            if fields[0] == "CONTROL_INPUT_READY" and len(fields) == 2:
                self._input_ready = True
            elif fields[0] == "CONTROL_INPUT_CLOSED" and len(fields) == 2:
                self._input_ready = False
            elif fields[0] == "CONTROL_INPUT" and len(fields) == 7:
                edit, state, committed, total, detail = int(fields[2]), fields[3], int(fields[4]), int(fields[5]), fields[6]
                if not self._input_last or self._input_last.get("state") != "submitted" or self._input_last["edit"] != edit:
                    return
                expected = self._input_last["tokens"]
                valid = ((state == "applied" and total == committed == expected)
                         or (state == "interrupted" and total == expected and 0 <= committed < total)
                         or (state == "rejected" and committed == 0 and total in (0, expected)))
                if valid:
                    self._input_last = {**self._input_last, "state": state, "committed": committed, "detail": detail}

    def literal_live_input_state(self) -> dict[str, Any]:
        """Private local adapter state; the caller must also bind the job to its chat."""
        with self._control_lock:
            live = (self._native_literal_input and self._input_ready and self._control_id is not None
                    and self._proc is not None and self._proc.poll() is None)
            status = dict(self._input_last) if self._input_last else None
            return {"available": live and (status is None or status["state"] != "submitted"),
                    "job": self._control_id if live else None, "last": status}

    def submit_literal_live_input(self, job: int, text: str, *, force: bool = False) -> dict[str, Any]:
        """Submit literal text, without templates. A native commit receipt is success, not this write."""
        if not isinstance(text, str) or not text or len(text) > 4096:
            raise ValueError("Live input must be nonempty and no longer than 4 KiB of UTF-8.")
        try:
            encoded_length = len(text.encode("utf-8"))
        except UnicodeError as exc:
            raise ValueError("Live input must be valid UTF-8.") from exc
        if encoded_length > 4096:
            raise ValueError("Live input must be nonempty and no longer than 4 KiB of UTF-8.")
        with self._control_lock:
            proc, tokenizer = self._proc, self._tokenizer
            if (not self._native_literal_input or not self._input_ready or job != self._control_id
                    or self._control_id is None or proc is None or proc.poll() is not None or not tokenizer):
                raise ValueError("This generation is not accepting literal input.")
        ids = tokenizer.encode(text, parse_special=False, plain=[(0, len(text))])
        if not 1 <= len(ids) <= 128 or any(type(i) is not int or not 0 <= i <= 2147483647 for i in ids):
            raise ValueError("Live input must produce 1–128 valid token IDs.")
        with self._control_lock:
            if (proc is not self._proc or tokenizer is not self._tokenizer or job != self._control_id
                    or not self._input_ready or proc.poll() is not None or proc.stdin is None):
                raise ValueError("This generation ended before the input could be submitted.")
            if any(i in self._eos_ids for i in ids):
                raise ValueError("Live input cannot contain a native stop token.")
            if self._input_last and self._input_last["state"] == "submitted":
                raise ValueError("Another literal input is still pending.")
            self._next_input_edit += 1
            edit = self._next_input_edit
            self._input_last = {"job": job, "edit": edit, "state": "submitted", "tokens": len(ids)}
            try:
                wire = ",".join(map(str, ids))
                proc.stdin.write(f"CONTROL {job} {'FORCE' if force else 'INPUT'} {edit} {wire}\n")
                proc.stdin.flush()
            except (OSError, ValueError) as exc:
                self._input_last["state"] = "unconfirmed"
                raise RuntimeError("Engine input pipe is closed; a commit was not confirmed.") from exc
            return dict(self._input_last)

    def _clear_live_job(self) -> None:
        with self._control_lock:
            self._control_id = None
            self._chat_owner = None
            self._native_pause_wanted = self._native_paused = False
            self._native_inference_phase = "idle"
            self._request_tps_limit = None
            self._input_ready = False
            if self._input_last and self._input_last["state"] == "submitted":
                self._input_last["state"] = "unconfirmed"

    @staticmethod
    def _rate_limit(tps: Optional[float]) -> Optional[float]:
        if tps is None:
            return None
        value = float(tps)
        if value == 0:
            return None
        if not 0.01 <= value <= 10000:
            raise ValueError("TPS limit must be 0 (disabled), or from 0.01 to 10000.")
        return value

    def set_tps_limit(self, tps: Optional[float]) -> dict[str, Any]:
        with self._control_lock:
            try:
                requested = self._rate_limit(tps)
            except (TypeError, ValueError, OverflowError) as exc:
                return {"accepted": False, "tps_limit": self.live_tps_limit, "error": str(exc)}
            proc = self._proc
            native = self._native_live_control and proc is not None and proc.poll() is None
            active = native and self._control_id is not None
            effective = requested if requested is not None else self._request_tps_limit
            if active and proc is not None:
                if not proc.stdin:
                    return {"accepted": False, "tps_limit": self.live_tps_limit, "error": "No engine control pipe."}
                try:
                    proc.stdin.write(f"CONTROL {self._control_id} RATE {effective or 0}\n")
                    proc.stdin.flush()
                except (OSError, ValueError):
                    return {"accepted": False, "tps_limit": self.live_tps_limit, "error": "Engine control pipe is closed."}
            self.live_tps_limit = requested
            return {"accepted": True, "tps_limit": requested, "scope": "decode_windows" if native else "output",
                    "active": active, "effective_tps_limit": effective}

    def inject_live_input(self, text: str) -> dict[str, Any]:
        return {"accepted": False, "supported": False,
                "error": "Live input requires a supported local Chat generation; this public endpoint cannot bind to it."}

    def reload_config(self, config: BasalamaConfig, catalog: ModelCatalog) -> None:
        with self._lock:
            self.config = config
            self.catalog = catalog

    @contextmanager
    def reserve_idle_engine(self, *, require_unloaded: bool = True):
        """Reserve the local execution lifecycle for an opt-in split test."""
        if not self._gen_lock.acquire(blocking=False):
            raise RuntimeError("이 PC의 Basalama 엔진이 사용 중입니다.")
        try:
            with self._lock:
                if require_unloaded and self._proc is not None and self._proc.poll() is None:
                    raise RuntimeError("분산 테스트 전에 이 PC의 단독 실행 모델을 내려야 합니다.")
                config, catalog = self.config, self.catalog
            yield config, catalog
        finally:
            self._gen_lock.release()

    @contextmanager
    def _loading(self, model_id: str):
        with self._gen_lock, self._lock:
            self._progress = {"target": model_id, "started": time.monotonic(), "step": "모델 및 모듈 확인"}
            try:
                yield
            finally:
                self._progress = {}

    def _stage(self, step: str, **updates: Any) -> None:
        # Publish one immutable snapshot to status readers while load owns the lifecycle lock.
        current = self._progress
        if current:
            self._progress = {**current, "step": step, **updates}

    def get_resident_split(self, key: tuple[Any, ...]):
        """Return a live resident distributed NativeStage matching `key`, or None."""
        with self._lock:
            entry = self._split_resident
            if not entry:
                return None
            native = entry.get("native")
            alive = native is not None and not getattr(native, "broken", False) and native.process.poll() is None
            if not alive:
                self._split_resident = None
                try:
                    entry["stack"].close()
                except Exception:
                    pass
                return None
            return native if entry.get("key") == key else None

    def unload_solo_if_idle(self) -> bool:
        """Unload an idle standalone engine without touching split residency."""
        if not self._gen_lock.acquire(blocking=False):
            return False
        try:
            with self._lock:
                proc, stack = self._proc, self._stack
                if proc is None or proc.poll() is not None:
                    return False
                self._vision = self._vision_config = None
                self._proc = self._stack = self._messages = self._tokenizer = self.state = None
                self.phase = "idle"
                self._expert_activity = None
                self.active_modules = {}
                self.last_error = self.last_request_error = ""
                self._pause_event.set()
                self._clear_live_job()
                self._exact_record = None
                with self._control_lock:
                    self._native_live_control = False
                    self._native_exact_continue = False
                    self._native_literal_input = False
                    self._input_last = None
                try:
                    self._close_process(proc)
                finally:
                    if stack is not None:
                        stack.close()
                return True
        finally:
            self._gen_lock.release()

    def set_resident_split(self, key: tuple[Any, ...], native, stack: ExitStack, *,
                           model_id: str, arch: str, context: int, kv: str,
                           remote_peers: tuple[tuple[str, int, bytes], ...] = (),
                           route: str = "", placement_peers: dict | None = None) -> None:
        with self._lock:
            old = self._split_resident
            self._split_resident = {
                "key": key,
                "native": native,
                "stack": stack,
                "model_id": model_id,
                "arch": arch,
                "context": context,
                "kv": kv,
                "placement_peers": dict(placement_peers or {}),
                "remote_peers": tuple(remote_peers or ()),
                "route": route,
            }
        if old is not None and old.get("stack") is not stack:
            try:
                old["stack"].close()
            except Exception:
                pass

    def unload_split(self, *, remote: bool = True) -> None:
        with self._lock:
            entry = self._split_resident
            self._split_resident = None
        if entry is not None:
            try:
                entry["stack"].close()
            except Exception:
                pass
            if remote and entry.get("remote_peers"):
                from .native_stage import Peer
                for host, port, key in entry["remote_peers"]:
                    peer = None
                    try:
                        peer = Peer((host, port), key, timeout=25)
                        peer.call({"op": "unload"})
                    except Exception:
                        pass
                    finally:
                        if peer is not None:
                            try:
                                peer.close()
                            except Exception:
                                pass

    def status(self) -> dict[str, Any]:
        if not self._lock.acquire(timeout=0.02):
            progress = self._progress or {"started": time.monotonic()}
            return {
                "service": "basalama", "online": True, "loaded": False, "phase": "loading",
                "model": progress.get("target", ""), "context": progress.get("context", 0),
                "kv": progress.get("kv", ""), "error": "", "load_step": progress.get("step", "모델 전환"),
                "load_s": round(time.monotonic() - progress["started"], 1),
            }
        try:
            alive = self._proc is not None and self._proc.poll() is None
            if not alive and self.state is not None:
                self.state = None
                self.phase = "error"
                self.last_error = "엔진이 종료됐습니다. " + "\n".join(self._log_tail[-3:])
            with self._control_lock:
                native_control = alive and self._native_live_control
                inference_paused = native_control and self._native_paused
                inference_phase = self._native_inference_phase if native_control else None
                pause_wanted = self._native_pause_wanted if native_control else not self._pause_event.is_set()
            split_entry = self._split_resident
            split_alive = False
            if split_entry is not None:
                sn = split_entry.get("native")
                split_alive = (bool(split_entry.get("placement_peers")) if sn is None else
                               not getattr(sn, "broken", False) and sn.process.poll() is None)
                if not split_alive:
                    self._split_resident = None
                    try:
                        split_entry["stack"].close()
                    except Exception:
                        pass
                    split_entry = None
            solo_loaded = bool(self.state and alive)
            return {
                "service": "basalama",
                "online": True,
                "loaded": solo_loaded or split_alive,
                "phase": self.phase if solo_loaded else ("ready" if split_alive else self.phase),
                "model": self.state.model_id if solo_loaded else (split_entry["model_id"] if split_alive else ""),
                "split_route": split_entry.get("route", "") if split_alive else "",
                "engram": Path(self.state.engram_path).name if solo_loaded else "",
                "context": self.state.context if solo_loaded else (split_entry["context"] if split_alive else 0),
                "kv": self.state.kv if solo_loaded else (split_entry["kv"] if split_alive else ""),
                "load_s": round(self.state.load_s, 2) if solo_loaded else 0.0,
                "engine_exe": self.state.engine_exe if solo_loaded else (str(self.config.default_engine_exe) if self.config.default_engine_exe else ""),
                "paused": pause_wanted,
                "inference_control_supported": native_control,
                "inference_paused": inference_paused,
                "inference_phase": inference_phase,
                "inference_pause_pending": native_control and pause_wanted != inference_paused,
                "tps_limit": self.live_tps_limit,
                "spec_mode": self.spec_mode,
                "active_modules": dict(self.active_modules),
                "error": self.last_error,
                "request_error": self.last_request_error,
                "arch": self.state.arch if solo_loaded else (split_entry["arch"] if split_alive else ""),
            }
        finally:
            self._lock.release()

    def pick_default_engram(self, model: dict[str, Any], *, catalog: Optional[ModelCatalog] = None) -> Optional[str]:
        """Return explicit user selection if set, or single compatible engram if unambiguous."""
        sel = self.module_selections.get(model["id"], {}).get("engram-module")
        if sel:
            return sel
        mv = view_modules(self.catalog if catalog is None else catalog, model)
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
        with self._loading(model_id):
            self.unload_split()
            self.catalog.refresh()
            model = self.catalog.get(model_id)
            if not model:
                raise ValueError(f"모델을 찾을 수 없습니다: {model_id}")

            saved_all = self.saved_settings_getter(model["id"]) if callable(self.saved_settings_getter) else {}
            saved_sel = self.module_selections.get(model["id"], {})
            engram_sel = engram or saved_sel.get("engram-module") or (self.pick_default_engram(model) if model["arch"] == "qwen4exp" else None)
            mmproj_sel = mmproj or saved_sel.get("mmproj-module")
            dflash_sel = saved_sel.get("dflash-module") or saved_all.get("dflash-module")
            dspark_sel = saved_sel.get("dspark-module") or saved_all.get("dspark-module")
            mtp_sel = mtp or saved_sel.get("mtp-module")
            if mtp_sel in (None, "", "none") and dflash_sel not in (None, "", "none", "embedded"):
                mtp_sel = dflash_sel
            rank_sel = rank or saved_sel.get("rank-module")

            eff_kv = resolve_basalt_kv(
                model["arch"],
                str(kv or saved_all.get("kv-cache") or "fp16"),
                None if kv else (str(saved_all.get("kv-cache-v") or "") or None),
            )
            eff_ctx = int(context or saved_all.get("context") or 16384)
            has_draft_selection = mtp_sel not in (None, "", "none")
            opts = {"engram-module": engram_sel, "mmproj-module": mmproj_sel, "rank-module": rank_sel}
            applied = None
            if spec_mode is None:
                if model["arch"] == MUSEGLIMMER_ARCH:
                    has_muse_df = (model.get("dflash_embedded") and dflash_sel != "none") or (dflash_sel not in (None, "", "none", "embedded")) or has_draft_selection
                    eff_spec = "dflash" if has_muse_df and saved_all.get("draft") is not False else "off"
                elif model["arch"] == DEEPSEEK_ARCH and model.get("dspark_embedded"):
                    eff_spec = "dspark" if (saved_all.get("dspark") is True or dspark_sel == "embedded") else "off"
                elif model["arch"] == "qwen4exp" and saved_all.get("draft") is True and has_draft_selection:
                    # This picker holds both MTP and DFlash2. Use the validated file's
                    # header, not its filename or attachment directory, to choose the engine.
                    applied = apply_modules(self.catalog, model, {**opts, "mtp-module": mtp_sel}, allow_unchecked=False)
                    head = read_gguf_header(applied["mtp_path"]) or {}
                    if head.get("arch") == "qwen4exp-mtp" or (head.get("arch") == "qwen4exp" and int(head.get("mtp") or 0) >= 1):
                        eff_spec = "mtp"
                    elif head.get("dflash"):
                        eff_spec = "dflash"
                    else:
                        raise ValueError("선택한 추측 디코딩 모듈의 실행 방식을 확인할 수 없습니다.")
                elif model["arch"] == "qwen4exp" and model.get("mtp") and saved_all.get("draft") is True:
                    eff_spec = "mtp"
                else:
                    eff_spec = "lookup" if saved_all.get("draft") is True else "off"
            else:
                eff_spec = str(spec_mode).strip().lower()
            if eff_spec == "dflash2":
                eff_spec = "dflash"
            if eff_spec not in ("off", "lookup", "mtp", "dflash", "dspark"):
                raise ValueError(f"지원하지 않는 추측 디코딩 모드: {eff_spec}")
            native_deepseek = model["arch"] == DEEPSEEK_ARCH
            native_muse = model["arch"] == MUSEGLIMMER_ARCH
            if native_deepseek and model.get("format") != "basalt-pack":
                raise ValueError("DeepSeek 단독 실행에는 전체 .basalt 팩이 필요합니다. GGUF 레이어 조각은 분산 실행 전용입니다.")
            if native_muse and model.get("format") not in ("basalt-pack", "gguf"):
                raise ValueError("Muse Glimmer 실행에는 .gguf 또는 .basalt 파일이 필요합니다.")
            if eff_spec == "dspark" and not (native_deepseek and model.get("dspark_embedded") is True):
                raise ValueError("DSpark에는 드래프터가 내장된 DeepSeek .basalt 팩이 필요합니다.")
            if native_deepseek and eff_spec == "mtp":
                raise ValueError("DeepSeek Basalt 팩의 네이티브 초안 모드는 DSpark입니다.")
            if native_deepseek and model.get("dspark_embedded") and eff_spec == "lookup":
                raise ValueError("DSpark 내장 팩은 lookup 단독을 지원하지 않습니다. DSpark와 lookup을 함께 켜거나 둘 다 끄세요.")

            draft_max_raw = saved_all.get("draft-max")
            if native_muse and eff_spec not in ("off", "dflash"):
                raise ValueError("Muse Glimmer는 DFlash 2 또는 일반 디코딩만 지원합니다.")
            default_window = (model.get("dflash_block_size") or 16) if native_muse else 4
            draft_max = default_window if draft_max_raw in (None, "") else int(draft_max_raw)
            if eff_spec == "dspark" and (has_draft_selection or not 2 <= draft_max <= 8):
                raise ValueError("내장 DSpark는 외부 초안 모듈 없이 2~8개의 검증 단계를 지원합니다.")
            if eff_spec == "dflash":
                if native_muse:
                    if model.get("dflash_embedded") is not True and not has_draft_selection:
                        raise ValueError("Muse Glimmer DFlash 2를 사용하려면 내장 드래프터 또는 외부 DFlash2 모듈을 선택하세요.")
                    if not 2 <= draft_max <= default_window:
                        raise ValueError(f"Muse Glimmer DFlash 2는 2~{default_window}개의 검증 단계를 지원합니다.")
                else:
                    if model["arch"] != "qwen4exp":
                        raise ValueError("외부 DFlash2 모듈은 현재 Qwen4Exp 단독 실행만 지원합니다.")
                    if not has_draft_selection:
                        raise ValueError("DFlash2를 사용하려면 호환되는 외부 DFlash2 모듈을 선택하세요.")
                    if draft_max < 2:
                        raise ValueError("DFlash2를 사용하려면 draft-max가 2 이상이어야 합니다.")
            if eff_spec == "mtp" and has_draft_selection:
                if model["arch"] != "qwen4exp":
                    raise ValueError("외부 MTP 모듈은 현재 Qwen Flash Next 단독 실행만 지원합니다.")
                if draft_max < 2:
                    raise ValueError("MTP를 사용하려면 draft-max가 2 이상이어야 합니다.")

            if applied is None:
                opts["mtp-module"] = mtp_sel if eff_spec in ("dflash", "mtp") else None
                applied = apply_modules(self.catalog, model, opts, allow_unchecked=False)
            if applied.get("mtp_path"):
                applied["draft_kind"] = eff_spec
            engram_path = applied.get("engram_path") or ""
            engine_exe = self.config.default_engine_exe
            if not engine_exe or not engine_exe.is_file():
                raise RuntimeError("Basalt 실행 파일이 없습니다. build.bat으로 빌드하십시오.")
            profile = (
                basalt_expert_profile(Path(applied["rank_path"]), self.config.cache_dir,
                                      int(model.get("layers") or 0), int(model.get("expert_count") or 0))
                if applied.get("rank_path")
                else default_expert_profile(model["arch"], model.get("layers"), model.get("expert_count"))
            )
            # One decode row and no draft; the native exact/live path explicitly requires spec=1.
            spec_n = draft_max if eff_spec in ("mtp", "dflash", "lookup", "dspark") else 1
            dspark_lookup = eff_spec == "dspark" and saved_all.get("draft") is not False
            prefill_b = None
            if model["arch"] == "qwen4exp":
                prefill_b = "auto" if saved_all.get("batch-auto") else int(saved_all.get("batch") or 512)
            pool_workers = int(saved_all["threads"]) if prefill_b is not None and saved_all.get("threads") else None
            adaptive_expert_warm = model["arch"] == "qwen4exp" and saved_all.get("expert-prediction") is True
            vision = vision_config(model["arch"], applied.get("mmproj_path"), engine_exe, saved_all)
            cache_args = cache_options(saved_all)
            use_template = saved_all.get("chat-template") == "gguf"
            signature = (
                model["id"], applied["path"], str(engine_exe.resolve()), engram_path, eff_ctx, eff_kv,
                eff_spec, spec_n, prefill_b, pool_workers, adaptive_expert_warm, str(profile or ""), dspark_lookup,
                str(applied.get("mmproj_path") or ""), str(applied.get("mtp_path") or ""), vision, use_template, tuple(cache_args),
            )

            # Reuse if already loaded with identical config
            if (
                self.state
                and self._proc
                and self._proc.poll() is None
                and self.state.execution_signature == signature
            ):
                self._settings_applied(model["id"], saved_all)
                return self.status()

            self.unload()
            self.phase = "loading"
            self.last_error = self.last_request_error = ""
            self._stage("토크나이저 준비", context=eff_ctx, kv=eff_kv)

            stack = ExitStack()
            proc = reader = None
            try:
                t0 = time.monotonic()
                if native_muse:
                    self._stage("Muse Glimmer 참조 매니페스트 준비")
                    ref = stack.enter_context(open_model_reference(applied, engram_path or None, self.config.cache_dir))
                    manifest_path = ref.manifest_path.resolve()
                    from .deepseek_pack import load_pack_tokenizer
                    tok = load_pack_tokenizer(manifest_path)
                else:
                    if native_deepseek:
                        from .deepseek_pack import load_pack_tokenizer
                        tok = load_pack_tokenizer(Path(applied["path"]))
                    else:
                        tok = _load_basalt_tokenizer(Path(applied["path"]))
                    if use_template:
                        from serve.frontend import ChatTemplate
                        if native_deepseek or not getattr(tok, "gguf_template", None):
                            raise ValueError("이 모델에는 사용할 GGUF 채팅 템플릿이 없습니다.")
                        tok.selected_template = ChatTemplate(tok.gguf_template)
                    if vision and vision["resident"]:
                        from .chat_vision import Vision
                        self._vision = Vision(vision)
                        stack.callback(self._vision.close)
                    self._stage("가중치 변환 및 참조 데이터 준비")
                    ref = stack.enter_context(open_model_reference(applied, engram_path or None, self.config.cache_dir))
                    manifest_path = ref.manifest_path.resolve()
                if native_muse and eff_spec == "dflash" and not ref.dflash2_mounted:
                    raise ValueError("Muse Glimmer 내장 DFlash 2를 확인할 수 없습니다.")

                cmd = [
                    str(engine_exe.resolve()),
                    "--model",
                    str(manifest_path),
                    "--spec",
                    str(spec_n),
                    "--max-context",
                    str(eff_ctx),
                    "--max-new",
                    "2048",
                    "--kv",
                    eff_kv,
                    "--serve",
                    "--grammar",
                    "on", *cache_args,
                ]
                if native_muse and (model.get("vision_embedded") or applied.get("mmproj_path")):
                    cmd.append("--vision")
                if native_deepseek:
                    if eff_spec == "dspark" and not ref.dspark_mounted:
                        raise RuntimeError("DeepSeek 팩에서 내장 DSpark를 확인하지 못했습니다.")
                    cmd.extend(["--suffix-draft", "3" if eff_spec == "lookup" or dspark_lookup else "0"])
                if eff_spec == "dflash" and not native_muse:
                    if not ref.dflash2_mounted:
                        raise RuntimeError("선택한 DFlash2 모듈이 엔진 참조에 마운트되지 않았습니다.")
                    cmd.extend(["--drafter", "dflash2"])
                elif eff_spec == "mtp" and model["arch"] == "qwen4exp":
                    if has_draft_selection and not ref.mtp_mounted:
                        raise RuntimeError("선택한 MTP 모듈이 엔진 참조에 마운트되지 않았습니다.")
                    # Do not silently auto-fall back to another drafter.
                    cmd.extend(["--drafter", "mtp"])
                if prefill_b is not None:
                    cmd.extend(["--prefill", str(prefill_b), "--stats"])
                    if pool_workers is not None:
                        cmd.extend(["--pool-workers", str(pool_workers)])
                if adaptive_expert_warm:
                    cmd.extend(["--exp", "expert-prediction=1"])
                if applied.get("mmproj_path"):
                    pad = "<|image|>" if model["arch"] == "gemma4" else "<|image_pad|>"
                    pad_ids = tok.encode(pad, parse_special=True)
                    if len(pad_ids) != 1:
                        raise ValueError("모델에 이미지 패딩 토큰이 없습니다.")
                    cmd.extend(["--vision-external", "--image-pad-id", str(pad_ids[0])])
                if profile and profile.is_file():
                    cmd.extend(["--expert-profile", str(profile.resolve())])
                    if model["arch"] == "qwen4exp":
                        cmd.append("--resident-experts")
                if not (model["arch"] == "qwen4exp" and bool(model.get("expert_count"))):
                    from .stage_model import auto_kv_resident_cells
                    kv_res = auto_kv_resident_cells(model["arch"], eff_kv, eff_ctx, rear=False)
                    if kv_res is not None:
                        cmd.extend(["--kv-resident", str(kv_res)])

                self._stage("엔진 시작 및 가중치 로드")
                from .native_stage import _stage_process_env
                proc_env = _build_env()
                cuda_env = _stage_process_env(cmd)
                if cuda_env and cuda_env.get("PATH"):
                    proc_env["PATH"] = cuda_env["PATH"]
                if native_muse and model.get("vision_embedded"):
                    from .config import load_local_config
                    ffmpeg_dir = load_local_config().get("ffmpeg_dir")
                    if isinstance(ffmpeg_dir, str) and Path(ffmpeg_dir).is_absolute() and Path(ffmpeg_dir).is_dir():
                        proc_env["PATH"] = proc_env.get("PATH", "") + os.pathsep + ffmpeg_dir
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    env=proc_env,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                msg_q: queue.Queue[str] = queue.Queue()
                log_tail: list[str] = []
                expert_activity = ExpertActivity()
                expert_activity.control.write_lock = self._control_lock
                expert_capability = threading.Event()
                live_control_capability = threading.Event()
                exact_continue_capability = threading.Event()
                cache_capability = threading.Event()
                dry_capability = threading.Event()
                literal_input_capability = threading.Event()

                def _drain() -> None:
                    assert proc.stdout is not None
                    loading = True
                    try:
                        for line in proc.stdout:
                            clean = line.rstrip("\r\n")
                            if clean.startswith("INFO cards="):
                                expert_activity.feed_cards(clean.removeprefix("INFO cards="))
                                continue
                            if clean == "INFO named_cache=1":
                                cache_capability.set()
                                continue
                            if clean == "INFO dry=1":
                                dry_capability.set()
                                continue
                            if clean == "INFO live_control=1":
                                live_control_capability.set()
                                continue
                            if clean == "INFO exact_stop_continue=1":
                                exact_continue_capability.set()
                                continue
                            if clean == "INFO literal_live_input=1":
                                literal_input_capability.set()
                                continue
                            if clean.startswith(("CONTROL_INPUT_READY ", "CONTROL_INPUT_CLOSED ", "CONTROL_INPUT ")):
                                self._literal_input_frame(proc, clean)
                                continue
                            if clean.startswith("CONTROL_STATE "):
                                self._control_state(proc, clean)
                                continue
                            if clean == "INFO placement=1":
                                expert_activity.control.ready.set()
                                continue
                            if clean.startswith("PLACEMENT_REPLY "):
                                expert_activity.control.reply(clean)
                                continue
                            if clean.startswith("EXPERT_ACTIVITY "):
                                expert_activity.feed(clean)
                                continue
                            if clean == "INFO expert_activity=1":
                                expert_capability.set()
                                continue
                            if clean.startswith("XSLOT "):
                                msg_q.put(clean)
                                continue
                            log_tail.append(clean)
                            if len(log_tail) > 200:
                                del log_tail[:100]
                            if loading and clean.startswith("basalt load: weights "):
                                fields = clean.split()
                                if len(fields) == 5 and fields[3].isdigit() and fields[4].isdigit():
                                    pct = int(fields[3]) * 100 // max(1, int(fields[4]))
                                    self._stage(f"엔진 가중치 로드 {pct}%" if pct < 100 else "엔진 초기화")
                            if loading and "streaming from read-only GGUF" in clean:
                                self._stage("SSD 전문가 가중치를 GPU 캐시에 적재")
                            if clean.startswith(("READY", "ENC ", "NCACHE ", "NCACHE_HIT ", "T ", "DONE", "ERR", "EXACT_STOP ", "EXACT_REUSED ")):
                                loading = False
                                msg_q.put(clean)
                    finally:
                        msg_q.put("EOF")

                reader = threading.Thread(target=_drain, daemon=True)
                reader.start()
                # Streaming experts may take longer than a dense model to read from disk.
                ready_timeout = 600 if model.get("expert_count") else 180
                try:
                    ready = msg_q.get(timeout=ready_timeout)
                except queue.Empty:
                    ready = f"엔진 시작 후 {ready_timeout}초 동안 READY 신호 없음"
                if not ready.startswith("READY"):
                    cause = next((x for x in reversed(log_tail) if ": error:" in x), "")
                    detail = cause or "\n".join(log_tail[-4:])[-1100:]
                    hint = ""
                    if native_muse and ("unknown argument" in cause or "museglimmer" in cause and "build" in cause):
                        hint = "Muse Glimmer와 --spec, --kv를 지원하는 basalama 엔진으로 다시 빌드하세요."
                    if "KV pool" in cause and model["arch"] == "gemma4":
                        hint = "컨텍스트를 낮추세요." if eff_kv == "fp8" else "컨텍스트를 낮추거나 K/V 모두 FP8로 선택하세요."
                    elif "RAM ran out" in cause:
                        hint = "시스템 RAM이 부족합니다. 다른 작업의 메모리 사용량을 확인하세요."
                    raise RuntimeError(f"{model_id} (CTX {eff_ctx}, KV {eff_kv}) READY 실패: {ready}\n{detail}\n{hint}".strip())
                if expert_capability.is_set():
                    assert proc.stdin is not None
                    proc.stdin.write("EXPERT_ACTIVITY\n")
                    proc.stdin.flush()
                control = expert_activity.control
                if control.ready.is_set():
                    control.execute(proc, {"action": "policy", "pid": proc.pid, **control.policy}, binary=False)
                if ref is not None:
                    ref.release_ram_mappings()

                load_s = time.monotonic() - t0
                eos_ids = native_stop_ids(tok, model["arch"])

                self._stack = stack
                self._proc = proc
                self._messages = msg_q
                self._log_tail = log_tail
                self._expert_activity = expert_activity if expert_capability.is_set() else None
                with self._control_lock:
                    self._native_live_control = live_control_capability.is_set()
                    self._named_cache = NamedCache() if cache_capability.is_set() else None
                    self._native_dry = dry_capability.is_set()
                    self._native_exact_continue = self._native_live_control and exact_continue_capability.is_set()
                    self._native_literal_input = self._native_live_control and literal_input_capability.is_set()
                    if self._native_live_control:
                        self._pause_event.set()
                self._vision_config = vision
                self._load_options = dict(context=eff_ctx, kv=eff_kv, mmproj=mmproj, mtp=mtp,
                                          engram=engram, rank=rank, spec_mode=spec_mode)
                self._tokenizer = tok
                self._eos_ids = eos_ids
                self.state = LoadedState(
                    model_id=model["id"],
                    arch=model["arch"],
                    model_path=applied["path"],
                    engram_path=str(ref.engram_path) if native_deepseek and ref.engram_path else engram_path,
                    context=eff_ctx,
                    kv=eff_kv,
                    load_s=load_s,
                    ready_line=ready,
                    engine_exe=str(engine_exe.resolve()),
                    module_ids={f"{k}-module": v["id"] for k, v in applied.get("applied_modules", {}).items()},
                    execution_signature=signature,
                )
                self.spec_mode = eff_spec
                self.active_modules = {k: v["label"] for k, v in applied.get("applied_modules", {}).items()}
                self.phase = "ready"
                self._settings_applied(model["id"], saved_all)
                return self.status()
            except Exception as exc:
                self.phase = "error"
                self.last_error = str(exc) or type(exc).__name__
                self._proc = self._messages = self._stack = self._tokenizer = self.state = None
                try:
                    if proc is not None:
                        self._close_process(proc, failed=True)
                        if reader is not None and reader.ident is not None:
                            reader.join(timeout=2)
                finally:
                    stack.close()
                raise

    @staticmethod
    def _close_process(proc: subprocess.Popen[str], failed: bool = False) -> None:
        try:
            if proc.poll() is None:
                try:
                    if failed:
                        proc.terminate()
                    elif proc.stdin:
                        proc.stdin.write("QUIT\n")
                        proc.stdin.flush()
                    proc.wait(timeout=15)
                except (OSError, subprocess.TimeoutExpired):
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(timeout=10)
        finally:
            for pipe in (proc.stdin, proc.stdout):
                if pipe:
                    try:
                        pipe.close()
                    except OSError:
                        pass

    def _settings_applied(self, model_id, saved):
        # A save during a long load belongs to the next turn. Failed loads
        # must never clear a pending change on a still-resident model.
        self.pending_settings.discard(model_id)
        if callable(self.saved_settings_getter) and self.saved_settings_getter(model_id) != saved:
            self.pending_settings.add(model_id)

    def settings_changed(self, model_id, defer):
        self.pending_settings.add(model_id)
        if defer or not self._gen_lock.acquire(blocking=False):
            return False
        try:
            if self.phase != "ready" or not self.state or self.state.model_id != model_id:
                return False
            before = self._proc
            self.load(model_id)
            return self._proc is not before
        finally:
            self._gen_lock.release()

    def unload(self) -> dict[str, Any]:
        if self.phase == "generating":
            self._pause_event.set()
            self.cancel_active()
        with self._gen_lock, self._lock:
            self._vision = self._vision_config = None
            proc, stack = self._proc, self._stack
            self._proc = self._stack = self._messages = self._tokenizer = self.state = None
            self.phase = "idle"
            self._expert_activity = None
            self.active_modules = {}
            self.last_error = self.last_request_error = ""
            self._pause_event.set()
            self._clear_live_job()
            self._exact_record = None
            with self._control_lock:
                self._native_live_control = False
                self._native_exact_continue = False
                self._native_literal_input = False
                self._input_last = None
            try:
                if proc is not None:
                    self._close_process(proc)
            finally:
                if stack is not None:
                    stack.close()
                self.unload_split()
            return self.status()

    def cancel_active(self) -> None:
        with self._control_lock:
            proc = self._proc
            self._pause_event.set()
            if proc is not None and proc.poll() is None and proc.stdin:
                try:
                    if self._native_live_control:
                        if self._control_id is None:
                            return
                        proc.stdin.write(f"CONTROL {self._control_id} STOP\n")
                    else:
                        proc.stdin.write("STOP\n")
                    proc.stdin.flush()
                except (OSError, ValueError):
                    pass

    def _finish_abandoned_stream(self, timeout: float = 30.0) -> None:
        """Do not lend the engine pipe to a new request with old T/DONE queued."""
        self.cancel_active()
        messages, proc = self._messages, self._proc
        if messages is None or proc is None:
            return
        until = time.monotonic() + timeout
        while proc.poll() is None:
            left = until - time.monotonic()
            if left <= 0:
                break
            try:
                line = messages.get(timeout=min(left, 0.1))
            except queue.Empty:
                continue
            if line == "EOF" or line.startswith(("DONE", "ERR")):
                return
        # Bounded stop failed or the process exited. Make a later request
        # reload instead of mixing native output from two generations.
        self.unload()

    def _exact_supported_locked(self, model_id: Optional[str]) -> bool:
        return bool(self._native_exact_continue and self.spec_mode == "off" and self.state and self._proc
                    and self._proc.poll() is None and (model_id is None or self.state.model_id == model_id))

    def _exact_match_locked(self, model_id: Optional[str], handle: str) -> Optional[_ExactNativeCheckpoint]:
        prior = self._exact_record
        if (self._exact_supported_locked(model_id) and prior and self._proc is prior.process
                and prior.handle == handle and self.state.execution_signature == prior.signature
                and self.state.model_id == prior.model_id):
            return prior
        return None

    def exact_capture_supported(self, model_id: str) -> bool:
        """Report capability only for an idle resident native decode session."""
        if not self._gen_lock.acquire(blocking=False):
            return False
        try:
            return self.phase == "ready" and self._exact_supported_locked(model_id)
        finally:
            self._gen_lock.release()

    def exact_resume_available(self, model_id: str, handle: str) -> bool:
        """Private readiness for an opaque handle already held by an app principal."""
        if not self._gen_lock.acquire(blocking=False):
            return False
        try:
            return self.phase == "ready" and self._exact_match_locked(model_id, handle) is not None
        finally:
            self._gen_lock.release()

    def prepare_context(self, model_id, context):
        """Reserve the requested capacity before accepting a generation."""
        with self._gen_lock:
            entry = self.catalog.get(model_id)
            if not entry:
                self.catalog.refresh()
                entry = self.catalog.get(model_id)
            if not entry:
                raise ValueError("Unknown Basalama model")
            model_id = entry["id"]
            limit = entry.get("context_length")
            if type(context) is not int or context < 1 or (limit and context > limit):
                raise ValueError(f"{model_id} 요청 컨텍스트 {context}, 모델 한도 {limit} 토큰")
            reused = bool(self.state and self.state.model_id == model_id and self.state.context == context
                          and model_id not in self.pending_settings and self._proc and self._proc.poll() is None)
            if not reused:
                try:
                    self.load(model_id, context=context)
                except (MemoryError, OSError, RuntimeError) as exc:
                    detail = str(exc).lower()
                    if isinstance(exc, MemoryError) or any(x in detail for x in ("out of memory", "alloc", "vram", "메모리", "1455", "oom")):
                        raise ValueError(f"{model_id} 컨텍스트 {context} 토큰에 필요한 VRAM/RAM을 확보하지 못했습니다. 컨텍스트를 줄이거나 메모리를 확보하십시오.") from exc
                    raise
            if not self.state or self.state.model_id != model_id or self.state.context != context:
                raise RuntimeError(f"{model_id} 컨텍스트 {context} 적재 확인 실패")
            return {"model": model_id, "context": self.state.context, "reused": reused, "pid": self._proc.pid}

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
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        dry_multiplier: Optional[float] = None,
        dry_base: Optional[float] = None,
        dry_allowed_length: Optional[int] = None,
        illama_capture_output: Optional[str] = None,
        illama_ram_cache: Optional[dict] = None,
        tool_prompt: Optional[tuple[str, bool] | tuple[str, bool, Any]] = None,
        seed: Optional[int] = None,
        stop: Optional[list[str]] = None,
        think: Optional[Any] = None,
        continue_final: Optional[str] = None,
        grammar: Optional[dict[str, Any]] = None,
        tps_limit: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        live_id: Optional[str] = None,
        image_context: Optional[int] = None,
        requested_context: Optional[int] = None,
        _capture_exact: bool = False,
        _exact_continue: Optional[str] = None,
        _literal_live_input: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Stream the resident engine, with private opt-in exact solo stop/continue.

        _capture_exact asks the native engine to attest a deliberate stop.
        A matching _exact_continue uses only that one-shot handle, never text
        replay. Only the in-process local app invokes these private parameters;
        the OpenAI-compatible API cannot use them.
        """
        cache_spec = specification(illama_ram_cache) if illama_ram_cache is not None else None
        penalties = {"penalty_repeat": (repeat_penalty, 0.0, 100.0),
                     "penalty_present": (presence_penalty, -2.0, 2.0),
                     "penalty_freq": (frequency_penalty, -2.0, 2.0),
                     "dry_multiplier": (dry_multiplier, 0.0, 5.0),
                     "dry_base": (dry_base, 1.0, 5.0),
                     "dry_allowed_length": (dry_allowed_length, 0, 64)}
        for key, (value, lo, hi) in penalties.items():
            if value is not None and (type(value) not in (float, int) or not lo <= value <= hi
                                      or (key == "dry_allowed_length" and type(value) is not int)
                                      or (key == "penalty_repeat" and value == 0)):
                raise ValueError(f"Invalid sampling option {key}")
        sampling_values = (top_p, top_k, min_p, seed, *(v for v, _, _ in penalties.values()))
        with self._gen_lock, ExitStack() as request_files:
            prior = None
            embeddings = None
            media = None
            if _exact_continue is not None:
                # Never autoload, tokenize user text or fall back to a new request.
                prior = self._exact_match_locked(model_id, _exact_continue)
                if prior is None:
                    raise ValueError("Exact continuation no longer matches the resident model or request.")
                if (messages or tool_prompt or cache_spec or stop or continue_final is not None or grammar is not None or think is not None
                        or temperature != 0 or any(v is not None for v in sampling_values)
                        or self.spec_mode != "off"):
                    raise ValueError("Exact continuation cannot change the prompt, sampling or decode mode.")
            elif model_id:
                if isinstance(self.catalog, ModelCatalog):
                    model_id = self.catalog.canonical_id(model_id)
                if requested_context is not None:
                    self.prepare_context(model_id, requested_context)
                elif image_context and has_images(messages) and (self.catalog.get(model_id) or {}).get("arch") == MUSEGLIMMER_ARCH:
                    self.load(model_id, context=image_context)
                elif image_context and has_images(messages):
                    messages, embeddings, counts, start, pad = encode_request(
                        self, messages, request_files, cold=(model_id, image_context))
                elif (model_id in self.pending_settings or not self.state or self.state.model_id != model_id
                      or not self._proc or self._proc.poll() is not None):
                    self.load(model_id)
            if not self.state or not self._proc or self._proc.poll() is not None or not self._tokenizer or not self._messages:
                raise RuntimeError("모델이 로드되지 않았습니다.")

            if not embeddings and has_images(messages):
                if _capture_exact or _literal_live_input:
                    raise ValueError("이미지 입력은 정확한 이어쓰기와 함께 사용할 수 없습니다.")
                if self.state.arch == MUSEGLIMMER_ARCH:
                    from .chat_vision import encode_muse_media
                    messages, embeddings, media = encode_muse_media(self, messages, request_files)
                else:
                    messages, embeddings, counts, start, pad = encode_request(self, messages, request_files)
            self.last_request_error = ""
            self.phase = "generating"
            capture = None
            captured_done = False
            submitted = terminal = False
            try:
                if prior:
                    prompt_ids = prior.token_ids
                    utf8_dec, splitter = prior.text.restore()
                else:
                    if tool_prompt is not None:
                        if embeddings or (grammar and grammar.get("kind") != "tools") or continue_final or _capture_exact:
                            raise ValueError("Tool calls require a new text request")
                        prompt, starts_in_think, *spans = tool_prompt
                        args = {"plain": spans[0]} if spans and spans[0] else {}
                        prompt_ids = self._tokenizer.encode(prompt, parse_special=True, **args)
                    else:
                        prompt_ids, starts_in_think = tokenize_chat_prompt(
                            self._tokenizer, messages, think=False if grammar else think,
                            continue_final=continue_final, arch=self.state.arch, media=media,
                        )
                    if embeddings:
                        if media is None:
                            prompt_ids = expand_rows(self._tokenizer, prompt_ids, counts, start, pad)
                        if len(prompt_ids) + 1 >= self.state.context:
                            raise ValueError("이미지 포함 입력이 컨텍스트를 초과합니다.")
                    utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                    if self.state.arch == MUSEGLIMMER_ARCH:
                        splitter = _MuseStreamSplitter("reasoning" if starts_in_think else "content" if continue_final else "header")
                    else:
                        splitter = _ThinkStreamSplitter(starts_in_think=starts_in_think)
                if not prompt_ids:
                    raise ValueError("프롬프트 토큰이 비어 있습니다.")

                receipt = None
                if cache_spec:
                    if self._named_cache is None:
                        raise ValueError("Named RAM cache requires an updated native engine")
                    receipt = self._named_cache.begin(self, cache_spec)
                capture_exact = bool(prior or (
                    _capture_exact and self._native_exact_continue and self.spec_mode == "off"
                    and (temperature is None or temperature == 0)
                    and not stop and not grammar and continue_final is None
                    and all(v is None for v in sampling_values)
                ))
                literal_live_input = (
                    not prior and not tool_prompt and _literal_live_input and self._native_literal_input and self.spec_mode == "off"
                    and (temperature is None or temperature == 0)
                    and not stop and not grammar and continue_final is None
                    and all(v is None for v in sampling_values)
                )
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
                if dry_multiplier and not getattr(self, "_native_dry", False):
                    raise ValueError("DRY requires an updated native engine.")
                if dry_multiplier or repeat_penalty not in (None, 1) or presence_penalty or frequency_penalty:
                    opts.append("penalty_last_n=64")
                    for key, (value, _, _) in penalties.items():
                        if value is not None and (dry_multiplier or not key.startswith("dry_")):
                            opts.append(f"{key}={value}")
                if seed is not None:
                    opts.append(f"seed={int(seed)}")
                if capture_exact:
                    opts.append("capture_exact=1")
                if literal_live_input:
                    opts.append("live_input=1")

                room = self.state.context - len(prompt_ids) - (8 if capture_exact else 1)
                if requested_context is not None and room < int(max_tokens or 1024):
                    raise ValueError(f"{model_id} 입력 {len(prompt_ids)} + 출력 {max_tokens or 1024} + 예약 1 토큰이 컨텍스트 {self.state.context}을 초과합니다.")
                if capture_exact and room < 1:
                    raise ValueError("Exact continuation has no room in the resident context.")
                n_new = max(1, min(int(max_tokens or 1024), room))
                ids_csv = ",".join(str(x) for x in prompt_ids)
                opt_str = (" " + " ".join(opts)) if opts else ""
                if embeddings:
                    ids_csv = f"{embeddings} {ids_csv}"
                command_args = f"{n_new}{opt_str}{engine_key(grammar)} {ids_csv}\n"
                with self._control_lock:
                    native_control = self._native_live_control
                    job = None
                    self._input_ready = False
                    self._input_last = None
                    self._request_tps_limit = self._rate_limit(tps_limit)
                    if native_control:
                        self._next_control_id += 1
                        self._control_id = self._next_control_id
                        self._chat_owner = live_id
                        job = self._control_id
                        self._native_inference_phase = "pre_decode"
                        command = f"CGENI {job} " if embeddings else f"CGEN {job} "
                        if prior:
                            command = f"CCONT {job} "
                            command_args = f"{prior.native_id} {n_new} {ids_csv}\n"
                    else:
                        command = "GENI " if embeddings else "GEN "
                    assert self._proc.stdin is not None
                    effective_tps = self.live_tps_limit if self.live_tps_limit is not None else self._request_tps_limit
                    initial_rate = f"CONTROL {self._control_id} RATE {effective_tps}\n" if native_control and effective_tps else ""
                    if illama_capture_output is not None:
                        from .native_output_capture import begin
                        from .config import LOCAL_DIR
                        capture = begin(LOCAL_DIR, {"illama_capture_output": illama_capture_output})
                    submitted = True
                    self._exact_record = None
                    self._proc.stdin.write(command + command_args + initial_rate)
                    self._proc.stdin.flush()

                t0 = time.monotonic()
                first_t: Optional[float] = None
                gen_count = 0
                finish_reason = "stop"
                stop_sent = False
                stop_seqs = [s for s in (stop or []) if isinstance(s, str) and s]
                acc_text = ""
                draft_positions = DraftPositions()
                exact_ids: list[int] = []
                exact_stop_frame: Optional[list[str]] = None
                exact_invalid = False
                exact_ack = not prior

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

                    if msg.startswith("NCACHE_HIT "):
                        _, hit_key, hit_tokens = msg.split()
                        if receipt is not None and receipt["id"] == hit_key:
                            receipt["restored_tokens"] = int(hit_tokens)
                        continue
                    if msg.startswith("T "):
                        if not exact_ack:
                            raise RuntimeError("Native engine emitted tokens without validating the exact KV prefix.")
                        m = _T_RE.match(msg)
                        if not m:
                            continue
                        tid = int(m.group(1))
                        if capture is not None:
                            capture.token(tid, self._tokenizer)
                        if tid in self._eos_ids:
                            exact_invalid = True
                            if not stop_sent:
                                self.cancel_active()
                                stop_sent = True
                            continue
                        if capture_exact:
                            exact_ids.append(tid)

                        if first_t is None:
                            first_t = time.monotonic()
                        gen_count += 1

                        # Old binaries have no source-level pause. Deliberately
                        # retain only their output pacing semantics here.
                        while not native_control and not self._pause_event.is_set():
                            if cancel_event and cancel_event.is_set():
                                break
                            time.sleep(0.05)

                        piece = utf8_dec.decode(self._tokenizer.token_bytes(tid), final=False)
                        if piece:
                            r_delta, c_delta = ("", piece) if grammar or tool_prompt else splitter.feed(piece)
                            acc_text += c_delta
                            if stop_seqs and any(s in acc_text for s in stop_seqs):
                                if not stop_sent:
                                    self.cancel_active()
                                    stop_sent = True
                                    finish_reason = "stop"
                            if r_delta or c_delta:
                                yield {"reasoning": r_delta, "content": c_delta}

                        # Optional TPS pacing (zero overhead when unset)
                        eff_tps = self.live_tps_limit if self.live_tps_limit is not None else self._request_tps_limit
                        if not native_control and eff_tps and first_t is not None:
                            target_elapsed = gen_count / float(eff_tps)
                            actual_elapsed = time.monotonic() - first_t
                            if target_elapsed > actual_elapsed:
                                time.sleep(min(target_elapsed - actual_elapsed, 0.5))

                    elif msg.startswith("EXACT_REUSED ") and prior:
                        if exact_ack or msg.split() != ["EXACT_REUSED", str(len(prompt_ids) - 1)]:
                            raise RuntimeError("Native engine did not confirm the expected exact KV prefix.")
                        exact_ack = True

                    elif msg.startswith("EXACT_STOP ") and capture_exact:
                        if exact_stop_frame is not None:
                            exact_invalid = True  # duplicate evidence invalidates capture
                        exact_stop_frame = msg.split()

                    elif msg.startswith("XSLOT "):
                        draft_positions.feed(msg)

                    elif msg.startswith("DONE"):
                        terminal = captured_done = True
                        if capture is not None:
                            capture.event({"event": "engine_done", "summary": msg})
                        self._clear_live_job()
                        if not exact_ack:
                            raise RuntimeError("Native engine ended without validating the exact KV prefix.")
                        parts = msg.split()
                        original = prior.original_prompt_n if prior else len(prompt_ids)
                        handle = None
                        if (job and exact_ids and not exact_invalid and len(parts) >= 6 and parts[5] == "cancel"
                                and parts[1] == str(len(exact_ids)) and parts[2] == str(len(prompt_ids))
                                and exact_stop_frame == ["EXACT_STOP", str(job), str(original), str(len(exact_ids)),
                                                         str(len(prompt_ids) + len(exact_ids) - 1), str(exact_ids[-1])]):
                            handle = secrets.token_urlsafe(24)
                            self._exact_record = _ExactNativeCheckpoint(
                                handle, self._proc, self.state.execution_signature, self.state.model_id, job, original,
                                tuple(prompt_ids) + tuple(exact_ids), _DecodeTextCheckpoint.capture(utf8_dec, splitter),
                            )
                        else:
                            tail_str = utf8_dec.decode(b"", final=True)
                            if tail_str:
                                r_d, c_d = ("", tail_str) if grammar or tool_prompt else splitter.feed(tail_str)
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
                        if len(parts) >= 6 and finish_reason != "cancelled":
                            raw_fr = parts[5]
                            finish_reason = {"length": "length", "cancel": "cancelled"}.get(raw_fr, "stop")
                        timings = {
                            "prompt_n": len(prompt_ids),
                            "prompt_ms": round((first_t - t0) * 1000.0, 2),
                            "predicted_n": gen_count,
                            "predicted_ms": round(decode_s * 1000.0, 2),
                            "predicted_per_second": round(tps, 2),
                        }
                        _apply_done_timings(parts, timings)
                        draft_positions.update(timings)
                        if receipt is not None and finish_reason != "cancelled":
                            self._named_cache.finish(self, cache_spec, receipt)
                        yield {
                            **({"illama_ram_cache": receipt} if receipt is not None else {}),
                            "done": True,
                            "finish_reason": finish_reason,
                            "usage": {
                                "prompt_tokens": len(prompt_ids),
                                "completion_tokens": gen_count,
                                "total_tokens": len(prompt_ids) + gen_count,
                            },
                            "timings": timings,
                            **({"exact_continue": handle} if handle else {}),
                        }
                        break
                    elif msg == "EOF" or msg.startswith("ERR"):
                        terminal = True
                        raise RuntimeError(f"엔진 생성 오류: {msg}")
            except Exception as exc:
                self.last_request_error = str(exc) or type(exc).__name__
                raise
            finally:
                if submitted and not terminal:
                    self._finish_abandoned_stream()
                self._clear_live_job()
                if capture is not None:
                    error = sys.exc_info()[0]
                    capture.finish(captured_done, error.__name__ if error else None)
                if self.state and self._proc and self._proc.poll() is None:
                    self.phase = "ready"
                else:
                    self.phase = "idle"
