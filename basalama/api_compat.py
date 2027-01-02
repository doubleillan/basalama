"""Illama wire contracts backed by the same session and preset routes as local chat."""
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
import time
from pathlib import Path
import re

from . import api_tools, chat_vision, preset_chat
from .engine_session import response_grammar, tokenize_chat_prompt
from .native_thinking import (
    MUSEGLIMMER_ARCH, MUSEGLIMMER_EFFORTS, DEEPSEEK_ARCH, DEEPSEEK_EFFORT_RANGE, FLASH_EFFORTS, PROMPT_TOGGLE_ARCHES,
    flash_effort_model, local_model_id, local_thinking_wire,
)

SAMPLING = (
    "temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty",
    "frequency_penalty", "dry_multiplier", "dry_base", "dry_allowed_length", "seed",
)
LIVE_KEY = re.compile(r"[0-9a-f]{32}")


class ApiError(ValueError):
    def __init__(self, message, status=400, code="invalid_request"):
        super().__init__(message)
        self.status, self.code = status, code


def model_entry(session, model):
    entry = session.catalog.get(model)
    if not entry:
        session.catalog.refresh()
        entry = session.catalog.get(model)
    if not entry:
        raise ApiError("Select a model reported by /v1/models.", 404, "model_not_found")
    return entry


@contextmanager
def idle_engine(session):
    if not session._gen_lock.acquire(blocking=False):
        raise ApiError("Inference is in progress.", 409, "engine_busy")
    try:
        yield
    finally:
        session._gen_lock.release()


def vision_configuration(session, entry):
    cfg = chat_vision.configured_vision(session, entry)
    if cfg and all(Path(cfg[key]).is_file() for key in ("vision_bin", "model")):
        return cfg
    return None


def capabilities(session, entry):
    try:
        vision = vision_configuration(session, entry)
    except (ValueError, OSError):
        vision = None
    embedded = entry.get("arch") == MUSEGLIMMER_ARCH and bool(entry.get("vision_embedded"))
    return {"streaming": True, "tools": api_tools.supported(entry), "vision": bool(vision) or embedded,
            "vision_supported": bool(vision) or embedded,
            "vision_sequential": bool(vision and not vision["resident"]), "count_tokens": True, "parallel_slots": 1}


def reasoning_capabilities(entry, *, flash=False):
    arch = entry.get("arch")
    if arch == MUSEGLIMMER_ARCH:
        return {"values": list(MUSEGLIMMER_EFFORTS), "source": "template"}
    if arch == DEEPSEEK_ARCH:
        return {"values": ["none", "low", "high", "max"], "source": "template",
                "numeric_range": DEEPSEEK_EFFORT_RANGE}
    if flash or flash_effort_model(entry):
        return {"values": ["none", *FLASH_EFFORTS], "source": "template"}
    if arch in PROMPT_TOGGLE_ARCHES:
        return {"values": ["none", "on"], "source": "template"}
    return {"values": [], "source": "unknown"}


def preset_entries(controller):
    if controller is None:
        return
    for row in controller.presets.list_presets():
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            continue
        try:
            plan = preset_chat.layout(controller, row)
            preset_chat.runtime(controller, plan)
        except (ValueError, TypeError):
            continue
        yield {"id": preset_chat.PREFIX + row["id"], "object": "model", "owned_by": "basalama",
               "arch": plan.arch, "layers": plan.layers, "context_length": plan.context,
               "name": row.get("name", row["id"]),
               "reasoning_effort": reasoning_capabilities({"arch": plan.arch}, flash=getattr(plan, "flash_effort", False)),
               "capabilities": {"streaming": True, "tools": False, "vision": False,
                                "vision_supported": False, "count_tokens": False, "parallel_slots": 1}}


def prepare_preset(controller, model, context=None):
    plan = preset_chat.resolve(controller, model)
    if context is not None:
        if type(context) is not int or not 64 <= context <= 1048576:
            raise ApiError("Context must be an integer from 64 to 1048576.")
        plan = replace(plan, context=context)
    if plan.is_pipeline:
        raise ApiError("Pipeline stages prepare on the first chat request.", 501, "preset_load_unsupported")
    split = preset_chat.runtime(controller, plan)
    started = time.monotonic()
    try:
        result = split.prepare(plan)
    except (OSError, RuntimeError, EOFError) as exc:
        raise ApiError(str(exc), 503, "engine_not_ready") from None
    return {**result, "model": model, "loaded": True, "parallel_slots": 1,
            "load_s": time.monotonic() - started}


def count_input_tokens(session, body):
    model = local_model_id(body.get("model"))
    messages = body.get("messages")
    if not model or not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        raise ApiError("A model and non-empty messages are required.")
    if model.startswith(preset_chat.PREFIX) or chat_vision.has_images(messages):
        raise ApiError("Token counting requires a resident text model.", 501, "token_count_unsupported")
    with idle_engine(session):
        state = session.state
        if state is None or model != state.model_id:
            model = model_entry(session, model)["id"]
        if (state is None or state.model_id != model or session._tokenizer is None
                or session._proc is None or session._proc.poll() is not None):
            raise ApiError("Selected model is not loaded.", 409, "token_count_model_changed")
        grammar = response_grammar(body.get("response_format"))
        flash = state.arch == "qwen4exp" and flash_effort_model(session.catalog.get(model))
        think = local_thinking_wire(body, arch=state.arch, flash_effort=flash)
        continuation = body.get("continue_final_message")
        if continuation is not None and (grammar or think is not None):
            raise ApiError("Continuation cannot change the thinking mode or response grammar.")
        if api_tools.requested(body):
            entry = session.catalog.get(model)
            entry = {**(entry if isinstance(entry, dict) else {}), "arch": state.arch}
            if not api_tools.supported(entry) or grammar or continuation or body.get("stop") or "illama_ram_cache" in body:
                raise ApiError("Token counting does not support these tool-call options.", 501, "token_count_unsupported")
            tool_request = api_tools.prepare(body, think, entry)
            prompt, _, plain = tool_request.prompt
            args = {"plain": plain} if plain else {}
            ids = session._tokenizer.encode(prompt, parse_special=True, **args)
        else:
            ids, _ = tokenize_chat_prompt(session._tokenizer, messages, think=False if grammar else think,
                                          continue_final=continuation, arch=state.arch)
        return {"object": "illama.input_tokens", "model": model, "input_tokens": len(ids),
                "method": "tokenizer", "includes_template": True, "context_reserve_tokens": 1,
                "context_limit_tokens": state.context, "tokenizer_source": "basalt"}


def live_control(session, body):
    model, job, action = local_model_id(body.get("model")), body.get("job"), body.get("action")
    if not model or not isinstance(job, str) or not LIVE_KEY.fullmatch(job):
        raise ApiError("A model and valid generation ID are required.", 409, "live_control_rejected")
    if model.startswith(preset_chat.PREFIX):
        raise ApiError("This split backend does not support native live input.", 501, "live_control_unsupported")
    state = session.state
    if state is None or model != state.model_id:
        model = model_entry(session, model)["id"]
    try:
        with session._control_lock:
            state = session.state
            if state is None or state.model_id != model or session._chat_owner != job or session._control_id is None:
                raise ValueError("This model and generation are no longer active.")
            result = {"ok": True, "action": action}
            if action == "pause":
                paused = body.get("paused")
                if type(paused) is not bool:
                    raise ValueError("paused must be boolean")
                session.control_chat(job, paused=paused)
            elif action == "rate":
                limit = body.get("limit")
                if type(limit) is not int or not 0 <= limit <= 1000:
                    raise ValueError("TPS limit must be an integer from 0 to 1000.")
                session.control_chat(job, limit=limit)
            elif action in ("input", "force"):
                force_id = body.get("force_id")
                if action == "force" and (not isinstance(force_id, str) or not LIVE_KEY.fullmatch(force_id)):
                    raise ValueError("Invalid forced thought ID.")
                result.update(session.submit_literal_live_input(session._control_id, body.get("text"),
                                                                force=action == "force"))
                if action == "force":
                    result["force_id"] = force_id
                result.update(accepted=True, supported=True)
            else:
                raise ValueError("Unknown live control.")
            return result
    except (ValueError, RuntimeError, OSError) as exc:
        raise ApiError(str(exc), 409, "live_control_rejected") from None


def image_control(session, body, *, prepare=False):
    requested = body.get("model")
    model = local_model_id(requested)
    if not model or (prepare and set(body) != {"model"}):
        raise ApiError("A model-only object is required." if prepare else "A model is required.")
    if model.startswith(preset_chat.PREFIX):
        raise ApiError("Split image input is unavailable.", 501, "vision_unsupported")
    with idle_engine(session), ExitStack() as stack:
        entry = model_entry(session, model)
        if prepare and entry.get("arch") == MUSEGLIMMER_ARCH and entry.get("vision_embedded"):
            session.load(entry["id"])
            return {"model": requested, "ready": True, "loaded": True, "sequential": False,
                    "capabilities": {"vision": True}}
        if prepare:
            cfg = vision_configuration(session, entry)
            if not cfg:
                raise ApiError("Select a compatible vision module and encoder.", 400, "image_not_configured")
            if cfg["resident"]:
                session.load(entry["id"])
            return {"model": requested, "ready": True, "loaded": cfg["resident"], "sequential": not cfg["resident"],
                    "capabilities": {"vision": True}}
        raw = body.get("images")
        messages = [{"images": raw}] if raw is not None else body.get("messages", [])
        if raw is not None and not isinstance(raw, list):
            raise ApiError("images must be a list of base64 data URIs.")
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise ApiError("messages must be a list of objects.")
        load, clear = body.get("load_model", False), body.get("clear", False)
        if type(load) is not bool or type(clear) is not bool:
            raise ApiError("load_model and clear must be boolean.")
        _, images, _, _ = chat_vision.image_parts(messages, entry["arch"])
        cfg = vision_configuration(session, entry) if images else None
        if images and not cfg:
            raise ApiError("Select a compatible vision module and encoder.", 400, "image_not_configured")
        if not images and not clear:
            raise ApiError("Supply at least one image to pre-encode.")
        before = chat_vision.vision_cache_status(session) if clear else None
        if clear:
            chat_vision.vision_cache_status(session, clear=True)
        if not images:
            return {"model": requested, "cleared": before, **chat_vision.vision_cache_status(session)}
        result = chat_vision.preencode(session, entry, cfg, images, stack, load_model=load)
        return {"model": requested, **result, **({"cleared": before} if clear else {})}


def preset_stream(controller, body, model, max_tokens, cancel):
    options = {k: body[k] for k in SAMPLING if body.get(k) is not None and not (k == "seed" and body[k] == -1)}
    if max_tokens is not None:
        options["num_predict"] = int(max_tokens)
    if "context" in body:
        options["num_ctx"] = body["context"]
    elif "basalama_context" in body:
        options["num_ctx"] = body["basalama_context"]

    def check_cancel():
        if cancel.is_set():
            raise InterruptedError("Client disconnected.")

    with closing(preset_chat.stream(controller, {**body, "model": model, "options": options}, check_cancel)) as events:
        for ev in events:
            if ev.get("done"):
                p, n = ev["prompt_eval_count"], ev["eval_count"]
                yield {"done": True, "finish_reason": ev.get("done_reason", "stop"),
                       "usage": {"prompt_tokens": p, "completion_tokens": n, "total_tokens": p + n},
                       "timings": {"prompt_n": p, "predicted_n": n, "load_ms": ev["load_duration"] / 1e6,
                                   "prompt_ms": ev["prompt_eval_duration"] / 1e6,
                                   "predicted_ms": ev["eval_duration"] / 1e6}}
            else:
                yield {"content": ev.get("content"), "reasoning": ev.get("thinking")}
