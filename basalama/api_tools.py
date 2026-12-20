"""Qwen and Muse tool prompts and structured replies for the OpenAI chat endpoint."""
from contextlib import closing
from dataclasses import dataclass
import json
import re

from serve.api.grammar import grammar_spec
from serve.frontend import (
    OutputParser, forced_call, mark_think_literals, openai_to_messages, tool_choice_of, unmark_think_literals,
)

from .engine_session import _flash_thinking_template
from .native_thinking import flash_effort_model

_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


def supported(entry):
    return (isinstance(entry, dict)
            and (entry.get("arch") in ("qwen35", "qwen35moe", "museglimmer") or flash_effort_model(entry)))


def requested(body):
    return (body.get("tools") not in (None, []) or body.get("tool_choice") not in (None, "none")
            or any(m.get("role") == "tool" or m.get("tool_calls") for m in body["messages"]))


@dataclass
class Request:
    prompt: tuple
    grammar: dict | None
    tools: list | None
    single: bool
    required: bool
    muse: bool = False


def prepare(body, think, entry=None):
    definitions = body.get("tools")
    if definitions is not None and (not isinstance(definitions, list) or any(
            not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(tool.get("function"), dict)
            for tool in definitions)):
        raise ValueError("Only OpenAI function tools are supported.")
    for msg in body["messages"]:
        parts = msg.get("content")
        if isinstance(parts, dict):
            parts = [parts]
        if msg.get("images") or (isinstance(parts, list) and any(
                not isinstance(part, dict) or part.get("type") not in (None, "text", "input_text")
                for part in parts)):
            raise ValueError("Tool calls require text-only messages.")
    messages, tools, opts = openai_to_messages(body)
    names = [t["name"] for t in tools or []]
    if any(not _NAME.fullmatch(name) for name in names) or len(set(names)) != len(names):
        raise ValueError("Each tool needs a unique name using 1 to 64 letters, digits, underscores or hyphens.")
    choice = body.get("tool_choice")
    kind, name = tool_choice_of(choice)
    offered, _ = forced_call(choice, tools)
    # The native constraint forces a call with "required". Restrict that grammar to the named
    # tool for a function-specific request, so plain text cannot bypass the choice.
    if kind == "named":
        offered = [tool for tool in offered if tool["name"] == name]
        choice = "required"
    parallel = body.get("parallel_tool_calls", True)
    if type(parallel) is not bool:
        raise ValueError("parallel_tool_calls must be boolean.")
    required = kind in ("required", "named")
    grammar = grammar_spec(required, offered, choice, body.get("tools"), None)
    if grammar:
        if think not in (None, False):
            raise ValueError("Constrained tool calls require thinking to be disabled.")
        grammar["think"] = False
        opts["enable_thinking"] = False
    elif think is not None:
        opts["enable_thinking"] = bool(think)
        if isinstance(think, str):
            opts["reasoning_effort"] = think
    if (entry or {}).get("arch") == "museglimmer":
        from .deepseek_pack import open_native_pack
        from serve.models.museglimmer import MuseGlimmer
        pack, info = open_native_pack(entry["path"])
        if info["arch"] != "museglimmer":
            raise ValueError("Expected a Muse Glimmer pack.")
        dialect = MuseGlimmer()
        template = dialect.template(pack.read("tokenizer/chat_template.jinja").decode("utf-8"))
        tags = dialect.literal_tags(())
        clean, marked, _ = mark_think_literals(messages, offered, tags)
        wrapped = [{"type": "function", "function": tool} for tool in marked or []]
        rendered = template.render(clean, tools=wrapped or None, **dialect.template_kwargs(opts))
        prompt, plain = unmark_think_literals(rendered, tags)
        if required and len(offered) == 1:
            prompt += " to=" + offered[0]["name"] + "<|message|>"
        return Request((prompt, False, plain), grammar, offered, not parallel, required, True)
    clean, marked, _ = mark_think_literals(messages, offered)
    wrapped = [{"type": "function", "function": tool} for tool in marked or []]
    rendered = _flash_thinking_template().render(clean, tools=wrapped or None, **opts)
    prompt, plain = unmark_think_literals(rendered)
    return Request((prompt, prompt.rstrip().endswith("<think>"), plain), grammar, offered, not parallel, required)


def parse(events, request, cancel):
    if request.muse:
        from serve.models.museglimmer import GlimmerParser
        parser = GlimmerParser(tools=request.tools, stream_tools=False)
        if request.required:
            # The native grammar starts at the ATEM block, after the recipient header.
            parser.state = "call"
    else:
        parser = OutputParser(thinking=request.prompt[1], tools=request.tools)
    offered = {tool["name"] for tool in request.tools or []}
    count = 0
    stopped_after_call = False

    def project(parsed):
        nonlocal count, stopped_after_call
        for event in parsed:
            if stopped_after_call:
                break
            if event.kind in ("content", "reasoning") and event.text:
                yield {event.kind: event.text}
            elif event.kind == "tool_call":
                call = event.call
                if call.name not in offered:
                    continue
                row = {"index": count, "id": call.id, "type": "function",
                       "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)}}
                count += 1
                if request.single:
                    stopped_after_call = True
                    cancel.set()
                yield {"tool_calls": [row]}

    with closing(events):
        for ev in events:
            if ev.get("done"):
                if not stopped_after_call:
                    yield from project(parser.finish())
                reason = ev.get("finish_reason")
                if count and (stopped_after_call or reason == "stop"):
                    ev = {**ev, "finish_reason": "tool_calls"}
                elif request.required and reason == "stop" and not count:
                    raise ValueError("The response ended before emitting the required tool call.")
                yield ev
            elif ev.get("content") and not stopped_after_call:
                yield from project(parser.feed(ev["content"]))
