"""OpenAI-compatible + illama-compatible loopback API server for basalama.

Endpoints:
- GET  /health
- GET  /v1/models
- POST /v1/chat/completions  (streaming SSE & non-streaming, cancel on disconnect)
- POST /v1/illama/load       (load model into Basalt engine)
- POST /v1/illama/unload     (unload model and free RAM/VRAM)
- POST /v1/basalama/cancel   (cancel active generation cleanly via STOP)
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from . import api_compat as compat, api_tools, chat_vision, preset_chat
from .engine_session import BasalamaEngineSession, deepseek_text_messages, response_grammar
from .native_thinking import DEEPSEEK_ARCH, local_model_id, local_thinking_wire


def make_api_server(
    session: BasalamaEngineSession,
    host: str = "127.0.0.1",
    port: int = 19543,
    *,
    controller=None,
    client_key_file=None,
) -> ThreadingHTTPServer:
    class ApiHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            if client_key_file is None:
                self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_error(self, exc, fallback=400):
            self._send_json({"error": {"message": str(exc), "type": "basalama_error",
                                      "code": getattr(exc, "code", "invalid_request")}},
                            getattr(exc, "status", fallback))

        def _compat_response(self, fn, *args, **kwargs):
            try:
                result = fn(*args, **kwargs)
            except (TypeError, ValueError, OverflowError) as exc:
                self._send_error(exc)
            except (OSError, RuntimeError) as exc:
                self._send_error(exc, 503)
            else:
                self._send_json(result)

        def _read_json(self, path) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            limit = 256 << 20 if path in ("/v1/chat/completions", "/v1/illama/preencode-images") else 32 << 20
            if self.headers.get("Transfer-Encoding") or not 0 <= length <= limit:
                self.close_connection = True
                raise compat.ApiError("Invalid request size.", 413)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_OPTIONS(self) -> None:
            if not self._api_allowed(): return
            self.send_response(204)
            if client_key_file is None:
                self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _api_allowed(self):
            if client_key_file is None:
                return True
            from .api_access import key_status
            code, message = key_status(self, host, client_key_file, prepare_context=True)
            if code == 200:
                return True
            self.close_connection = True
            error = {"error": {"message": message, "type": "local_api_error"}}
            self._send_json(error, code)
            return False

        def do_GET(self) -> None:
            if not self._api_allowed(): return
            path = urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/health":
                self._send_json(session.status())
                return
            if path == "/v1/illama/vision-cache":
                return self._compat_response(chat_vision.vision_cache_status, session)
            if path == "/v1/models":
                models = session.catalog.refresh()
                status = session.status()
                # Use one status snapshot so a concurrent reload cannot mix two models.
                loaded_id = status.get("model") if status.get("loaded") and not status.get("split_route") else None
                now = int(time.time())
                rows = [
                    {
                        "id": m["id"],
                        "object": "model",
                        "created": now,
                        "owned_by": "basalama",
                        "arch": m["arch"],
                        "layers": m.get("layers"),
                        "expert_count": m.get("expert_count"),
                        "max_context_length": m.get("context_length"),
                        "loaded_context_length": status.get("context") if loaded_id == m["id"] else None,
                        "context_length": status.get("context") if loaded_id == m["id"] else m.get("context_length"),
                        "status": {"value": "loaded" if loaded_id == m["id"] else "unloaded"},
                        "capabilities": compat.capabilities(session, m),
                        "reasoning_effort": compat.reasoning_capabilities(m),
                    }
                    for m in sorted(models.values(), key=lambda x: x["id"].casefold())
                ]
                for preset in compat.preset_entries(controller):
                    active = status.get("loaded") and status.get("split_route") == preset["id"]
                    preset.update(configured_context_length=preset.get("context_length"),
                                  loaded_context_length=status.get("context") if active else None,
                                  status={"value": "loaded" if active else "unloaded"})
                    rows.append(preset)
                if client_key_file is not None and controller is not None:
                    for row in rows:
                        row["x_model_settings"] = 1
                self._send_json({"object": "list", "data": rows})
                return
            self._send_json({"error": {"message": f"Not found: {path}"}}, 404)

        def do_POST(self) -> None:
            if not self._api_allowed(): return
            path = urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/v1/model-settings" and client_key_file is not None and controller is not None:
                from . import model_settings_api, preset_settings
                def read(model):
                    if model.startswith("saved-preset/"):
                        if not any(r["id"] == model for r in compat.preset_entries(controller)):
                            raise ValueError("Unknown preset")
                        return preset_settings.view(controller, model)
                    view = controller.local_model_view(model)
                    if view["model"] != model:
                        raise ValueError("Unknown model")
                    return view
                def save(model, settings):
                    if model.startswith("saved-preset/"):
                        return preset_settings.save(controller, model, settings)
                    return controller.application_model_settings({"model": model, "settings": settings})
                status, data = model_settings_api.handle(self, "basalama", read, save)
                return self._send_json(data, status)
            try:
                body = self._read_json(path)
            except (ValueError, TypeError, OverflowError) as exc:
                return self._send_error(exc)

            if path == "/v1/basalama/prepare-context" and client_key_file is not None:
                return self._compat_response(session.prepare_context, local_model_id(body.get("model")), body.get("context"))
            if path == "/v1/illama/count_tokens":
                return self._compat_response(compat.count_input_tokens, session, body)
            if path in ("/v1/illama/prepare-image", "/v1/illama/preencode-images"):
                return self._compat_response(compat.image_control, session, body, prepare=path.endswith("/prepare-image"))
            if path == "/v1/illama/live-control":
                return self._compat_response(compat.live_control, session, body)
            if path == "/v1/illama/cache":
                cache_status = getattr(session, "cache_status", None)
                if cache_status is None:
                    return self._send_error(compat.ApiError("Named KV cache management is unavailable.", 501,
                                                            "named_cache_unsupported"))
                return self._compat_response(cache_status, body)

            if path == "/v1/illama/load":
                try:
                    model_id = local_model_id(body.get("model"))
                    if not model_id:
                        raise ValueError("model is required")
                    if model_id.startswith(preset_chat.PREFIX):
                        if controller is None:
                            raise compat.ApiError("Select a model reported by /v1/models.", 404, "model_not_found")
                        return self._send_json(compat.prepare_preset(controller, model_id, body.get("context")))
                    ctx = int(body["context"]) if body.get("context") else None
                    kv = str(body["kv"]) if body.get("kv") else None
                    engram = body.get("engram")
                    options = {"spec_mode": body["spec_mode"]} if "spec_mode" in body else {}
                    st = session.load(model_id, engram=engram, context=ctx, kv=kv, **options)
                    self._send_json(st)
                except Exception as exc:
                    self._send_error(exc)
                return

            if path == "/v1/illama/unload":
                return self._compat_response(self._unload, body)

            if path == "/v1/basalama/cancel":
                session.cancel_active()
                self._send_json({"ok": True})
                return

            if path == "/v1/basalama/pause":
                self._send_json(session.set_paused(bool(body.get("paused", True))))
                return

            if path == "/v1/basalama/tps":
                self._send_json(session.set_tps_limit(body.get("tps_limit")))
                return

            if path == "/v1/basalama/live-input":
                if "model" in body or "job" in body:
                    return self._compat_response(compat.live_control, session, {**body, "action": "input"})
                result = session.inject_live_input(str(body.get("text") or ""))
                self._send_json(result, 200 if result.get("accepted") else 501)
                return

            if path == "/v1/chat/completions":
                self._handle_chat_completions(body)
                return

            self._send_json({"error": {"message": f"Not found: {path}"}}, 404)

        def _unload(self, body):
            model = local_model_id(body.get("model"))
            if not model:
                return session.unload()
            with compat.idle_engine(session):
                if model.startswith(preset_chat.PREFIX):
                    if controller is None:
                        raise compat.ApiError("Select a model reported by /v1/models.", 404, "model_not_found")
                    plan = preset_chat.resolve(controller, model)
                    if session._split_resident and session._split_resident["model_id"] == plan.model:
                        session.unload_split()
                elif session.state and session.state.model_id == compat.model_entry(session, model)["id"]:
                    session.unload()
            return {"model": model, "loaded": False}

        def _handle_chat_completions(self, body: dict[str, Any]) -> None:
            model_id = local_model_id(body.get("model"))
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                self._send_json({"error": {"message": "messages must be a non-empty list"}}, 400)
                return

            stream = bool(body.get("stream", False))
            try:
                split = model_id.startswith(preset_chat.PREFIX)
                requested_count = body.get("max_tokens") or body.get("max_completion_tokens")
                max_tokens = int(requested_count or 1024)
                if body.get("functions") or body.get("function_call") is not None:
                    raise compat.ApiError("Use the OpenAI tools and tool_choice fields.", 400, "tools_unsupported")
                if body.get("illama_capture_reasoning"):
                    raise compat.ApiError("Persisted reasoning capture is unavailable.", 501, "reasoning_capture_unsupported")
                if split:
                    if controller is None:
                        raise compat.ApiError("Select a model reported by /v1/models.", 404, "model_not_found")
                    preset_chat.resolve(controller, model_id)
                    if any(body.get(key) for key in ("stop", "illama_capture_output")) or "illama_ram_cache" in body:
                        raise compat.ApiError("Split chat does not support stop strings, output capture or named cache.",
                                              501, "preset_option_unsupported")
                grammar = response_grammar(body.get("response_format"))
                if grammar and body.get("continue_final_message") is not None:
                    raise ValueError("Structured output cannot continue a partially generated assistant message")
                state = session.state
                if state is not None and (not model_id or state.model_id == model_id):
                    arch = state.arch
                else:
                    entry = session.catalog.get(model_id) if model_id else None
                    if not entry and model_id:
                        session.catalog.refresh()
                        entry = session.catalog.get(model_id)
                    arch = (entry or {}).get("arch") or ""
                from .native_thinking import flash_effort_model
                selected_id = model_id or (state.model_id if state is not None else "")
                flash = arch == "qwen4exp" and bool(selected_id) and flash_effort_model(session.catalog.get(selected_id))
                think = None if split else local_thinking_wire(body, arch=arch, flash_effort=flash)
                if think is not None and body.get("continue_final_message") is not None:
                    raise ValueError("이어 쓰는 응답에서는 사고 시작 설정을 바꿀 수 없습니다.")
                tool_request = None
                if api_tools.requested(body):
                    candidate = session.catalog.get(selected_id) if selected_id else None
                    candidate = {**(candidate if isinstance(candidate, dict) else {}), "arch": arch}
                    if split or not api_tools.supported(candidate):
                        raise compat.ApiError("Tool calls are unavailable for this model.", 400, "tools_unsupported")
                    if grammar or body.get("continue_final_message") or body.get("stop") or "illama_ram_cache" in body:
                        raise compat.ApiError("Tool calls cannot be combined with a response grammar, continuation, "
                                              "custom stop strings or named KV cache.")
                    tool_request = api_tools.prepare(body, think, candidate)
                    grammar = tool_request.grammar
                if arch == DEEPSEEK_ARCH:
                    if grammar and type(think) is int:
                        raise ValueError("구조화된 DeepSeek 출력과 숫자 사고 강도는 함께 사용할 수 없습니다.")
                    deepseek_text_messages(messages, think=think, continue_final=body.get("continue_final_message"))
            except (ValueError, TypeError, OverflowError) as exc:
                self._send_error(exc)
                return
            temperature = body.get("temperature")
            top_p = body.get("top_p")
            top_k = body.get("top_k")
            min_p = body.get("min_p")
            repeat_penalty = body.get("repeat_penalty")
            seed = body.get("seed")
            if seed == -1:
                seed = None
            raw_stop = body.get("stop")
            stop = [raw_stop] if isinstance(raw_stop, str) else (raw_stop if isinstance(raw_stop, list) else None)
            continue_final = body.get("continue_final_message")
            tps_limit = body.get("illama_tps_limit")

            comp_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            cancel_ev = threading.Event()
            job = body.get("illama_live_id")
            images = chat_vision.has_images(messages)
            if job is not None and (not isinstance(job, str) or not 0 < len(job) <= 128):
                return self._send_error(compat.ApiError("Invalid generation ID."))
            extensions = {key: body[key] for key in (
                "illama_capture_output", "illama_ram_cache", "presence_penalty", "frequency_penalty",
                "dry_multiplier", "dry_base", "dry_allowed_length",
            ) if key in body}
            if "basalama_context" in body:
                if not model_id or type(body["basalama_context"]) is not int:
                    return self._send_error(ValueError("Basalama context requires a model and integer context"))
                if not split and not images:
                    extensions["requested_context"] = body["basalama_context"]
            image_context = body.get("basalama_image_context")
            if images and not split and image_context is None and type(body.get("basalama_context")) is int:
                image_context = body["basalama_context"]
            if images and not split:
                try:
                    entry = compat.model_entry(session, model_id or (state.model_id if state else ""))
                    cfg = compat.vision_configuration(session, entry)
                    if image_context is None and cfg and not cfg["resident"] and (not state or state.model_id != entry["id"]):
                        settings = session.saved_settings_getter(entry["id"]) if callable(session.saved_settings_getter) else {}
                        image_context = int(settings.get("context") or 16384)
                except (ValueError, OSError, TypeError) as exc:
                    return self._send_error(exc)

            def generation():
                if split:
                    return compat.preset_stream(controller, body, model_id, requested_count, cancel_ev)
                events = session.stream_chat(
                    messages, model_id=model_id or None, max_tokens=max_tokens, temperature=temperature,
                    top_p=top_p, top_k=top_k, min_p=min_p, repeat_penalty=repeat_penalty, seed=seed,
                    stop=stop, think=think, continue_final=continue_final, grammar=grammar,
                    tps_limit=tps_limit, live_id=job, image_context=image_context, cancel_event=cancel_ev,
                    _literal_live_input=bool(job and compat.LIVE_KEY.fullmatch(job) and not images), **extensions,
                    **({"tool_prompt": tool_request.prompt} if tool_request is not None else {}),
                )
                return api_tools.parse(events, tool_request, cancel_ev) if tool_request is not None else events

            if not stream:
                try:
                    content_parts: list[str] = []
                    reason_parts: list[str] = []
                    tool_calls: list[dict] = []
                    final_meta: dict[str, Any] = {}
                    with closing(generation()) as events:
                        for ev in events:
                            if ev.get("done"):
                                final_meta = ev
                            else:
                                if ev.get("reasoning"):
                                    reason_parts.append(ev["reasoning"])
                                if ev.get("content"):
                                    content_parts.append(ev["content"])
                                for call in ev.get("tool_calls", []):
                                    tool_calls.append({k: v for k, v in call.items() if k != "index"})
                    msg_obj: dict[str, Any] = {
                        "role": "assistant",
                        "content": "".join(content_parts),
                    }
                    if reason_parts:
                        msg_obj["reasoning_content"] = "".join(reason_parts)
                    if tool_calls:
                        msg_obj["tool_calls"] = tool_calls
                        if not msg_obj["content"]:
                            msg_obj["content"] = None
                    resp = {
                        "id": comp_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_id or (session.state.model_id if session.state else ""),
                        "choices": [
                            {
                                "index": 0,
                                "message": msg_obj,
                                "finish_reason": final_meta.get("finish_reason", "stop"),
                            }
                        ],
                        "usage": final_meta.get("usage", {}),
                        "timings": final_meta.get("timings", {}),
                        **({"illama_ram_cache": final_meta["illama_ram_cache"]} if "illama_ram_cache" in final_meta else {}),
                    }
                    self._send_json(resp)
                except Exception as exc:
                    self._send_error(exc, 400 if isinstance(exc, ValueError) else 500)
                return

            # Streaming SSE
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            if client_key_file is None:
                self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.close_connection = True

            def _write_sse(payload: Any) -> bool:
                try:
                    line = (
                        f"data: {payload}\n\n".encode("utf-8")
                        if isinstance(payload, str)
                        else f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    )
                    self.wfile.write(line)
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    cancel_ev.set()
                    return False

            try:
                with closing(generation()) as events:
                    for ev in events:
                        if ev.get("done"):
                            chunk = {
                                "id": comp_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id or (session.state.model_id if session.state else ""),
                                "choices": [{"index": 0, "delta": {}, "finish_reason": ev.get("finish_reason", "stop")}],
                                "usage": ev.get("usage", {}),
                                "timings": ev.get("timings", {}),
                                **({"illama_ram_cache": ev["illama_ram_cache"]} if "illama_ram_cache" in ev else {}),
                            }
                            _write_sse(chunk)
                            _write_sse("[DONE]")
                            break
                        delta: dict[str, Any] = {}
                        if ev.get("reasoning"):
                            delta["reasoning_content"] = ev["reasoning"]
                        if ev.get("content"):
                            delta["content"] = ev["content"]
                        if ev.get("tool_calls"):
                            delta["tool_calls"] = ev["tool_calls"]
                        if delta:
                            chunk = {
                                "id": comp_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id or (session.state.model_id if session.state else ""),
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            }
                            if not _write_sse(chunk):
                                break
            except Exception as exc:
                _write_sse({"error": {"message": str(exc), "code": getattr(exc, "code", "generation_failed")}})
                _write_sse("[DONE]")

    server = ThreadingHTTPServer((host, port), ApiHandler)
    server.daemon_threads = True
    cache = getattr(session, "api_vision_cache", None)
    owns_cache = cache is None
    if owns_cache:
        cache = session.api_vision_cache = chat_vision.SequentialVisionCache()
    close = getattr(server, "server_close", None)
    if close is not None and owns_cache:
        def server_close():
            close()
            with session._gen_lock:
                cache.close()

        server.server_close = server_close
    return server
