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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from .engine_session import BasalamaEngineSession, deepseek_text_messages, response_grammar
from .native_thinking import DEEPSEEK_ARCH, local_model_id, local_thinking_wire


def make_api_server(
    session: BasalamaEngineSession,
    host: str = "127.0.0.1",
    port: int = 19543,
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
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length < 0 or length > 32 * 1024 * 1024:
                raise ValueError("request body too large")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/health":
                self._send_json(session.status())
                return
            if path == "/v1/models":
                models = session.catalog.refresh()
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
                    }
                    for m in sorted(models.values(), key=lambda x: x["id"].casefold())
                ]
                self._send_json({"object": "list", "data": rows})
                return
            self._send_json({"error": {"message": f"Not found: {path}"}}, 404)

        def do_POST(self) -> None:
            path = urlsplit(self.path).path.rstrip("/") or "/"
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json({"error": {"message": str(exc)}}, 400)
                return

            if path == "/v1/illama/load":
                try:
                    model_id = local_model_id(body.get("model"))
                    if not model_id:
                        raise ValueError("model is required")
                    ctx = int(body["context"]) if body.get("context") else None
                    kv = str(body["kv"]) if body.get("kv") else None
                    engram = body.get("engram")
                    options = {"spec_mode": body["spec_mode"]} if "spec_mode" in body else {}
                    st = session.load(model_id, engram=engram, context=ctx, kv=kv, **options)
                    self._send_json(st)
                except Exception as exc:
                    self._send_json({"error": {"message": str(exc)}}, 400)
                return

            if path == "/v1/illama/unload":
                st = session.unload()
                self._send_json(st)
                return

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
                result = session.inject_live_input(str(body.get("text") or ""))
                self._send_json(result, 200 if result.get("accepted") else 501)
                return

            if path == "/v1/chat/completions":
                self._handle_chat_completions(body)
                return

            self._send_json({"error": {"message": f"Not found: {path}"}}, 404)

        def _handle_chat_completions(self, body: dict[str, Any]) -> None:
            model_id = local_model_id(body.get("model"))
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json({"error": {"message": "messages must be a non-empty list"}}, 400)
                return

            stream = bool(body.get("stream", False))
            try:
                max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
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
                think = local_thinking_wire(body, arch=arch, flash_effort=flash)
                if think is not None and body.get("continue_final_message") is not None:
                    raise ValueError("이어 쓰는 응답에서는 사고 시작 설정을 바꿀 수 없습니다.")
                if arch == DEEPSEEK_ARCH:
                    if body.get("tools") or body.get("tool_choice") not in (None, "none"):
                        raise ValueError("이 Basalama 요청 경로의 DeepSeek는 텍스트 응답만 지원합니다.")
                    if grammar and type(think) is int:
                        raise ValueError("구조화된 DeepSeek 출력과 숫자 사고 강도는 함께 사용할 수 없습니다.")
                    deepseek_text_messages(messages, think=think, continue_final=body.get("continue_final_message"))
            except (ValueError, TypeError, OverflowError) as exc:
                self._send_json({"error": {"message": str(exc)}}, 400)
                return
            temperature = body.get("temperature")
            top_p = body.get("top_p")
            top_k = body.get("top_k")
            min_p = body.get("min_p")
            repeat_penalty = body.get("repeat_penalty")
            seed = body.get("seed")
            raw_stop = body.get("stop")
            stop = [raw_stop] if isinstance(raw_stop, str) else (raw_stop if isinstance(raw_stop, list) else None)
            continue_final = body.get("continue_final_message")
            tps_limit = body.get("illama_tps_limit")

            comp_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            cancel_ev = threading.Event()

            if not stream:
                try:
                    content_parts: list[str] = []
                    reason_parts: list[str] = []
                    final_meta: dict[str, Any] = {}
                    for ev in session.stream_chat(
                        messages,
                        model_id=model_id or None,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        repeat_penalty=repeat_penalty,
                        seed=seed,
                        stop=stop,
                        think=think,
                        continue_final=continue_final,
                        grammar=grammar,
                        tps_limit=tps_limit,
                        cancel_event=cancel_ev,
                    ):
                        if ev.get("done"):
                            final_meta = ev
                        else:
                            if ev.get("reasoning"):
                                reason_parts.append(ev["reasoning"])
                            if ev.get("content"):
                                content_parts.append(ev["content"])
                    msg_obj: dict[str, Any] = {
                        "role": "assistant",
                        "content": "".join(content_parts),
                    }
                    if reason_parts:
                        msg_obj["reasoning_content"] = "".join(reason_parts)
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
                    }
                    self._send_json(resp)
                except Exception as exc:
                    self._send_json({"error": {"message": str(exc)}}, 500)
                return

            # Streaming SSE
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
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
                    session.cancel_active()
                    return False

            try:
                for ev in session.stream_chat(
                    messages,
                    model_id=model_id or None,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    repeat_penalty=repeat_penalty,
                    seed=seed,
                    stop=stop,
                    think=think,
                    continue_final=continue_final,
                    grammar=grammar,
                    tps_limit=tps_limit,
                    cancel_event=cancel_ev,
                ):
                    if ev.get("done"):
                        chunk = {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id or (session.state.model_id if session.state else ""),
                            "choices": [{"index": 0, "delta": {}, "finish_reason": ev.get("finish_reason", "stop")}],
                            "usage": ev.get("usage", {}),
                            "timings": ev.get("timings", {}),
                        }
                        _write_sse(chunk)
                        _write_sse("[DONE]")
                        break
                    delta: dict[str, Any] = {}
                    if ev.get("reasoning"):
                        delta["reasoning_content"] = ev["reasoning"]
                    if ev.get("content"):
                        delta["content"] = ev["content"]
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
                _write_sse({"error": {"message": str(exc)}})
                _write_sse("[DONE]")

    server = ThreadingHTTPServer((host, port), ApiHandler)
    server.daemon_threads = True
    return server
