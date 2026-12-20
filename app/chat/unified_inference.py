"""Basalama unified local inference adapter for the ported illama chat GUI."""

from __future__ import annotations

import json
import sys
import threading
import urllib.request
from contextlib import closing, contextmanager

from api_providers import is_api_model
from inference_nodes import InferenceNodes, request_json
from local_inference import LocalInferenceError, LocalStore
from illama_inference import BASE, reservation, IllamaThinkingRegistry
from runtime_metrics import openai_metrics
from basalama import preset_chat
from basalama.chat_vision import has_images


def controller():
    app = getattr(sys.modules.get("illama_chat"), "UNIFIED_CONTROLLER", None)
    if app is None:
        raise LocalInferenceError("basalama 통합 실행 파일(basalama_app.py)로 서버를 시작하십시오.")
    return app


def deepseek(name):
    return False


def chat_context(options):
    try:
        size = int((options or {}).get("num_ctx") or 0)
    except (ValueError, TypeError):
        return None
    return max(256, min(size, 1048576)) if size else None


def chat_presets(app):
    """Report local admission only; never check, prepare, or connect to the worker."""
    rows = []
    for preset in app.presets.list_presets():
        if not isinstance(preset, dict) or not all(isinstance(preset.get(k), str) for k in ("id", "name")):
            continue
        row = {"id": preset["id"], "name": preset["name"], "distributed": preset.get("layout_rows") is not None}
        rows.append(row)
        if not row["distributed"]:
            continue
        try:
            plan = preset_chat.layout(app, preset)
        except preset_chat.PresetError as exc:
            row["chat_admission"] = {"status": "unsupported", "reason": str(exc)}
            continue
        row.update(route=preset_chat.PREFIX + row["id"], context=plan.context, cut=plan.cut, layers=plan.layers)
        try:
            # The send path owns actual worker and model checks. This only
            # resolves local settings, including a front that uses saved plans.
            preset_chat.runtime(app, plan)
        except preset_chat.PresetError as exc:
            row["chat_admission"] = {"status": "blocked", "reason": str(exc)}
        except (TypeError, ValueError):
            row["chat_admission"] = {"status": "blocked", "reason": "등록된 후단 PC 주소를 확인하세요."}
        else:
            row["chat_admission"] = {"status": "configured"}
    return rows


class UnifiedNodes(InferenceNodes):
    def selection_status(self, node_id):
        state = super().selection_status(node_id)
        if state.get("operation"):
            st = controller().session.status()
            if st.get("phase") == "loading":
                state["progress"] = {**(state.get("progress") or {}), "phase": "loading",
                                     "load_step": st.get("load_step"), "load_s": st.get("load_s")}
        return state

    def resolve_model(self, node_id, model):
        if is_api_model(model):
            return model
        name = str(model or "")
        for prefix in ("illama/", "basalama/", "llama/"):
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break
        if name.startswith(preset_chat.PREFIX):
            return name
        app = getattr(sys.modules.get("illama_chat"), "UNIFIED_CONTROLLER", None)
        if name and app and hasattr(getattr(app, "catalog", None), "canonical_id"):
            if not app.catalog.models:
                app.catalog.refresh()
            name = app.catalog.canonical_id(name)
        return "illama/" + name

    def models(self, node_id):
        rows = self.provider("/api/tags")["models"]
        return {
            "models": [r["name"] for r in rows],
            "errors": [],
            "llama_profiles": [],
            "illama_profiles": [
                {"name": r["name"], "display_name": r.get("display_name"), "is_preset": False}
                for r in rows
                if r.get("backend") == "illama"
            ],
        }

    def _ensure_model(self, node_id, model, progress=None, options=None):
        if is_api_model(model):
            return {"reused": True}
        model = self.resolve_model(node_id, model)
        name = model.removeprefix("illama/")
        if model.startswith(preset_chat.PREFIX):
            try:
                app = controller()
                plan = preset_chat.resolve(app, model)
                ctx = chat_context(options)
                if ctx is not None:
                    from dataclasses import replace
                    plan = replace(plan, context=ctx)
                if not plan.is_pipeline:
                    self.report(progress, "loading", engine="basalama-split", runtime_model=plan.model)
                    preset_chat.prepare(app, plan)
            except preset_chat.PresetError as exc:
                raise self.Error(str(exc)) from None
            return {"reused": False}
        before = self.provider.runtime.status()
        if name not in before["models"]:
            raise self.Error(f"설치된 basalama 모델을 선택하십시오: {name}")
        saved = controller().get_saved_model_settings(name)
        model_info = controller().catalog.get(name) or {}
        from basalama.engine_session import resolve_basalt_kv
        context = chat_context(options) or int(saved.get("context") or 16384)
        kv = resolve_basalt_kv(
            str(model_info.get("arch") or ""),
            str(saved.get("kv-cache") or "fp16"),
            str(saved.get("kv-cache-v") or "") or None,
        )
        st = controller().session.status()
        if (st.get("loaded") and st.get("model") == name and st.get("context") == context
                and st.get("kv") == kv and name not in getattr(controller().session, "pending_settings", ())):
            return {"reused": True}
        self.report(progress, "loading", engine="basalama", runtime_model=name)
        request_json(
            self.provider.api_base,
            "/v1/illama/load",
            payload={"model": name, "context": context, "kv": kv},
            timeout=3600,
        )
        return {"reused": False}

    def _control(self, node_id, engine, action="status", selection="", options=None):
        if node_id != "local" or engine != "illama":
            raise self.Error("로컬 모델 실행기는 basalama로 통합되었습니다.", 404)
        if action == "status":
            return self.provider.runtime.status()
        if action == "load":
            return self.select_model("local", selection)
        if action != "unload":
            raise self.Error("모델 로드·언로드만 지원합니다.")
        if not self.node_lock("local").acquire(blocking=False):
            raise self.Error("추론이 끝난 뒤 언로드하십시오.", 409)
        try:
            if self.selection_status("local").get("operation"):
                raise self.Error("모델 전환 중입니다.", 409)
            request_json(self.provider.api_base, "/v1/illama/unload", payload={}, timeout=60)
            return {"accepted": True, "operation": None}
        finally:
            self.node_lock("local").release()

    def call(self, node_id, payload, timeout=600, progress=None):
        payload = {**payload, "model": self.resolve_model(node_id, payload["model"])}
        with reservation(self):
            if not payload["model"].startswith(preset_chat.PREFIX):
                self.ensure_model(node_id, payload["model"], progress, payload.get("options"))
            return self.provider("/api/chat", payload, timeout)


class UnifiedRuntime:
    def status(self):
        app = controller()
        st = app.session.status()
        models_dict = app.catalog.refresh()
        rows = [
            {
                "id": m["id"],
                "model": m["id"],
                "route_model": "illama/" + m["id"],
                "display_name": m["id"],
                "is_preset": False,
            }
            for m in sorted(models_dict.values(), key=lambda x: x["id"].casefold())
        ]
        active_id = st.get("split_route") or st.get("model") or ""
        loaded = [active_id] if st.get("loaded") and active_id else []
        return {
            "managed": True,
            "configured": True,
            "online": True,
            "loaded": bool(loaded),
            "loaded_models": loaded,
            "model": loaded[0] if loaded else "",
            "models": [r["model"] for r in rows],
            "profiles": rows,
            "actions": ["load", "unload"],
            "operation": None,
            "error": st.get("error", ""),
            "request_error": st.get("request_error", ""),
            "load_step": st.get("load_step", ""),
        }


class UnifiedTransport:
    def __init__(self, fallback, api_base=BASE):
        self.fallback = fallback
        self.api_base = api_base
        self.runtime = UnifiedRuntime()

    def wire(self, payload, stream=False):
        from inference_nodes import openai_payload

        body = openai_payload(payload)
        body["model"] = payload["model"].removeprefix("illama/").removeprefix("basalama/")
        body["stream"] = stream
        for key in ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty",
                    "frequency_penalty", "dry_multiplier", "dry_base", "dry_allowed_length", "seed", "stop"):
            if key in (payload.get("options") or {}):
                body[key] = payload["options"][key]
        for key in ("illama_continue_reasoning", "illama_tps_limit", "illama_live_id", "basalama_image_context"):
            if key in payload:
                body[key] = payload[key]
        if "illama_continue_reasoning" in payload:
            body.update(continue_final_message="reasoning_content", add_generation_prompt=False)
        body.pop("reasoning_effort", None)
        if payload.get("think") is not None:
            body["think"] = payload["think"]
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    def __call__(self, path, payload=None, timeout=600):
        if path in ("/api/tags", "/api/ps"):
            state = self.runtime.status()
            loaded = state["loaded_models"]
            rows = [
                {
                    "name": "illama/" + p["model"],
                    "model": "illama/" + p["model"],
                    "backend": "illama",
                    "display_name": p.get("display_name"),
                    "is_preset": False,
                }
                for p in state["profiles"]
                if path == "/api/tags" or p["model"] in loaded
            ]
            chat = sys.modules.get("illama_chat")
            if path == "/api/tags" and chat:
                rows += chat.API_PROVIDERS.model_listing()["models"]
            result = {"models": rows}
            if path == "/api/tags":
                # Keep split routes out of the single-engine model list and /api/ps.
                result["saved_presets"] = chat_presets(controller())
            return result
        if path == "/api/chat" and payload and payload["model"].startswith(preset_chat.PREFIX):
            content, thinking = [], []
            for event in self.stream(payload, timeout):
                content.append(event["message"]["content"])
                thinking.append(event["message"]["thinking"])
            return {**event, "message": {"role": "assistant", "content": "".join(content),
                                        "thinking": "".join(thinking)}}
        if path == "/api/chat" and payload and payload["model"].startswith("illama/"):
            result = request_json(self.api_base, "/v1/chat/completions", payload=self.wire(payload), timeout=timeout)
            m = result["choices"][0]["message"]
            return {
                "model": payload["model"],
                "backend": "illama",
                "done": True,
                "message": {
                    "role": "assistant",
                    "content": m.get("content") or "",
                    "thinking": m.get("reasoning_content") or "",
                },
                **openai_metrics(result),
            }
        return self.fallback(path, payload=payload, timeout=timeout)

    def stream(self, payload, timeout, progress=None, *, cancel=None):
        if payload["model"].startswith(preset_chat.PREFIX):
            decode_started = False
            try:
                with closing(preset_chat.stream(controller(), payload, cancel)) as events:
                    for event in events:
                        msg = {"role": "assistant", "content": event.pop("content", ""),
                               "thinking": event.pop("thinking", "")}
                        if not decode_started and (msg["content"] or msg["thinking"]):
                            decode_started = True
                            if progress is not None:
                                progress({"phase": "inferencing", "engine": "basalama-split"})
                        yield {"model": payload["model"], "backend": "basalama-split", "done": False,
                               "message": msg, **event}
            except preset_chat.PresetError as exc:
                raise LocalInferenceError("분산 프리셋 · " + str(exc)) from None
            return
        req = urllib.request.Request(
            self.api_base + "/v1/chat/completions",
            data=json.dumps(self.wire(payload, True)).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        metrics = {}
        finished = False
        done = False
        decode_started = False
        with opener.open(req, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith(":"):
                    yield {"model": payload["model"], "backend": "illama", "done": False, "message": {"content": ""}, "keep_alive": True}
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    err = event["error"]
                    raise LocalInferenceError(str(err.get("message") or err) if isinstance(err, dict) else str(err))
                update = openai_metrics(event)
                metrics.update(update)
                if update:
                    yield {"model": payload["model"], "backend": "illama", "done": False, "message": {"content": ""}, **metrics}
                for choice in event.get("choices", []):
                    d = choice.get("delta") or {}
                    if d:
                        if not decode_started and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")):
                            decode_started = True
                            if progress is not None:
                                progress({"phase": "inferencing", "engine": "basalama"})
                        yield {
                            "model": payload["model"],
                            "backend": "illama",
                            "done": False,
                            "message": {
                                "role": "assistant",
                                "content": d.get("content") or "",
                                "thinking": d.get("reasoning_content") or d.get("reasoning") or "",
                            },
                        }
                    if choice.get("finish_reason") is not None:
                        finished = True
        if not done or not finished:
            raise LocalInferenceError("응답 완료 전에 basalama 연결이 종료되었습니다.")
        yield {"model": payload["model"], "backend": "illama", "done": True, "message": {"content": ""}, **metrics}


class UnifiedLocalInference:
    def __init__(self, data_dir, provider, *_, api_base=BASE):
        self.provider = UnifiedTransport(provider, api_base=api_base)
        self.nodes = UnifiedNodes(LocalStore(), self.provider, LocalInferenceError)
        self.active = 0
        self._active_guard = threading.Lock()

    @contextmanager
    def active_job(self):
        with self._active_guard:
            self.active += 1
        try:
            yield
        finally:
            with self._active_guard:
                self.active -= 1

    def request(self, path, payload=None, timeout=600):
        if path == "/api/chat" and payload:
            with self.active_job():
                return self.nodes.call("local", payload, timeout)
        return self.provider(path, payload, timeout)

    def split_context_limit(self, model):
        return preset_chat.resolve(controller(), model).context

    def stream(self, payload, fallback, timeout=600, progress=None, *, cancel=None):
        payload = {**payload, "model": self.nodes.resolve_model("local", payload.get("model"))}
        with self.active_job():
            if is_api_model(payload["model"]):
                yield from fallback(payload, timeout)
                return
            with reservation(self.nodes):
                if payload["model"].startswith(preset_chat.PREFIX):
                    self.nodes.report(progress, "loading", engine="basalama-split")
                    yield from self.provider.stream(payload, timeout, progress=progress, cancel=cancel)
                    return
                if has_images(payload.get("messages", [])):
                    name = payload["model"].removeprefix("illama/")
                    saved = controller().get_saved_model_settings(name)
                    if saved.get("mmproj-load-mode", "sequential") == "sequential":
                        # Encode first so a cold image request loads the body only once.
                        payload["basalama_image_context"] = chat_context(payload.get("options")) or int(saved.get("context") or 16384)
                        self.nodes.report(progress, "loading", engine="basalama")
                        yield from self.provider.stream(payload, timeout, progress=progress)
                        return
                prepared = self.nodes.ensure_model("local", payload["model"], progress, payload.get("options"))
                self.nodes.report(progress, "inferencing", engine="basalama", model_reused=prepared["reused"])
                yield from self.provider.stream(payload, timeout, progress=progress)

    def private_native_chat(self, model, payload, cancel_event, *, resume=None, max_tokens=1024, progress=None,
                            literal_observer=None):
        """In-process GUI path. Private native handles never cross the OpenAI API."""
        from basalama.native_thinking import flash_effort_model, local_thinking_wire

        if not model.startswith("illama/"):
            raise LocalInferenceError("정확한 이어쓰기는 이 PC의 단독 실행만 지원합니다.")
        name = model.removeprefix("illama/")
        session = controller().session
        with self.active_job(), reservation(self.nodes):
            if cancel_event.is_set():
                return
            if resume is None:
                prepared = self.nodes.ensure_model("local", model, progress, payload.get("options"))
                self.nodes.report(progress, "inferencing", engine="basalama", model_reused=prepared["reused"])
                if cancel_event.is_set():
                    return
                if not session.exact_capture_supported(name):
                    yield from self.provider.stream(payload, 600, progress=progress)
                    return
                body = self.provider.wire(payload, stream=True)
                flash = (session.state.arch == "qwen4exp" and isinstance(body.get("think"), str)
                         and flash_effort_model(controller().catalog.get(name)))
                think = local_thinking_wire(body, arch=session.state.arch, flash_effort=flash)
                native = session.stream_chat(body["messages"], model_id=name, max_tokens=body["max_tokens"],
                                             temperature=0, think=think, tps_limit=body.get("illama_tps_limit"),
                                             cancel_event=cancel_event, live_id=payload.get("illama_live_id"), _capture_exact=True,
                                             _literal_live_input=literal_observer is not None)
            else:
                # No ensure_model, prompt, template, sampling, or fallback for a continuation.
                native = session.stream_chat([], model_id=name, max_tokens=max_tokens, temperature=0,
                                             tps_limit=payload.get("illama_tps_limit"), cancel_event=cancel_event,
                                             live_id=payload.get("illama_live_id"), _exact_continue=resume)
            with closing(native):
                for ev in native:
                    if literal_observer is not None and resume is None:
                        # This iterator still owns the EngineSession generation lock. The snapshot
                        # cannot belong to a different Chat, OpenAI consumer or reloaded model.
                        literal_observer(session.literal_live_input_state(), bind=True, closed=bool(ev.get("done")))
                    yield {"model": model, "backend": "illama", "done": bool(ev.get("done")),
                           "message": {"role": "assistant", "content": ev.get("content", ""),
                                       "thinking": ev.get("reasoning", "")},
                           "_native_exact": True, **openai_metrics(ev),
                           **({"_native_cancelled": True} if ev.get("finish_reason") == "cancelled" else {}),
                           **({"_exact_stop": ev["exact_continue"]} if ev.get("exact_continue") else {})}

    def dispatch(self, method, path, data=None):
        data = data or {}
        parts = path.strip("/").split("/")
        if method == "GET" and parts == ["api", "inference-nodes"]:
            return {"nodes": self.nodes.all()}
        if parts[:3] != ["api", "inference-nodes", "local"]:
            raise LocalInferenceError("요청한 기능이 없습니다.", 404)
        if len(parts) == 4 and parts[3] == "models" and method == "GET":
            return self.nodes.models("local")
        if len(parts) == 4 and parts[3] == "select":
            return (
                self.nodes.selection_status("local")
                if method == "GET"
                else self.nodes.select_model("local", data.get("model", ""), data.get("options"))
            )
        if len(parts) == 4 and parts[3] == "model-settings" and method == "POST":
            name = self.nodes.resolve_model("local", data.get("model", "")).removeprefix("illama/")
            try:
                app = controller()
                if name.startswith(preset_chat.PREFIX):
                    from basalama import preset_settings
                    return (preset_settings.view(app, name) if "settings" not in data
                            else preset_settings.save(app, name, data["settings"]))
                if "settings" not in data:
                    return app.local_model_view(name)
                return app.application_model_settings({"model": name, "settings": data["settings"],
                                                       "defer_reload": bool(data.get("defer_reload"))})
            except Exception as exc:
                raise LocalInferenceError(str(exc), 400) from None
        if len(parts) == 4 and parts[3] == "illama" and method == "GET":
            return self.nodes.control("local", "illama")
        if len(parts) == 5 and parts[3] == "illama" and method == "POST":
            return self.nodes.control("local", "illama", parts[4], data.get("model") or data.get("profile", ""))
        raise LocalInferenceError("별도 로컬 실행기는 basalama로 통합되었습니다.", 404)


class UnifiedThinkingRegistry(IllamaThinkingRegistry):
    def _discover(self, model):
        from basalama.native_thinking import (DEEPSEEK_ARCH, DEEPSEEK_EFFORT_RANGE, FLASH_EFFORTS,
                                              MUSEGLIMMER_ARCH, MUSEGLIMMER_EFFORTS,
                                              GEMMA4_ARCH, QWEN_PROMPT_ARCHES, flash_effort_model)
        from thinking_controls import controls
        if not is_api_model(model):
            route = self.local().nodes.resolve_model("local", model)
            if route.startswith(preset_chat.PREFIX):
                plan = preset_chat.resolve(controller(), route)
                toggle_prompt = plan.arch in (QWEN_PROMPT_ARCHES | {GEMMA4_ARCH})
                levels = [False, *FLASH_EFFORTS] if plan.flash_effort else [True, False] if toggle_prompt else []
                default = "xhigh" if plan.flash_effort and (plan.think is True or plan.think is None) else plan.think
                info = controls(levels, default=default, source="basalama-split")
                info["choices"][0]["label"] = info["choices"][0]["label"].replace("모델 기본값", "프리셋 기본값")
                info["context_limit"] = plan.context
                info["note"] = ("모델 프롬프트의 사고 강도를 바꿉니다. 사고 토큰 수를 고정하지 않습니다."
                                if plan.flash_effort else "사고 켜기·끄기만 지원합니다." if toggle_prompt
                                else "사고 설정을 지원하지 않습니다.")
                app = controller()
                try:
                    preset_chat.runtime(app, plan)
                    runtime_note = "추론 작업기 설정 일치 · 실제 연결은 전송 시 확인"
                except preset_chat.PresetError as exc:
                    runtime_note = str(exc)
                info["split_settings"] = {"front_layers": plan.cut, "rear_layers": plan.layers - plan.cut,
                                          "peer_registered": any(n.get("id") == plan.peer for n in app.cluster.list_nodes()),
                                          "runtime_note": runtime_note}
                return info
            entry = controller().catalog.get(route.removeprefix("illama/"))
            if entry:
                arch = entry.get("arch")
                if flash_effort_model(entry):
                    return dict(controls([False, *FLASH_EFFORTS], source="basalama-flash-prompt"),
                                note="모델 프롬프트의 사고 강도를 바꿉니다. 사고 토큰 수를 고정하지 않습니다.")
                if arch == MUSEGLIMMER_ARCH:
                    return dict(controls(list(MUSEGLIMMER_EFFORTS), source="basalama-muse-prompt"),
                                note="Muse는 low부터 xhigh까지 지원합니다. 사고를 완전히 끄는 설정은 없습니다.")
                if arch == DEEPSEEK_ARCH:
                    if entry.get("format") != "basalt-pack":
                        return dict(controls(source="basalama-native-prompt"),
                                    note="이 파일은 단독 채팅 경로에서 지원되지 않습니다.")
                    return dict(controls([False, "low", "high", "max"], default="high",
                                         source="basalama-deepseek-prompt",
                                         numeric_range=DEEPSEEK_EFFORT_RANGE),
                                note="사고 강도를 프롬프트에 반영합니다. 사고 토큰 수는 제한하지 않습니다.")
                toggle_prompt = arch in (QWEN_PROMPT_ARCHES | {GEMMA4_ARCH})
                return dict(controls([True, False] if toggle_prompt else [], source="basalama-native-prompt"),
                            note=("단독 채팅에서 사고 켜기·끄기만 지원합니다. 단계·숫자 강도는 지원하지 않습니다." if toggle_prompt
                                  else "이 실행 경로는 사고 강도 설정을 지원하지 않습니다."))
            return controls()
        return super()._discover(model)
