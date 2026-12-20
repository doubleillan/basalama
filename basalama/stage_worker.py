"""Run one configured rear adapter under the common authenticated WorkerServer."""
import argparse
from contextlib import ExitStack, contextmanager
from threading import Thread
import os
from pathlib import Path

from .catalog import ModelCatalog
from .config import resolve_config
from .manager_native_split import ManagerNativeSplit, NativeSplitSettings, stage_engine_options
from .native_stage import NativeStage, StageWorker, WorkerServer
from .reference_loader import open_model_reference
from .stage_link import private_host, read_settings
from . import stage_model


@contextmanager
def prepare(config, settings, catalog):
    """Own the local engine and its reference for the lifetime of one adapter."""
    segments = getattr(settings, "segments", None)
    model, layers, identity, spec = ManagerNativeSplit(None, settings)._model(catalog, rear=True)
    engine = config.default_engine_exe
    if not engine or not engine.is_file():
        raise ValueError("Missing local engine")
    with ExitStack() as resources:
        cache = config.cache_dir / "native-worker"
        if segments:
            if model["arch"] != "qwen4exp":
                raise ValueError("다수 구간 분산 실행은 현재 qwen4exp 모델만 지원합니다.")
            needs_engram = segments[0][0] == 0
            if needs_engram:
                from .engine_session import BasalamaEngineSession
                from .modules import apply as apply_modules
                engram_id = BasalamaEngineSession(config, catalog).pick_default_engram(model, catalog=catalog)
                applied = apply_modules(catalog, model, {"engram-module": engram_id}, allow_unchecked=False)
                engram = applied.get("engram_path")
                if not engram:
                    raise ValueError("첫 구간 작업기에 사용할 호환 Engram 모듈이 없습니다.")
                ref = open_model_reference({**applied, "stage_segments": segments}, engram, cache)
            else:
                mtp_path = getattr(settings, "mtp_path", None)
                owns_head = segments[-1][1] == layers
                ref_model = {**model, "stage_segments": segments}
                if owns_head and mtp_path:
                    ref_model["mtp_path"] = str(mtp_path)
                    ref_model["draft_kind"] = "mtp"
                ref = open_model_reference(ref_model, None, cache,
                                           rear_stage_cut=segments[0][0])
            ref_obj = resources.enter_context(ref)
            manifest = ref_obj.manifest_path
            command = stage_model.command(engine, manifest, settings, True, 128, legacy=True, segments=segments,
                                          spec_window=16)
            stage_engine_options(command, model, settings, layers, cache, legacy=True, rear=not needs_engram)
            native = NativeStage(command, 3, timeout=900)
            if hasattr(ref_obj, "release_ram_mappings"):
                ref_obj.release_ram_mappings()
            resources.callback(native.close)
            yield StageWorker(native, identity, layers, segments[0][0], segments=segments)
            return
        ref_obj = None
        if model["arch"] == "deepseek41":
            manifest = resources.enter_context(stage_model.deepseek_manifest(model, cache, True, spec=spec))
        else:
            ref_model = model if spec else {**model, "stage_segments": [(settings.cut, layers)]}
            mtp_path = getattr(settings, "mtp_path", None)
            if not spec and model["arch"] == "qwen4exp" and mtp_path:
                ref_model = {**ref_model, "mtp_path": str(mtp_path), "draft_kind": "mtp"}
            ref = open_model_reference(ref_model, None, cache, rear_stage_cut=None if spec else settings.cut)
            ref_obj = resources.enter_context(ref)
            manifest = ref_obj.manifest_path
        command = stage_model.command(engine, manifest, settings, True, 128, legacy=spec is None,
                                      spec_window=16 if spec is None else 1)
        stage_engine_options(command, model, settings, layers, cache, legacy=spec is None, rear=True)
        native = NativeStage(command, 2, timeout=900)
        if ref_obj is not None and hasattr(ref_obj, "release_ram_mappings"):
            ref_obj.release_ram_mappings()
        resources.callback(native.close)
        if spec:
            stage_model.check_shape(native, settings, spec, True)
        yield StageWorker(native, identity, layers, settings.cut)


def serve(config, settings, allowed):
    # Bind the authenticated link before reading even the model header. Only the
    # local operator chooses the adapter. A peer cannot start or change a model.
    with ExitStack() as resources:
        server = WorkerServer((settings.host, settings.port), None, settings.key, allowed_host=allowed)
        resources.enter_context(server)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print("link ready", flush=True)
        try:
            adapter = resources.enter_context(prepare(config, settings, ModelCatalog(config)))
            server.worker.adapter = adapter
            print("worker ready", flush=True)
            while thread.is_alive():
                thread.join(1)
        finally:
            server.worker.adapter = None
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--models-dir", type=Path)
    args = parser.parse_args()
    row = read_settings(args.config)
    if not isinstance(row, dict) or "front_host" not in row or "model" not in row:
        parser.error("A configured front_host and local model are required")
    allowed = private_host(row.pop("front_host"))
    settings = NativeSplitSettings.parse(row, os.environ.get("BASALAMA_STAGE_KEY", ""))
    serve(resolve_config(args.models_dir, engine_arg=args.engine), settings, allowed)


if __name__ == "__main__":
    main()
