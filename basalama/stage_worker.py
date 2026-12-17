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
    model, layers, identity, spec = ManagerNativeSplit(None, settings)._model(catalog, rear=True)
    engine = config.default_engine_exe
    if not engine or not engine.is_file():
        raise ValueError("Missing local engine")
    with ExitStack() as resources:
        cache = config.cache_dir / "native-worker"
        if model["arch"] == "deepseek41":
            manifest = resources.enter_context(stage_model.deepseek_manifest(model, cache, True, spec=spec))
        else:
            ref = open_model_reference(model, None, cache, rear_stage_cut=None if spec else settings.cut)
            manifest = resources.enter_context(ref).manifest_path
        command = stage_model.command(engine, manifest, settings, True, 128, legacy=spec is None)
        stage_engine_options(command, model, settings, layers, cache, legacy=spec is None, rear=True)
        native = NativeStage(command, 2, timeout=900)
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
