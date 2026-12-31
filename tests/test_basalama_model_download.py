"""Offline unit tests for standalone model layout init and Hugging Face downloader."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

_REPO = str(Path(__file__).resolve().parent.parent)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from basalama.catalog import ModelCatalog
from basalama.config import MODULE_SUBDIRS, ensure_model_layout, resolve_config
from basalama.modules import view as view_modules
from basalama.model_download import (
    DownloadCancelled,
    DownloadError,
    DownloadManager,
    curated_sources,
    download_hf_file,
    expand_shards,
    list_hf_files,
    resolve_target_path,
    suggest_kind,
    suggest_model_id,
    validate_model_id,
    validate_repo_file,
    validate_repo_id,
    validate_revision,
)


class _FakeResponse:
    def __init__(self, body: bytes, status: int = 200, headers: dict[str, str] | None = None):
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = headers or {"Content-Length": str(len(body))}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class ModelDownloadTest(unittest.TestCase):
    def test_ensure_model_layout_creates_standalone_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models = root / "models"
            modules = models / "attachments"
            created = ensure_model_layout(models, modules)
            self.assertTrue(models.is_dir())
            self.assertTrue(modules.is_dir())
            for sub in MODULE_SUBDIRS:
                self.assertTrue((modules / sub).is_dir())
                self.assertEqual(Path(created[sub]), modules / sub)

    def test_validators_and_target_containment(self) -> None:
        self.assertEqual(validate_repo_id("jesdga/Qwen4-35B-A3B-Basalt"), "jesdga/Qwen4-35B-A3B-Basalt")
        self.assertEqual(
            validate_repo_id("https://huggingface.co/jesdga/Gemma-4-Basalt/tree/main"),
            "jesdga/Gemma-4-Basalt",
        )
        for bad_repo in ("http://huggingface.co/a/b", "https://evil.example/a/b", "onlyone", "../a/b"):
            with self.assertRaises(DownloadError):
                validate_repo_id(bad_repo)

        self.assertEqual(validate_revision("main"), "main")
        with self.assertRaises(DownloadError):
            validate_revision("../etc")

        self.assertEqual(validate_repo_file("sub/model.gguf"), "sub/model.gguf")
        for bad_file in ("../escape.gguf", "bad.exe", "a//b.gguf", ""):
            with self.assertRaises(DownloadError):
                validate_repo_file(bad_file)

        for bad_id in ("attachments", ".registry", "../x", "bad/id", ""):
            with self.assertRaises(DownloadError):
                validate_model_id(bad_id)

        with tempfile.TemporaryDirectory() as td:
            models = Path(td) / "models"
            modules = models / "attachments"
            m_path = resolve_target_path(
                models, modules, kind="model", repo_file="sub/Foo.gguf", model_id="my_model"
            )
            self.assertEqual(m_path, (models / "my_model" / "Foo.gguf").resolve())

            mm_path = resolve_target_path(
                models, modules, kind="mmproj", repo_file="vision/mmproj-bf16.gguf"
            )
            self.assertEqual(mm_path, (modules / "mmproj" / "mmproj-bf16.gguf").resolve())

    def test_suggest_kind_model_id_and_shard_expansion(self) -> None:
        self.assertEqual(suggest_kind("Qwen4-35B-A3B-NVFP4.basalt"), "model")
        self.assertEqual(suggest_kind("mmproj-BF16.gguf"), "mmproj")
        self.assertEqual(suggest_kind("Qwen4-35B-A3B-engram-Q8_0.gguf"), "engram")
        self.assertEqual(suggest_kind("qwen4_dflash2.gguf"), "dflash")
        self.assertEqual(suggest_kind("gemma4-30x128.prof"), "rank")
        self.assertEqual(suggest_model_id("jesdga/Gemma-4-Basalt", "Gemma-4-26B.basalt"), "Gemma-4-26B")
        self.assertEqual(suggest_model_id("unsloth/Qwen4-35B-GGUF", "Q4/model-00001-of-00003.gguf"), "Qwen4-35B-GGUF")

        repo_files = [
            "Q4/model-00002-of-00003.gguf",
            "Q4/model-00001-of-00003.gguf",
            "Q4/model-00003-of-00003.gguf",
            "Q4/other-00001-of-00002.gguf",
        ]
        self.assertEqual(
            expand_shards(repo_files, "Q4/model-00002-of-00003.gguf"),
            [
                "Q4/model-00001-of-00003.gguf",
                "Q4/model-00002-of-00003.gguf",
                "Q4/model-00003-of-00003.gguf",
            ],
        )

    def test_curated_sources_only_includes_supported_native_pack_arches(self) -> None:
        rows = curated_sources()
        repos = {r["repo"] for r in rows}
        self.assertEqual(
            repos,
            {"jesdga/Muse-Glimmer-1.5-Basalt", "jesdga/DeepSeek-V4.1-Flash-1017-Basalt"},
        )

    def test_multi_root_models_and_attachments_scanned_together(self) -> None:
        from tests.test_basalama_catalog import _write_minimal_gguf

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            primary = root / "basalama_models"
            extra = root / "external_models"
            ensure_model_layout(primary, primary / "attachments")
            ensure_model_layout(extra, extra / "attachments")

            _write_minimal_gguf(
                primary / "local_gemma" / "gemma.gguf",
                arch="gemma4",
                name="LocalGemma",
                layers=48,
                embd=3840,
            )
            _write_minimal_gguf(
                primary / "shared_id" / "primary.gguf",
                arch="gemma4",
                name="PrimaryWins",
                layers=48,
                embd=3840,
            )
            _write_minimal_gguf(
                extra / "shared_id" / "extra.gguf",
                arch="gemma4",
                name="ExtraShadowed",
                layers=48,
                embd=3840,
            )
            _write_minimal_gguf(
                extra / "ext_qwen4" / "qwen4.gguf",
                arch="qwen4exp",
                name="ExtQwen4",
                layers=40,
                experts=256,
                ple_width=128,
            )
            _write_minimal_gguf(
                extra / "attachments" / "engram" / "ext-engram.gguf",
                arch="qwen4exp",
                name="ext-engram",
                ple_width=128,
                ple_rows=1024,
                ple_tensor_only=True,
            )

            cfg_file = root / "local_config.json"
            cfg_file.write_text(
                json.dumps({"models_dir": str(primary), "extra_models_dirs": [str(extra)]}),
                encoding="utf-8",
            )
            cfg = resolve_config(local_config_path=cfg_file)
            self.assertEqual(cfg.all_models_dirs, (primary, extra))
            cat = ModelCatalog(cfg)
            models = cat.refresh()
            self.assertEqual(set(models.keys()), {"local_gemma", "shared_id", "ext_qwen4"})
            self.assertEqual(models["shared_id"]["metadata_name"], "PrimaryWins")
            self.assertTrue(any("duplicate model ID 'shared_id'" in w["reason"] for w in cat.warnings))

            mv = view_modules(cat, models["ext_qwen4"])
            self.assertEqual([e["label"] for e in mv["engram"]], ["ext-engram.gguf"])
            self.assertEqual(mv["engram"][0]["compatibility"], "compatible")

    def test_list_hf_files_filters_and_parses_sizes(self) -> None:
        payload = json.dumps(
            [
                {"type": "file", "path": "README.md", "size": 123},
                {"type": "file", "path": "pack.basalt", "lfs": {"size": 9999}},
                {"type": "file", "path": "Q4/m-00001-of-00002.gguf", "size": 1000},
                {"type": "file", "path": "Q4/m-00002-of-00002.gguf", "size": 2000},
                {"type": "file", "path": "mmproj-F16.gguf", "size": 500},
            ]
        ).encode("utf-8")

        class _FakeOpener:
            def open(self, req, timeout=20.0):
                return _FakeResponse(payload)

        with mock.patch("basalama.model_download._build_opener", return_value=_FakeOpener()):
            files = list_hf_files("org/test-repo")
        paths = [f["path"] for f in files]
        self.assertEqual(paths, ["mmproj-F16.gguf", "pack.basalt", "Q4/m-00001-of-00002.gguf", "Q4/m-00002-of-00002.gguf"])
        by_path = {f["path"]: f for f in files}
        self.assertEqual(by_path["pack.basalt"]["size"], 9999)
        self.assertEqual(by_path["mmproj-F16.gguf"]["suggested_kind"], "mmproj")
        self.assertEqual(by_path["Q4/m-00002-of-00002.gguf"]["shard_index"], 2)
        self.assertEqual(by_path["Q4/m-00002-of-00002.gguf"]["shard_total"], 2)

    def test_download_resume_and_atomic_replace_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "models" / "demo" / "demo.gguf"
            part = dest.with_name(dest.name + ".part")
            dest.parent.mkdir(parents=True, exist_ok=True)
            part.write_bytes(b"GGUF")

            seen_range: list[str | None] = []

            class _ResumeOpener:
                def open(self, req, timeout=60.0):
                    seen_range.append(req.get_header("Range"))
                    return _FakeResponse(
                        b"5678",
                        status=206,
                        headers={"Content-Length": "4", "Content-Range": "bytes 4-7/8"},
                    )

            with mock.patch("basalama.model_download._build_opener", return_value=_ResumeOpener()):
                res = download_hf_file("org/demo", "demo.gguf", dest)
            self.assertEqual(seen_range, ["bytes=4-"])
            self.assertEqual(dest.read_bytes(), b"GGUF5678")
            self.assertFalse(part.exists())
            self.assertEqual(res["bytes"], 8)

            cancel_ev = threading.Event()
            cancel_ev.set()
            dest2 = Path(td) / "models" / "demo" / "cancel.gguf"
            with mock.patch("basalama.model_download._build_opener", return_value=_ResumeOpener()):
                with self.assertRaises(DownloadCancelled):
                    download_hf_file("org/demo", "cancel.gguf", dest2, cancel_event=cancel_ev)
            self.assertFalse(dest2.exists())

    def test_download_manager_completes_and_triggers_callback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            models = Path(td) / "models"
            modules = models / "attachments"
            refreshed = threading.Event()

            class _FullOpener:
                def open(self, req, timeout=60.0):
                    return _FakeResponse(b"GGUFDATA", status=200, headers={"Content-Length": "8"})

            mgr = DownloadManager(
                get_dirs=lambda: (models, modules),
                on_complete=refreshed.set,
            )
            with mock.patch("basalama.model_download._build_opener", return_value=_FullOpener()):
                mgr.start(repo="org/demo", files=["test.gguf"], kind="model", model_id="demo_m")
                self.assertTrue(refreshed.wait(timeout=5.0))

            deadline = time.monotonic() + 2.0
            while mgr.status()["active"] is not None and time.monotonic() < deadline:
                time.sleep(0.02)
            st = mgr.status()
            self.assertIsNone(st["active"])
            self.assertEqual(st["last"]["state"], "done")
            self.assertEqual((models / "demo_m" / "test.gguf").read_bytes(), b"GGUFDATA")


if __name__ == "__main__":
    unittest.main()
