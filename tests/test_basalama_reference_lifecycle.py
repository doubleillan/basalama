"""Temporary writer ownership for direct GGUF references, with synthetic headers."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from basalama import reference_loader as loader

loader._ensure_basalt_tools_on_path()
import convert
import model_file
import model_sections


class DirectReferenceLifetimeTest(TestCase):
    def setUp(self):
        work = self.enterContext(TemporaryDirectory())
        self.base = Path(work) / "untouched.gguf"
        self.base.write_bytes(b"synthetic source - not a model")
        self.cache = Path(work) / "cache"
        self.cache.mkdir()
        self.source = self.base.read_bytes()
        head = SimpleNamespace(
            metadata={"general.architecture": "qwen35", "qwen35.block_count": 3},
            tensors=[],
        )
        self.enterContext(patch.object(model_sections, "GGUFFile", return_value=head))

    def test_export_failure_closes_writer_before_cleanup(self):
        created = []
        actual_writer = model_file.ModelWriter

        def writer(*args, **kwargs):
            item = actual_writer(*args, **kwargs)
            created.append(item)
            self.addCleanup(item.f.close)
            return item

        with patch.object(model_file, "ModelWriter", side_effect=writer), \
                patch.object(convert, "export_tokenizer", side_effect=OSError("fixture export failed")), \
                self.assertRaisesRegex(OSError, "fixture export failed"):
            with loader.open_gguf_reference(self.base, self.cache):
                self.fail("failed manifest escaped preparation")

        self.assertEqual(len(created), 1)
        self.assertTrue(created[0].f.closed)
        self.assertEqual(list(self.cache.iterdir()), [])
        self.assertEqual(self.base.read_bytes(), self.source)

    def test_partial_constructor_failure_removes_owned_manifest(self):
        def partial_writer(path, *, exclusive):
            self.assertTrue(exclusive)
            with open(path, "xb") as f:
                f.write(b"partial")
            raise OSError("fixture initial write failed")

        with patch.object(model_file, "ModelWriter", side_effect=partial_writer), \
                self.assertRaisesRegex(OSError, "fixture initial write failed"):
            with loader.open_gguf_reference(self.base, self.cache):
                self.fail("failed manifest escaped preparation")

        self.assertEqual(list(self.cache.iterdir()), [])
        self.assertEqual(self.base.read_bytes(), self.source)

    def test_success_preserves_foreign_manifest_and_cleans_own(self):
        foreign = self.cache / "reference-gguf-fixed.basalt"
        foreign.write_bytes(b"unrelated")
        with patch.object(loader.uuid, "uuid4", return_value=SimpleNamespace(hex="fixed")), \
                patch.object(convert, "export_tokenizer", return_value=[]):
            with loader.open_gguf_reference(self.base, self.cache) as reference:
                self.assertNotEqual(reference.manifest_path, foreign)
                self.assertTrue(model_file.ModelFile(str(reference.manifest_path)).verify("meta"))
                self.assertEqual(foreign.read_bytes(), b"unrelated")

        self.assertEqual(list(self.cache.iterdir()), [foreign])
        self.assertEqual(self.base.read_bytes(), self.source)

