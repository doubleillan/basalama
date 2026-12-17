from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from basalama.reference_loader import _qwen4_engram_reference, _ensure_basalt_tools_on_path, open_model_reference


class RearStageEngramReferenceTest(unittest.TestCase):
    def test_default_ple_required_and_referenced(self):
        with self.assertRaisesRegex(ValueError, "Engram"):
            _qwen4_engram_reference(None, None, 48)
        with TemporaryDirectory() as folder:
            table = Path(folder) / "real.gguf"
            table.write_bytes(b"test payload")
            _ensure_basalt_tools_on_path()
            tensor = SimpleNamespace(name="per_layer_token_embd.weight")
            with patch("model_sections.GGUFFile", return_value=SimpleNamespace(tensors=[tensor])):
                path, metadata = _qwen4_engram_reference(table, None, 48)
            self.assertEqual(path, table.resolve())
            self.assertEqual(metadata, {"engram": str(path)})

    def test_rear_requires_valid_cut_and_encodes_no_engram_path(self):
        self.assertEqual(_qwen4_engram_reference(None, 34, 48), (None, {"ple_omitted_rear_cut": 34}))
        for cut in (True, 1, 48, -1, 34.0):
            with self.subTest(cut=cut), self.assertRaisesRegex(ValueError, "cut"):
                _qwen4_engram_reference(None, cut, 48)
        with self.assertRaisesRegex(ValueError, "cannot also specify"):
            _qwen4_engram_reference("existing.gguf", 34, 48)

    def test_dispatcher_omits_only_for_qwen4_with_explicit_rear_cut(self):
        @contextmanager
        def capture(path, engram, cache, **kw):
            yield path, engram, cache, kw

        qwen = {"path": "base.gguf", "arch": "qwen4exp"}
        with patch("basalama.reference_loader.open_qwen4exp_reference", capture):
            with open_model_reference(qwen, None, "cache", rear_stage_cut=34) as ref:
                self.assertEqual(ref, ("base.gguf", None, "cache", {"draft_path": None, "rear_stage_cut": 34}))
            with self.assertRaisesRegex(ValueError, "Engram"):
                with open_model_reference(qwen, None, "cache"):
                    pass
            with self.assertRaisesRegex(ValueError, "not supported"):
                with open_model_reference({**qwen, "arch": "gemma4"}, None, "cache", rear_stage_cut=34):
                    pass
