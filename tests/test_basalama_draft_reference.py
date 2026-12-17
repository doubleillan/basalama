from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from basalama.draft_reference import add_qwen4_dflash2
from basalama.modules import check_mtp_compatibility
from basalama.reference_loader import _ensure_basalt_tools_on_path, open_model_reference

_ensure_basalt_tools_on_path()
import model_sections as S
from model_file import ModelFile, ModelWriter


class DraftReferenceTest(unittest.TestCase):
    def fixture(self, directory):
        tokens = ["<mask>", "a"]
        h, x, y = 32, 128, 128
        meta = {"general.architecture": "dflash", "tokenizer.ggml.tokens": tokens,
                "tokenizer.ggml.mask_token_id": 0}
        meta.update({"dflash." + k: v for k, v in {
            "block_count": 1, "embedding_length": h, "block_size": 8,
            "attention.sliding_window": 32, "attention.head_count": 1, "attention.head_count_kv": 1,
            "attention.key_length": 128, "attention.value_length": 128, "feed_forward_length": 64,
            "conv_group_size": 16, "conv_kernel_size": 2, "selector_rank": 32, "selector_top_k": 1,
            "rope.freq_base": 10000.0, "attention.layer_norm_rms_epsilon": 1e-6, "target_layers": [0],
            "attention.sliding_window_pattern": [True]}.items()})
        global_shapes = {
            "fc.weight": [h, h], "enc.output_norm.weight": [h], "output_norm.weight": [h],
            "selector_hidden.weight": [h, 32], "selector_predecessor.weight": [32, 2],
            "selector_successor.weight": [32, 2],
        }
        layer_shapes = {
            "attn_norm.weight": [h], "ffn_norm.weight": [h], "attn_q.weight": [h, x],
            "attn_k.weight": [h, y], "attn_v.weight": [h, y], "attn_output.weight": [x, h],
            "attn_q_norm.weight": [128], "attn_k_norm.weight": [128], "ffn_gate.weight": [h, 64],
            "ffn_up.weight": [h, 64], "ffn_down.weight": [64, h], "attn_conv_base": [h, 2, 2],
            "ffn_conv_base": [h, 2, 2], "attn_conv_proj.weight": [h, 8], "ffn_conv_proj.weight": [h, 8],
        }
        path = Path(directory) / "draft.gguf"
        payload = bytearray()
        tensors = []
        for name, shape in {**global_shapes, **{"blk.0." + k: v for k, v in layer_shapes.items()}}.items():
            kind = "Q8_0" if name == "fc.weight" else "F32" if name == "output_norm.weight" else "BF16"
            num = 1
            for dim in shape:
                num *= dim
            raw = (b"\x00\x3c" + bytes(range(32))) * (num // 32) if kind == "Q8_0" else (
                b"\x00\x00\x80\x3f" * num if kind == "F32" else b"\x80\x3f" * num)
            tensors.append(SimpleNamespace(name=name, shape=shape, offset=len(payload), type_name=kind,
                                           expected_bytes=lambda raw=raw: len(raw)))
            payload.extend(raw)
        path.write_bytes(payload)
        target = {"qwen4exp.block_count": 4, "qwen4exp.embedding_length": h, "tokenizer.ggml.tokens": tokens}
        return path, target, SimpleNamespace(metadata=meta, data_start=0, tensors=tensors)

    def test_native_section_including_q8_and_f32(self):
        with TemporaryDirectory() as directory:
            path, target, fixture = self.fixture(directory)
            pack = Path(directory) / "test.basalt"
            original = path.read_bytes()
            with patch.object(S, "GGUFFile", return_value=fixture):
                writer = ModelWriter(str(pack))
                record = add_qwen4_dflash2(writer, path, target)
                writer.close()
            reader = ModelFile(str(pack))
            section = reader.read("dflash2")
            self.assertTrue(reader.verify("dflash2"))
            self.assertEqual(len(section), record["bytes"])
            self.assertEqual(len(record["tensors"]), 21)
            fc = record["tensors"]["fc.weight"]
            self.assertEqual(fc["type"], "Q8_0")
            self.assertEqual(section[:fc["bytes"]], original[:fc["bytes"]])
            norm = record["tensors"]["norm.weight"]
            self.assertEqual(section[norm["offset"]:norm["offset"] + norm["bytes"]], b"\x80\x3f" * 32)
            self.assertTrue(all(t["offset"] % 256 == 0 for t in record["tensors"].values()))
            self.assertEqual(path.read_bytes(), original)

    def test_reject_wrong_tokens_out_of_range_missing_and_wrong_arch(self):
        with TemporaryDirectory() as directory:
            path, target, fixture = self.fixture(directory)
            with patch.object(S, "GGUFFile", return_value=fixture):
                for change, message in (
                    ({"tokenizer.ggml.tokens": ["a", "<mask>"]}, "same hidden width and token IDs"),
                    ({"dflash.target_layers": [3]}, "invalid target layers"),
                    ({"general.architecture": "qwen4exp-mtp"}, "not DFlash2"),
                ):
                    saved = fixture.metadata.copy()
                    fixture.metadata.update(change)
                    with self.assertRaisesRegex(ValueError, message):
                        add_qwen4_dflash2(None, path, target)
                    fixture.metadata = saved
                fixture.tensors.pop()
                with self.assertRaisesRegex(ValueError, "tensor missing"):
                    add_qwen4_dflash2(None, path, target)
            with self.assertRaisesRegex(ValueError, "cannot mount"):
                with open_model_reference({"arch": "qwen35moe", "mtp_path": str(path)}, None, directory):
                    self.fail("unsupported external draft was silently ignored")

    def test_catalog_recognizes_only_a_valid_native_dflash2_binding(self):
        with TemporaryDirectory() as directory:
            path, target, fixture = self.fixture(directory)
            base = Path(directory) / "base.gguf"
            base.write_bytes(b"metadata")
            row = {"path": str(path)}
            model = {"arch": "qwen4exp", "path": str(base), "embedding_length": 32}
            def open_gguf(file):
                return SimpleNamespace(metadata=target) if file == base else fixture
            with patch("basalama.modules._module_header", return_value={"dflash": {"embedding_length": 32}}):
                with patch.object(S, "GGUFFile", side_effect=open_gguf):
                    self.assertEqual(check_mtp_compatibility(model, row)[0], "compatible")
                    self.assertEqual(check_mtp_compatibility({**model, "arch": "qwen35moe"}, row)[0], "unchecked")
                    target["tokenizer.ggml.tokens"] = ["a", "<mask>"]
                    base.write_bytes(b"different metadata")
                    self.assertEqual(check_mtp_compatibility(model, row)[0], "incompatible")
