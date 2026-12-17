import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from basalama import draft_reference as draft
from basalama.modules import check_mtp_compatibility
from basalama.reference_loader import _ensure_basalt_tools_on_path


_ensure_basalt_tools_on_path()
import model_sections as S


class QfnMtpTest(unittest.TestCase):
    def fixture(self):
        target = {f"qwen4exp.{k}": v for k, v in draft._QFN_MTP_TARGET.items()}
        target.update({"general.architecture": "qwen4exp", "qwen4exp.block_count": 48,
                       "tokenizer.ggml.tokens": ["test"] * 248320})
        digest = hashlib.sha256(json.dumps(target["tokenizer.ggml.tokens"], separators=(",", ":")).encode()).hexdigest()
        t = []
        offset = 0
        for name, shape in draft._qfn_mtp_tensor_specs().items():
            kind = 42 if ".experts." in name else 0 if len(shape) == 1 else 30
            n = int(np.prod(shape))
            size = n // 64 * 18 if kind == 42 else n * (4 if kind == 0 else 2)
            t.append(SimpleNamespace(name=name, shape=shape, type_id=kind, offset=offset,
                                     expected_bytes=lambda n=size: n))
            offset = (offset + size + 31) & ~31
        gguf = SimpleNamespace(tensors=t, data_start=32, metadata={
            "general.architecture": "qwen4exp-mtp", "illama.mtp.expert_format": "q2_0",
            "illama.mtp.draft_vocab": [17, 248319, 0],
        })
        return target, gguf, digest, offset + 32

    def test_validate_geometry_types_ranges_and_vocab(self):
        target, gguf, digest, size = self.fixture()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "draft.gguf"
            path.touch()
            with patch.object(draft, "_QFN_TOKEN_SHA256", digest), \
                    patch.object(draft, "_file_fingerprint", return_value=(0, 0, size, 0, 0)), \
                    patch.object(S, "GGUFFile", return_value=gguf):
                plan = draft.plan_qfn_mtp(path, target)
                self.assertEqual(len(plan.dense), 29)
                self.assertTrue(all(t.offset % 256 == 0 for t in plan.dense))
                self.assertEqual(plan.vocab, struct.pack("<iii", 17, 248319, 0))
                rows = {t.name: t for t in plan.dense}
                self.assertEqual((rows["fc_embedding.weight"].kind, rows["fc_embedding.weight"].nbytes),
                                 ("q8_0", 2560 * 2560 // 32 * 34))
                with self.assertRaisesRegex(ValueError, "48-layer geometry"):
                    draft.plan_qfn_mtp(path, {**target, "qwen4exp.block_count": 40})
                target["tokenizer.ggml.tokens"][1] = "wrong"
                with self.assertRaisesRegex(ValueError, "tokenizer"):
                    draft.plan_qfn_mtp(path, target)
                target["tokenizer.ggml.tokens"][1] = "test"
                with patch.dict(gguf.metadata, {"illama.mtp.draft_vocab": [0, 0]}):
                    with self.assertRaisesRegex(ValueError, "embedded draft vocabulary"):
                        draft.plan_qfn_mtp(path, target)
                gguf.tensors[1].offset = gguf.tensors[0].offset
                with self.assertRaisesRegex(ValueError, "overlap"):
                    draft.plan_qfn_mtp(path, target)
                gguf.tensors[1].offset = size + 32
                with self.assertRaisesRegex(ValueError, "out of bounds"):
                    draft.plan_qfn_mtp(path, target)

    def test_dense_index_offsets_norm_conversion_and_q8(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "small.bin"
            original = struct.pack("<ff", -0.25, 1.5) + bytes(64) + b"\x80\x3f"
            path.write_bytes(original)
            plan = draft._QfnMtpPlan(path, draft._file_fingerprint(path), (
                draft._MtpDense("norm.weight", "f32", 1, 2, 0, 8, 0, 8),
                draft._MtpDense("fc.weight", "q8_0", 1, 32, 256, 34, 8, 64),
                draft._MtpDense("router.weight", "bf16", 1, 1, 512, 2, 72, 2),
            ), 0, 0, bytes(4))
            dense = draft.pack_qfn_mtp_dense(plan)
            self.assertEqual(dense[:8], struct.pack("<ff", 0.75, 2.5))
            self.assertEqual(dense[8:512], bytes(504))
            self.assertEqual(dense[512:], b"\x80\x3f")
            self.assertIn(b"fc.weight q8_0 1 32 256 34\n", plan.dense_index)
            self.assertEqual(path.read_bytes(), original)

    def test_expert_planes_keep_codes_scales_and_gate_up_row_order(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "dummy"
            path.touch()
            plan = draft._QfnMtpPlan(path, draft._file_fingerprint(path), (), 32, 64, b"")
            g = np.zeros((1280, 40, 18), dtype=np.uint8)
            d = np.zeros((2560, 10, 18), dtype=np.uint8)
            g[0, 0], g[640, 0], d[0, 0] = 1, 2, 3
            with patch.object(draft, "_read_draft_range", side_effect=(g.tobytes(), d.tobytes())) as read:
                seq = draft._qfn_mtp_experts(plan)
                blob = next(seq)
                seq.close()
            self.assertEqual([call.args[1] for call in read.call_args_list], [32, 64])
            self.assertEqual(len(blob), 3 * (2560 * 640 * 18 // 64))
            n = 1280 * 40 * 16
            s = n + 2560 * 10 * 16
            self.assertEqual((blob[:16], blob[640:656], blob[n:n + 16]), (bytes([1]) * 16, bytes([2]) * 16, bytes([3]) * 16))
            self.assertEqual((blob[s:s + 2], blob[s + 80:s + 82], blob[s + 1280 * 40 * 2:s + 1280 * 40 * 2 + 2]),
                             (b"\x01\x01", b"\x02\x02", b"\x03\x03"))

    def test_candidate_cannot_silently_become_dflash(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "mtp.gguf"
            p.touch()
            with patch("basalama.modules._module_header", return_value={"arch": "qwen4exp-mtp"}), \
                    patch.object(draft, "check_qfn_mtp") as validate:
                self.assertEqual(check_mtp_compatibility({"arch": "qwen4exp", "path": str(p)}, {"path": str(p)})[0],
                                 "compatible")
                validate.assert_called_once()
                self.assertEqual(check_mtp_compatibility({"arch": "gemma4", "path": str(p)}, {"path": str(p)})[0],
                                 "incompatible")

    def test_expected_sections_are_named_for_native_loader(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "mtp.gguf"
            p.touch()
            dense = b"a"
            plan = draft._QfnMtpPlan(p, draft._file_fingerprint(p),
                                    (draft._MtpDense("w", "bf16", 1, 1, 0, 1, 0, 1),), 0, 0, bytes(4))
            writer = Mock()
            writer.add_chunks.return_value = 707788800
            draft.add_qfn_mtp(writer, plan, dense)
            self.assertEqual(writer.add_chunks.call_args.args[0], "mtp/experts")
            self.assertEqual([call.args[0] for call in writer.add_bytes.call_args_list],
                             ["mtp/dense", "mtp/dense.index", "mtp/draft_vocab"])
