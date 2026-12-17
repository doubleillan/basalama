"""In-memory startup fixtures. No engine, model files or network."""
from contextlib import nullcontext, redirect_stderr
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from basalama import native_stage as ns, reference_loader as ref


class Startup(unittest.TestCase):
    def setUp(self):
        self.log = io.StringIO()
        self.enterContext(redirect_stderr(self.log))
        self.enterContext(patch.dict(os.environ, BASALAMA_STAGE_TRACE="1"))

    def events(self):
        raw = self.log.getvalue()
        self.assertNotIn("PRIVATE", raw)
        return [json.loads(line) for line in raw.splitlines()]

    def phases(self, state="done"):
        return [e["phase"] for e in self.events() if e["state"] == state]

    def fixture(self):
        tensor = NS(type_id=30, shape=[128, 128], offset=0)
        gguf = NS(metadata={"qwen4exp.block_count": 48}, data_start=0)
        model = NS(files=[gguf], where={"blk.0.attn_q.weight": (gguf, tensor, None),
                                        "output.weight": (gguf, tensor, None)})
        sections = Mock()
        sections.SourceModel.return_value = model
        sections.GGUFFile.return_value.tensors = [NS(name="per_layer_token_embd.weight")]
        sections.Dense.return_value = NS(todo=[("x", tensor, None, False)],
                                         chunks=lambda: iter([b"x"]), index_text=lambda: b"index")
        sections.Experts.return_value = NS(layout=[], n_expert=1)
        convert = Mock()
        convert.source_tensors.return_value = (None, [])
        convert.export_tokenizer.return_value = []
        files = Mock()
        files.ModelFile.return_value.names.return_value = ["meta"]
        self.enterContext(patch.dict(sys.modules, model_sections=sections, convert=convert,
                                     hc8=NS(section=lambda *args: b"x"), model_file=files))
        self.enterContext(patch.object(ref, "_ensure_basalt_tools_on_path"))
        self.enterContext(patch.object(ref, "mmap", NS(mmap=Mock(side_effect=lambda *a, **kw: io.BytesIO()),
                                                       ACCESS_WRITE=1)))
        self.convert = self.enterContext(patch.object(ref, "_quantize_bf16_to_i8_into"))
        self.enterContext(patch.object(ref, "tempfile", NS(TemporaryDirectory=lambda **kw: nullcontext("PRIVATE"))))
        self.enterContext(patch.object(Path, "mkdir"))
        self.enterContext(patch.object(Path, "stat", return_value=NS(st_size=1)))
        self.enterContext(patch.object(Path, "resolve", lambda p, **kw: p))
        self.unlink = self.enterContext(patch.object(Path, "unlink"))
        self.files = files
        return ref.open_qwen4exp_reference("PRIVATE", "PRIVATE", "PRIVATE")

    def test_reference(self):
        with self.fixture():
            self.assertEqual(self.phases(), ["gguf_header", "ple_header", "reference_plan",
                "dense_chunks", "dense_map", "hc8_map", "projection_map", "projection_convert",
                "head_map", "head_convert", "manifest_write", "manifest_verify"])
        self.unlink.assert_called_once()

    def test_write_failure(self):
        ctx = self.fixture()
        writer = self.files.ModelWriter.return_value
        writer.add_bytes.side_effect = OSError(28, "PRIVATE")
        self.unlink.side_effect = lambda **kw: writer.f.close.assert_called_once()
        with self.assertRaises(OSError), ctx:
            self.fail()
        self.unlink.assert_called_once()
        self.assertEqual(self.phases("failed"), ["manifest_write"])
        self.assertEqual(self.events()[-1]["code"], 28)

    def test_collision(self):
        ctx = self.fixture()
        self.files.ModelWriter.side_effect = FileExistsError("PRIVATE")
        with self.assertRaises(FileExistsError), ctx:
            self.fail()
        self.unlink.assert_not_called()
        self.assertEqual(self.phases("failed"), ["manifest_write"])

    def test_conversion_failure(self):
        ctx = self.fixture()
        self.convert.side_effect = MemoryError("PRIVATE")
        with self.assertRaises(MemoryError), ctx:
            self.fail()
        self.assertEqual(self.phases("failed"), ["projection_convert"])
        self.files.ModelWriter.assert_not_called()

    def child(self, output, code):
        proc = Mock(pid=123, stdout=io.BytesIO(output))
        proc.poll.return_value = proc.wait.return_value = code
        self.enterContext(patch.object(ns.subprocess, "Popen", return_value=proc))
        return ns.NativeStage(["PRIVATE"], 1, timeout=2)

    def test_ready(self):
        self.child(b"STAGE_READY 1 0 32 2 8\n", 0).close()
        self.assertEqual(self.phases(), ["native_spawn", "STAGE_READY", "native_exit"])

    def test_manager_probe(self):
        with patch.object(ns.socket, "create_connection"), patch.object(ns, "frame_read", return_value=b"x"*32), \
                patch.object(ns, "signed_send"), patch.object(ns, "signed_read", return_value={}):
            ns.Peer(("PRIVATE", 1), b"PRIVATE").call({"op": "describe"})
        self.assertEqual(self.phases(), ["peer_connect", "first_peer_connection", "peer_challenge",
                                        "peer_describe_send", "peer_describe_reply", "peer_describe"])

    def test_early_exit(self):
        with self.assertRaises(ns.StageError):
            self.child(b"", 17)
        self.assertEqual(self.phases("failed"), ["native_ready_eof", "STAGE_READY"])
        self.assertIn(17, [e.get("code") for e in self.events()])

    def test_redaction(self):
        with self.assertRaises(ns.StageError) as err:
            self.child(b"STAGE_HAND PRIVATE\n", 1)
        self.assertNotIn("PRIVATE", str(err.exception))
        self.assertEqual(self.phases("failed"), ["STAGE_READY"])

    def test_ready_timeout(self):
        obj = ns.NativeStage.__new__(ns.NativeStage)
        obj.lines, obj.timeout = ns.queue.Queue(), 0
        with self.assertRaises(ns.StageError):
            obj._expect("STAGE_READY")
        self.assertEqual(self.phases("failed"), ["native_ready_timeout"])

    def test_spawn_failure(self):
        with patch.object(ns.subprocess, "Popen", side_effect=OSError(2, "PRIVATE")), self.assertRaises(OSError):
            ns.NativeStage(["PRIVATE"], 1)
        self.assertEqual(self.phases("failed"), ["native_spawn"])

    def test_peer_eof(self):
        with patch.object(ns.socket, "create_connection"), patch.object(ns, "frame_read", return_value=b"x"*32), \
                patch.object(ns, "signed_send"), patch.object(ns, "signed_read", side_effect=EOFError("peer closed")), \
                self.assertRaises(ns.StageError):
            ns.Coordinator(NS(stage=1, shape=dict(lo=0, hi=32, width=2, context=8)),
                           ns.Peer(("PRIVATE", 1), b"PRIVATE"), "PRIVATE", 48, 32)
        self.assertEqual(self.phases().count("first_peer_connection"), 1)
        self.assertEqual(self.phases().count("peer_challenge"), 2)
        self.assertEqual(self.phases().count("peer_describe_send"), 2)
        self.assertEqual(self.phases("failed"), ["peer_describe_reply", "peer_describe_reply",
                                               "peer_describe", "peer_topology"])


if __name__ == "__main__":
    unittest.main()
