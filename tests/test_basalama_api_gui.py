"""CPU-only unit tests for basalama prompt formatting, think stream splitting, controller, and HTTP endpoints."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

_REPO = str(Path(__file__).resolve().parent.parent)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from basalama.api_server import make_api_server
from basalama.controller import BasalamaController
from basalama.engine_session import _ThinkStreamSplitter, format_chatml_prompt


class BasalamaApiAndPromptTest(unittest.TestCase):
    def test_chatml_prompt_and_continue(self) -> None:
        p = format_chatml_prompt([{"role": "user", "content": "hi"}], think=False)
        self.assertIn("<|im_start|>user\nhi<|im_end|>\n", p)
        self.assertTrue(p.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

        p_cont = format_chatml_prompt(
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hel"}],
            continue_final="content",
        )
        self.assertTrue(p_cont.endswith("<|im_start|>assistant\nHel"))

    def test_think_stream_splitter(self) -> None:
        sp = _ThinkStreamSplitter(starts_in_think=False)
        r_all, c_all = [], []
        for piece in ["<thi", "nk>step 1", " step 2</th", "ink>Final answer"]:
            r, c = sp.feed(piece)
            r_all.append(r)
            c_all.append(c)
        rf, cf = sp.flush()
        r_all.append(rf)
        c_all.append(cf)
        self.assertEqual("".join(r_all), "step 1 step 2")
        self.assertEqual("".join(c_all), "Final answer")

    def test_api_health_and_models_loopback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "models").mkdir()
            (root / "modules").mkdir()
            ctrl = BasalamaController(models_dir_arg=root / "models", modules_dir_arg=root / "modules")
            srv = make_api_server(ctrl.session, "127.0.0.1", 0)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                port = srv.server_port
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                    h = json.loads(r.read().decode())
                    self.assertEqual(h["service"], "basalama")
                    self.assertFalse(h["loaded"])
                with opener.open(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                    m = json.loads(r.read().decode())
                    self.assertEqual(m["object"], "list")
            finally:
                srv.shutdown()
                srv.server_close()
                ctrl.close()


    def test_kv_k_v_separation(self):
        from basalama.engine_session import resolve_basalt_kv
        self.assertEqual(resolve_basalt_kv("qwen4exp", "fp16", None), "fp16")
        self.assertEqual(resolve_basalt_kv("qwen4exp", "int8", "q4_0"), "k8v4")
        self.assertEqual(resolve_basalt_kv("qwen4exp", "int8", "q5_1"), "k8v5")
        self.assertEqual(resolve_basalt_kv("qwen35", "int8", "q5_1"), "k8v5")
        self.assertEqual(resolve_basalt_kv("gemma4", "fp8", "fp8"), "fp8")
        with self.assertRaises(ValueError):
            resolve_basalt_kv("gemma4", "int8", "q4_0")
        with self.assertRaises(ValueError):
            resolve_basalt_kv("qwen35", "int8", "q4_0")


if __name__ == "__main__":
    unittest.main()
