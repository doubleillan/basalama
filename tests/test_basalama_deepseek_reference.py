import sys
import tempfile
import unittest
from pathlib import Path

from basalama.deepseek_reference import inspect_deepseek_reference

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gguf_writer import GGUFWriter


def model(path, layer, split=None):
    gg = GGUFWriter()
    gg.add("general.architecture", "deepseek41")
    gg.add("deepseek41.block_count", 2, "u32")
    gg.add("deepseek41.expert_count", 2, "u32")
    if split is not None:
        gg.add("split.no", split, "u16")
        gg.add("split.count", 2, "u16")
        gg.add("split.tensors.count", 6, "i32")
    for role in ("gate", "up", "down"):
        gg.add_raw(f"blk.{layer}.ffn_{role}_exps.weight", [256, 1, 2], "IQ1_S", b"\x5a" * 100)
    return gg.write(path)


class DeepseekReferenceTest(unittest.TestCase):
    def test_ordinary_split_from_either_shard(self):
        with tempfile.TemporaryDirectory() as root:
            p = model(Path(root) / "ds-00001-of-00002.gguf", 0, 0)
            q = model(Path(root) / "ds-00002-of-00002.gguf", 1, 1)
            report = inspect_deepseek_reference(q)
            self.assertEqual(report["present_layers"], [0, 1])
            self.assertEqual(report["missing_layers"], [])
            self.assertEqual(report["tensor_count"], 6)
            gate = report["expert_layers"][0]["gate"]
            self.assertEqual(Path(gate["path"]), p.resolve())
            self.assertEqual(gate["bytes_per_expert"], 50)
            self.assertEqual(p.read_bytes()[gate["offset"]:gate["offset"] + 100], b"\x5a" * 100)
            self.assertFalse(report["native_ready"])

    def test_partial_nonstandard_file_is_not_complete(self):
        with tempfile.TemporaryDirectory() as root:
            path = model(Path(root) / "layers-01-01.gguf", 1)
            report = inspect_deepseek_reference(path)
            self.assertEqual(report["missing_layers"], [0])
            self.assertFalse(report["embedded_engram"])

    def test_rejects_missing_shard_and_truncated_tensor(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            p = model(root / "ds-00001-of-00002.gguf", 0, 0)
            with self.assertRaisesRegex(Exception, "missing model shards"):
                inspect_deepseek_reference(p)
            q = model(root / "sliced.gguf", 0)
            down = inspect_deepseek_reference(q)["expert_layers"][0]["down"]
            with q.open("r+b") as f:
                f.truncate(down["offset"] + down["bytes"] - 1)
            with self.assertRaisesRegex(ValueError, "truncated tensor"):
                inspect_deepseek_reference(q)
