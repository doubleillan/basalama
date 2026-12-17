import pytest

from basalama.qwen35_stage_weights import plan_qwen35_stage_weights
from tools.gguf_writer import GGUFWriter


CORE = ("attn_norm.weight", "post_attention_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")
GDN = ("attn_qkv.weight", "attn_gate.weight", "ssm_conv1d.weight", "ssm_a", "ssm_dt.bias", "ssm_norm.weight",
       "ssm_alpha.weight", "ssm_beta.weight", "ssm_out.weight")
ATTN = ("attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight")


def source(tmp_path, *, draft=True, arch="qwen35", missing=None, missing_embedding=False, declare_partial=False):
    w = GGUFWriter()
    w.add("general.architecture", arch)
    w.add("qwen35.block_count", 4 + draft)
    w.add("qwen35.embedding_length", 2)
    w.add("qwen35.nextn_predict_layers", int(draft))
    w.add("qwen35.attention.recurrent_layers", [True, True, False, True])
    w.add("tokenizer.ggml.tokens", ["a", "b", "c"])
    if declare_partial:
        w.add("illama.stage.lo", 0)
        w.add("illama.stage.hi", 2)
    if not missing_embedding:
        w.add_raw("token_embd.weight", [2, 3], "F32", b"\x10" * 24)
    w.add_raw("output.weight", [2, 3], "F32", b"\x20" * 24)
    w.add_raw("output_norm.weight", [2], "F32", b"\x30" * 8)
    for i in range(4):
        for suffix in CORE + (ATTN if i == 2 else GDN):
            name = f"blk.{i}.{suffix}"
            if name != missing:
                w.add_raw(name, [2], "F32", bytes((i + 1,)) * 8)
    if draft:
        w.add_raw("blk.4.nextn.eh_proj.weight", [2], "F32", b"\x40" * 8)
    return w.write(tmp_path / "source.gguf")


def test_dense_ranges_include_only_their_io_and_base_layers(tmp_path):
    p = source(tmp_path)
    a = plan_qwen35_stage_weights(p, 2)
    assert (a.layers, a.draft_layers, a.width, a.handoff_bytes) == (4, 1, 2, 4)
    front, rear = a.front, a.rear
    assert (front.begin, front.end, front.gdn_layers, front.attention_layers) == (0, 2, (0, 1), ())
    assert (rear.begin, rear.end, rear.gdn_layers, rear.attention_layers) == (2, 4, (3,), (2,))
    ft, rt = {x.name: x for x in front.weights}, {x.name: x for x in rear.weights}
    assert not ft.keys() & rt.keys()
    assert {"token_embd.weight"} == {n for n in ft if not n.startswith(("blk.0.", "blk.1."))}
    assert {"output_norm.weight", "output.weight"} == {n for n in rt if not n.startswith(("blk.2.", "blk.3."))}
    assert not any(n.startswith("blk.4.") for n in ft | rt)
    with p.open("rb") as stream:
        for t, raw in ((ft["token_embd.weight"], b"\x10" * 24), (rt["blk.2.attn_q.weight"], b"\x03" * 8)):
            stream.seek(t.offset)
            assert stream.read(t.size) == raw


@pytest.mark.parametrize("cut", [False, 0, 4, 5])
def test_cut_must_be_strictly_inside_base_layers(tmp_path, cut):
    with pytest.raises(ValueError, match="cut must leave base layers"):
        plan_qwen35_stage_weights(source(tmp_path), cut)


@pytest.mark.parametrize("kwargs,match", [({"arch": "qwen4exp"}, "complete single-file dense"),
    ({"declare_partial": True}, "complete single-file dense"), ({"missing": "blk.2.attn_k.weight"}, "missing layer 2"),
    ({"missing_embedding": True}, "missing token_embd")])
def test_incomplete_or_incompatible_sources_fail_closed(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        plan_qwen35_stage_weights(source(tmp_path, **kwargs), 2)


def test_native_wire_is_little_endian_bf16_not_fp32(tmp_path):
    plan = plan_qwen35_stage_weights(source(tmp_path, draft=False), 2)
    # BF16 1.0 and -2.0, not two FP32 values.
    assert plan.decode_handoff("803f00c0") == b"\x80\x3f\x00\xc0"
    for frame in ("0000803f000000c0", "803f00zz", "000000  ", "807f003f", "c0ff003f"):
        with pytest.raises(ValueError):
            plan.decode_handoff(frame)
