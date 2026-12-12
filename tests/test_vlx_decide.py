"""VLX-Decide-style noncausal run: the full-attention row mask, the K-split down projection, the
splice-able DeltaNet recurrence and the scratch bound.

The model itself (Qwen3.5-2B text backbone, no LM head, one noncausal pass over the prompt) is a
cfg with `linear_attention` x 3 then `full_attention`, repeated -- see docs/vlx_decide_2b/TODO.md.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tars_mini import contract as C
from tars_mini import llm as L
from tars_mini import qwen_ref as Q
from tars_mini import rtlsim
from tars_mini.golden import Machine

F32 = np.float32


def _cfg(intermediate_size=4608, layers=4):
    types = (["linear_attention"] * 3 + ["full_attention"]) * layers
    return Q.make_config(dict(Q.CFG_SMALL, intermediate_size=intermediate_size), types)


def _cfg_types(types, intermediate_size=4608):
    return Q.make_config(dict(Q.CFG_SMALL, intermediate_size=intermediate_size), list(types))


def _lower(cfg, w, T, **kw):
    return L.QwenLowering(cfg, w, max_tokens=T, ddr_bytes=1 << 27, head=False,
                          scratch_bytes=L.min_scratch_bytes(cfg, T, noncausal=True),
                          keep_layers=True, noncausal=True, **kw)


def _golden(low, x, P):
    ddr, q, n = low.p.build()
    m = Machine(bytearray(ddr), gemv_only=True)
    st = m.run_queue(q, n)
    assert st.done and st.err_code == 0, st
    return low.final_of(m.ddr, P)


# ---------------------------------------------------------------------- the K split
def test_down_proj_splits_when_k_exceeds_gemv_k():
    cfg = _cfg(intermediate_size=4608)                    # 4608 > GEMV_K 4096: two K=2304 blocks
    w = Q.random_weights(cfg, seed=3)
    low = L.QwenLowering(cfg, w, max_tokens=8, ddr_bytes=1 << 27, head=False, keep_layers=False)
    for i, t in enumerate(low.types):
        down = low.lw[i]["down"]
        assert isinstance(down, list) and len(down) == 2
        assert [d.n for d in down] == [cfg.hidden_size] * 2      # both blocks span the output width
        assert sum(d.k for d in down) == cfg.intermediate_size   # ... and split the contraction
    # ... and stays one block when it fits
    cfg_small = _cfg(intermediate_size=512)
    w_small = Q.random_weights(cfg_small, seed=3)
    low_small = L.QwenLowering(cfg_small, w_small, max_tokens=8, ddr_bytes=1 << 27, head=False,
                               keep_layers=False)
    assert all(not isinstance(d["down"], list) for d in low_small.lw)


def test_split_gemm_matches_one_block():
    """A colv'd K block reads the right int8 columns with the same per-token scale."""
    from tars_mini.compiler import quantize_weight
    rng = np.random.default_rng(0)
    M, N, K = 16, 64, 4608
    x = (rng.normal(0, 0.5, (M, K))).astype(F32)
    W = (rng.normal(0, 0.02, (N, K))).astype(F32)
    p = L.Dev(ddr_bytes=1 << 26)
    xq, s = p.quant(p.const(x))
    qw = quantize_weight(W.astype(np.float64), per_channel=True)
    s_off = p.put(qw.scale)
    blocks = []
    for c in range(0, K, K // 2):
        lin = L.QLin(p.put(np.ascontiguousarray(qw.q[:, c:c + K // 2]), "i1"), s_off, None, N, K // 2)
        y = p.mat(M, N)
        p.gemm_rc(xq.colv(c, K // 2), s, lin, y)
        blocks.append(y)
    acc = p.mat(M, N)
    p.elt(C.ELT_ADD, blocks[0], blocks[1], acc)
    ddr, q, n = p.build()
    m = Machine(bytearray(ddr))
    assert m.run_queue(q, n).err_code == 0
    got = np.frombuffer(m.read(p.base + acc.off, 4 * M * N), "<f4").reshape(M, N)
    qt = np.frombuffer(m.read(p.base + xq.off, M * K), np.int8).reshape(M, K)
    sr = np.frombuffer(m.read(p.base + s, 4 * M), "<f4")
    want = ((qt * sr[:, None]) @ qw.q.T) * qw.scale
    assert np.abs(got - want).max() <= 1e-5 * np.abs(want).max()


# ---------------------------------------------------------------------- the noncausal row mask
@pytest.mark.parametrize("n,nk", [(1, 16), (15, 16), (16, 16), (17, 32), (19, 32), (32, 32)])
def test_noncausal_mask_is_zero_then_neg_inf(n, nk):
    cfg = _cfg(layers=1)
    w = Q.random_weights(cfg, seed=1)
    low = _lower(cfg, w, 32)
    mv = low._nc_mask(n, nk)
    assert mv.cols == nk and mv.off % 16 == 0, "the ELT row mask must be 16-byte aligned"
    row = np.frombuffer(bytes(low.p.ddr[low.p.base + mv.off:low.p.base + mv.off + 4 * nk]), "<f4")
    assert (row[:n] == 0).all() and np.isneginf(row[n:]).all()


def test_noncausal_fa_masks_padded_columns():
    """The FA block adds the mask to the scores and then softmaxes without `start`."""
    cfg = _cfg(layers=1)
    w = Q.random_weights(cfg, seed=2)
    low = _lower(cfg, w, 20)
    low.chunk(0, 6)                                       # nk = 16: ten padded columns
    ops = [C.decode(r) for r in low.p.descs]
    gemms = [d for d in ops if d["OPCODE"] == C.OP_GEMM and (d["CTRL"] & 7) == C.QM_ROWCOL]
    assert gemms, "the layer should emit GEMM-RC descriptors"
    elt = [d for d in ops if d["OPCODE"] == C.OP_ELT and d["HDR_RSV"] & 3 == C.BM_ROW]
    assert elt, "no row-masked score add"
    row = [d for d in ops if d["OPCODE"] == C.OP_ROW]
    softmax = [d for d in row if d["CTRL"] == C.ROW_SOFTMAX]
    assert softmax and all(d["K"] == 0 for d in softmax), "the noncausal softmax keeps every column"
    causal = [d for d in row if d["CTRL"] == C.ROW_SOFTMAX and d["K"] != 0]
    assert not causal, "a causal softmax would let the later rows see the padded columns"


# ---------------------------------------------------------------------- the splice
def test_chunk_body_prefix_assembles_to_the_direct_pass():
    """body(P) + each LA layer's T-token recurrence prefix == a direct chunk(0, P), byte for byte."""
    cfg = _cfg()
    w = Q.random_weights(cfg, seed=7)
    T = 24
    low = _lower(cfg, w, T)
    a = len(low.p.descs)
    low.chunk(0, T)
    rec = [b"".join(low.p.descs[ra:rb]) for ra, rb in low.last_rec_spans]
    del low.p.descs[a:]
    per = 6 * low.nv
    assert all(len(b) // 64 == per * T for b in rec)
    for P in (1, 5, 16, 17, T):
        body, splits = low.chunk_body(P)
        assert len(splits) == len(rec)
        got, prev = bytearray(), 0
        for li, sp in enumerate(splits):
            got += body[64 * prev:64 * sp]
            got += rec[li][:64 * per * P]
            prev = sp
        got += body[64 * prev:]
        a = len(low.p.descs)
        low.chunk(0, P)
        assert bytes(got) == b"".join(low.p.descs[a:]), f"P={P}"
        del low.p.descs[a:]


def test_noncausal_softmax_over_the_prompt_only():
    """The exact FA sequence: mask add, then a softmax that keeps every column. Tight (kernel level):
    columns [n, nk) must weigh exactly zero, whatever the padded rows hold."""
    cfg = _cfg(layers=1)
    w = Q.random_weights(cfg, seed=4)
    low = _lower(cfg, w, 32)
    p = low.p
    rng = np.random.default_rng(0)
    for n, nk in ((6, 16), (16, 16), (19, 32), (32, 32)):
        p.descs.clear()                                     # one small program per case
        p.queue_off, p.top = None, low.end
        scores = rng.normal(0, 4, (n, nk)).astype(F32)
        scores[:, n:] = rng.normal(0, 4, (n, nk - n)).astype(F32)   # stale padded columns, finite
        sc0 = p.const(scores)
        sc, pr = p.mat(n, nk), p.mat(n, nk)
        one = p.const(np.ones(1, F32))
        p.elt(C.ELT_MUL, sc0, one, sc, bmode=C.BM_SCALAR)           # copy the scores
        p.elt(C.ELT_ADD, sc, low._nc_mask(n, nk), sc, bmode=C.BM_ROW)
        p.rowop(sc, C.ROW_SOFTMAX, pr)
        ddr, q, cnt = p.build()
        m = Machine(bytearray(ddr), gemv_only=True)
        st = m.run_queue(q, cnt)
        assert st.done and st.err_code == 0, st
        got = np.stack([np.frombuffer(m.read(p.base + pr.off + r * pr.ld, 4 * nk), "<f4") for r in range(n)])
        z = np.exp(scores[:, :n] - scores[:, :n].max(axis=1, keepdims=True))
        want = z / z.sum(axis=1, keepdims=True)
        assert (got[:, n:] == 0).all(), "padded columns must not contribute"
        assert np.abs(got[:, :n] - want).max() < 1e-6


# ---------------------------------------------------------------------- against the reference
@pytest.mark.parametrize("types,tol", [(["linear_attention"], 1e-3), (["full_attention"], 1e-3),
                                       ((["linear_attention"] * 3 + ["full_attention"]) * 4, 2e-2)])
@pytest.mark.parametrize("P", [1, 11, 16, 19])
def test_noncausal_matches_the_w8a8_reference(types, tol, P):
    """Against the transformers reference at W8A8. The tolerance is loose on purpose: the two sides
    share `numerics.quant_rows`, but a 1-ulp difference in a norm or an exp can push one activation
    across an int8 rounding boundary, which moves a single output element by one quantization step
    (measured: up to 3e-4 in one layer, a few 1e-3 after four). The board runs these very
    descriptors, so board == golden stays bit-exact."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    cfg = _cfg_types(types)
    w = Q.random_weights(cfg, seed=42)
    T = 24
    low = _lower(cfg, w, T)
    x = Q.random_inputs(cfg, P, seed=100 + P)
    ref = Q.run_reference(cfg, w, x, [P], fake_quant=True, head=False, noncausal=True)
    low.input(x, 0)
    low.chunk(0, P)
    got = _golden(low, x, P)
    rel = np.abs(got - ref.final[0]).max() / np.abs(ref.final[0]).max()
    assert rel < tol, rel


def test_the_table_written_after_the_build_is_the_override():
    """A prompt with image tokens on the board has no descriptors of its own: the host writes its
    M-RoPE rows over the exported table's first P rows. That has to be the same pass as handing the
    table to the lowering (`chunk(..., rope=...)`, the path checked against the reference) -- so an
    exported program can serve any prompt's positions."""
    cfg = _cfg_types(["full_attention", "linear_attention"])
    w = Q.random_weights(cfg, seed=5)
    T = 12
    x = Q.random_inputs(cfg, T, seed=7)
    pos = np.array([[0, 1, 2, 3, 3, 3, 3, 4, 4, 4, 5, 6],
                    [0, 1, 2, 3, 3, 4, 4, 3, 3, 4, 5, 6],
                    [0, 1, 2, 3, 4, 3, 4, 3, 4, 3, 5, 6]])
    tab = Q.mrope_table(cfg, pos)
    over = _lower(cfg, w, T)
    over.input(x, 0)
    over.chunk(0, T, rope=tab)
    want = _golden(over, x, T)
    gen = _lower(cfg, w, T)                              # built with the plain table ...
    gen.input(x, 0)
    gen.chunk(0, T)
    ddr, q, n = gen.p.build()
    off, rot = gen.rope_tab.off, tab.shape[1]
    assert gen.rope_tab.ld == 4 * rot, (gen.rope_tab.ld, rot)
    ddr = bytearray(ddr)
    ddr[off:off + 4 * T * rot] = np.ascontiguousarray(tab, np.float32).tobytes()
    m = Machine(ddr, gemv_only=True)                      # ... and the rows written afterwards
    st = m.run_queue(q, n)
    assert st.done and st.err_code == 0, st
    np.testing.assert_array_equal(gen.final_of(m.ddr, T), want)
    assert not np.array_equal(want, _golden(gen, x, T))   # the plain table really reads differently


def test_mrope_table_is_the_plain_table_for_a_text_prompt():
    """A text prompt's M-RoPE has all three axes equal, so the table equals the plain one: the same
    descriptors, byte for byte, with and without the override."""
    cfg = _cfg_types(["linear_attention", "full_attention"])
    w = Q.random_weights(cfg, seed=11)
    T = 12
    x = Q.random_inputs(cfg, T, seed=3)
    plain = _lower(cfg, w, T)
    plain.input(x, 0)
    plain.chunk(0, T)
    mrope = _lower(cfg, w, T)
    mrope.input(x, 0)
    mrope.chunk(0, T, rope=Q.mrope_table(cfg, np.arange(T)))
    assert np.array_equal(_golden(plain, x, T), _golden(mrope, x, T))
    tab = Q.mrope_table(cfg, np.arange(T))
    rot = tab.shape[1]
    assert tab.shape == (T, int(cfg.head_dim * cfg.rope_parameters["partial_rotary_factor"]))
    pos = np.arange(T, dtype=np.float64)[:, None]
    inv = 1.0 / float(cfg.rope_parameters["rope_theta"]) ** (np.arange(0, rot, 2) / rot)
    np.testing.assert_allclose(tab[:, :rot // 2], np.cos(pos * inv[None, :]), rtol=0, atol=1e-6)
    np.testing.assert_allclose(tab[:, rot // 2:], np.sin(pos * inv[None, :]), rtol=0, atol=1e-6)


def test_mrope_positions_follow_the_official_rotary():
    """The interleaved 3-axis layout against `Qwen3_5RotaryEmbedding`: H takes frequencies 1, 4, 7,
    ... and W takes 2, 5, 8, ..., the rest is temporal (11 + 11 + 10 of the 32 pairs at rot = 64)."""
    torch = pytest.importorskip("torch")
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
    cfg = _cfg_types(["full_attention"])
    T = 6
    pids = np.array([[0, 1, 2, 3, 4, 5], [0, 1, 2, 2, 3, 3], [0, 0, 1, 1, 2, 2]])
    tab = Q.mrope_table(cfg, pids)
    rot = tab.shape[1]
    cos, sin = Qwen3_5TextRotaryEmbedding(config=cfg)(
        torch.zeros(1, T, cfg.hidden_size), torch.as_tensor(pids)[:, None, :])
    assert cos.shape == sin.shape == (1, T, rot), cos.shape      # duplicated halves: [f, f]
    np.testing.assert_allclose(tab[:, :rot // 2], cos[0][:, :rot // 2].numpy(), rtol=0, atol=1e-5)
    np.testing.assert_allclose(tab[:, rot // 2:], sin[0][:, :rot // 2].numpy(), rtol=0, atol=1e-5)
    # ... and the axes really differ from a plain table (so the test above is not vacuous)
    assert not np.allclose(tab, Q.mrope_table(cfg, np.arange(T)), atol=1e-3)


def test_the_runtime_writes_the_rows_the_lowering_reads():
    """The board's runtime (`deploy/kv260/sw/vlx_decide.py`, also imported by the host tools) builds a
    prompt with one image run per frame, the stream's M-RoPE positions for it and that prompt's rotary
    rows; those have to be the tars_mini numbers the lowering was checked against, bit for bit."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy/kv260/sw"))
    import vlx_decide as V
    cfg = _cfg_types(["full_attention"])
    rot = int(cfg.head_dim * cfg.rope_parameters["partial_rotary_factor"])
    manifest = {"rope_rot": rot, "rope_theta": cfg.rope_parameters["rope_theta"],
                "mrope_section": list(cfg.rope_parameters["mrope_section"]), "image_merge": 2}
    ids = [7] * 5 + [99] * 49 + [7] * 3 + [99] * 49 + [7] * 2
    n, grid = [49, 49], [(14, 14), (14, 14)]
    pos = V.mm_positions(ids, n, 99, grid, 2)
    np.testing.assert_array_equal(
        pos, Q.mm_positions([("text", 5), ("image", (1, 14, 14)), ("text", 3),
                             ("image", (1, 14, 14)), ("text", 2)]))
    np.testing.assert_array_equal(V.mrope_rows(manifest, pos), Q.mrope_table(cfg, pos))
    # the 2B export's own table, restored: a text prompt after an image prompt reads the export again


def test_the_runtime_expands_one_image_token_per_frame():
    """`prepare(n_visual=...)` is the processor's `replace_image_token` on ids: one `<|image_pad|>` per
    image in the template becomes that frame's 49 tokens, after `<|vision_start|>`, and the option rows
    stay where they were (they follow the images)."""
    ckpt = Path.home() / "models" / "VLX-Decide-1.0-2B"
    if not (ckpt / "tokenizer.json").is_file():
        pytest.skip("no VLX-Decide-1.0-2B checkpoint")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy/kv260/sw"))
    import vlx_decide as V
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=False)
    m1, m2 = "⁣SYS⁣", "⁣USR⁣"
    t3 = tk.apply_chat_template([{"role": "system", "content": m1}, {"role": "user", "content": m2}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
    sys_pre, rest = t3.split(m1)
    user_mid, asuf = rest.split(m2)
    manifest = {"answer_codes": [c for c in "ABCDE"], "sys_prefix": sys_pre, "user_mid": user_mid,
                "assistant_suffix": asuf}
    fast = V.load_tokenizer(ckpt)
    q = {"type": "choice", "instructions": "Which frame is the best highlight?",
         "criteria": {"A": "frame 1", "B": "frame 2", "C": "frame 3"}}
    plain, last_plain, _ = V.prepare(fast, manifest, {"clip": "x.mp4"}, q)
    ids, last, text = V.prepare(fast, manifest, {"clip": "x.mp4"}, q, n_visual=[49, 49, 49])
    pad, start, end = (V.image_token_id(fast), tk.convert_tokens_to_ids("<|vision_start|>"),
                       tk.convert_tokens_to_ids("<|vision_end|>"))
    assert len(ids) == len(plain) + 3 * 51, (len(ids), len(plain))   # 51 tokens per image
    runs = [i for i, t in enumerate(ids) if t == pad]
    assert len(runs) == 147
    assert runs[48] == runs[0] + 48                                # one contiguous run per frame
    assert ids[runs[0] - 1] == start and ids[runs[48] + 1] == end    # wrapped
    assert ids[runs[49] - 1] == start                               # the next frame's run follows
    assert last == [i + 153 for i in last_plain]                    # the options moved, in step
    assert ids[-8:] == plain[-8:]                                   # ... and are untouched
    """A prompt whose image tokens carry their own (t, h, w) through the lowering's rotary override:
    the golden model's final rows against the transformers reference given the same position ids,
    and clearly closer to it than the same program run with the plain table."""
    pytest.importorskip("torch")
    cfg = _cfg_types(["linear_attention", "full_attention"], intermediate_size=512)
    w = Q.random_weights(cfg, seed=7)
    P = 8
    x = Q.random_inputs(cfg, P, seed=21)
    pids = np.array([[0, 1, 2, 3, 3, 3, 3, 4],           # temporal: four image tokens
                     [0, 1, 2, 20, 20, 21, 21, 22],      # height
                     [0, 1, 2, 40, 41, 40, 41, 42]])     # width
    ref = Q.run_reference(cfg, w, x, [P], fake_quant=True, head=False, noncausal=True,
                          position_ids=pids).final[0]
    scale = np.abs(ref).max()

    def run(rope):
        low = _lower(cfg, w, P)
        low.input(x, 0)
        low.chunk(0, P, rope=rope)
        return _golden(low, x, P)

    right = np.abs(run(Q.mrope_table(cfg, pids)) - ref).max() / scale
    plain = np.abs(run(Q.mrope_table(cfg, np.arange(P))) - ref).max() / scale
    assert right < 1e-3, right
    assert plain > 1e-3 and right < 0.3 * plain, (right, plain)


def test_hidden_rows_read_back():
    cfg = _cfg()
    w = Q.random_weights(cfg, seed=5)
    P = 12
    low = _lower(cfg, w, 16)
    x = Q.random_inputs(cfg, P, seed=9)
    low.input(x, 0)
    low.chunk(0, P)
    ddr, q, n = low.p.build()
    m = Machine(bytearray(ddr), gemv_only=True)
    assert m.run_queue(q, n).err_code == 0
    y = low.final_of(m.ddr, P)
    h_last, h_opts = low.hidden_for_options(m.ddr, P, [0, 3, -1])
    assert np.array_equal(h_last, y[P - 1])
    assert np.array_equal(h_opts[0], y[0]) and np.array_equal(h_opts[1], y[3])
    assert (h_opts[2] == 0).all(), "a missing option position reads as a zero row"


# ---------------------------------------------------------------------- on the RTL
def _both(ddr: bytes, q: int, n: int, stall: int = 0, lat: int = 2):
    """The board's array shape (R=8, C=2, VG=1, no array: GEMV only) on the RTL and the golden model
    from the same image: the same end status and every DDR byte."""
    from tars_mini import rtlsim
    g = Machine(bytearray(ddr), gemv_only=True)
    st = g.run_queue(q, n)
    assert st.done and st.err_code == 0, st
    r = rtlsim.run_core(bytes(ddr), q, n, R=8, C=2, stall=stall, lat=lat, max_cycles=500_000_000,
                        params={"VG": 1, "NB": 4, "OT": 64})
    assert (r.done, r.err_code, r.op_idx) == (st.done, st.err_code, st.op_idx), \
        f"rtl {(r.done, r.err_code, r.op_idx)} golden {(st.done, st.err_code, st.op_idx)}"
    if r.ddr != g.ddr:
        a, b = np.frombuffer(bytes(r.ddr), np.uint8), np.frombuffer(bytes(g.ddr), np.uint8)
        d = np.nonzero(a != b)[0]
        raise AssertionError(f"{len(d)} DDR bytes differ; first at {d[0]:#x}")
    return st, r


@pytest.mark.skipif(not rtlsim.have_verilator(), reason="needs Verilator")
@pytest.mark.parametrize("P", [5, 24])
def test_noncausal_pass_on_the_rtl(P):
    """One noncausal pass (the DeltaNet recurrence, the row mask, the mask-free softmax, the K-split
    down projection) on the verilated core in the board's shape: the RTL writes exactly the golden
    model's bytes, from the recurrence states to the final-norm rows."""
    cfg = _cfg()                                        # 4 layers LA LA LA FA, I = 4608
    w = Q.random_weights(cfg, seed=42)
    T = 24
    low = _lower(cfg, w, T)
    low.input(Q.random_inputs(cfg, T, seed=100 + P), 0)
    low.chunk(0, P)
    ddr, q, n = low.p.build()
    st, r = _both(ddr, q, n)
    assert r.cycles > 0


CKPT_2B = Path.home() / "models" / "VLX-Decide-1.0-2B"
SLOW = os.environ.get("TM_SLOW_RTL") == "1"


@pytest.mark.skipif(not rtlsim.have_verilator() or not CKPT_2B.exists() or not SLOW,
                   reason="needs Verilator, the 4.5 GB checkpoint and TM_SLOW_RTL=1 (hours)")
def test_the_real_2b_noncausal_pass_on_the_rtl(tmp_path):
    """The real 2B backbone for a 16-token prompt on the verilated core, on the image the board would
    run: every DDR byte equals the golden model's (the same descriptors, so the board is bit-exact to
    the golden model too). TM_VLX_LAYERS=4 runs the checkpoint's first four layers instead of all 24:
    the verilated core manages ~76 k cycles/s here and four layers at P = 16 take 300 M cycles (66 min),
    so all 24 would take ~1.8 G cycles (~6.6 h); four layers cover the same ops at the same widths
    (K split included)."""
    from tars_mini import rtlsim
    n_layers = int(os.environ.get("TM_VLX_LAYERS", "24"))
    cfg = Q.make_config(Q.CFG_2B, Q.LAYERS_08B[:n_layers], vocab=Q.VOCAB_08B)
    w = Q.load_weights(CKPT_2B, cfg, embed=True)
    P = T = 16
    low = L.QwenLowering(cfg, w, max_tokens=T, ddr_bytes=2 << 30, head=False, queue_cap=1 << 18,
                         scratch_bytes=L.min_scratch_bytes(cfg, T, noncausal=True),
                         keep_layers=False, noncausal=True)
    ids = np.arange(1000, 1000 + P)
    low.input(w["embed_tokens.weight"][ids], 0)
    low.chunk(0, P)
    ddr, q, n = low.p.build()
    img_bytes = bytes(ddr[:q + 64 * n])               # the image up to the queue, not the whole space
    del low, ddr, w                                   # (the golden and the simulator need the room)
    img, out = tmp_path / "img.bin", tmp_path / "out.bin"
    img.write_bytes(img_bytes)
    golden = Machine(bytearray(img_bytes), gemv_only=True)
    st = golden.run_queue(q, n)
    assert st.done and st.err_code == 0, st
    r = rtlsim.run_core(img, q, n, R=8, C=2, params={"VG": 1, "NB": 4, "OT": 64}, stall=0, lat=2,
                        max_cycles=4_000_000_000, out_path=out, log_path=tmp_path / "sim.log")
    assert (r.done, r.err_code, r.op_idx) == (st.done, st.err_code, st.op_idx)
    got = np.memmap(out, np.uint8, "r")
    want = np.frombuffer(bytes(golden.ddr), np.uint8)
    step = 1 << 24
    for i in range(0, want.size, step):
        assert np.array_equal(got[i:i + step], want[i:i + step]), f"DDR differs at {i:#x}"
    del got


# ---------------------------------------------------------------------- the vision tower

def _tower_image(size: int, seed: int = 5):
    """A normalized (0.5 / 0.5) image with structure: smooth gradients plus noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    base = (np.sin(xx / 3.0) + np.cos(yy / 5.0))[:, :, None] / 2.0 + rng.normal(0, 0.3, (size, size, 3))
    return np.ascontiguousarray(base.transpose(2, 0, 1), np.float32)


@pytest.mark.skipif(not CKPT_2B.exists(), reason="needs the VLX-Decide checkpoint")
def test_the_2b_tower_serves_a_256_image_in_64_tokens():
    """The tower's own config: 24 blocks x 1024, 16 heads x 64, MLP 4096, a 2x2 merger to 2048 — and
    a 256x256 image is one 16x16 grid, i.e. 256 patches and 64 visual tokens, in one program."""
    from tars_mini import qwen_vit as V
    cfg, w = V.vision_config(str(CKPT_2B)), V.load_vision(str(CKPT_2B))
    assert (cfg.depth, cfg.hidden_size, cfg.intermediate_size) == (24, 1024, 4096)
    assert (cfg.out_hidden_size, V.head_dim(cfg), cfg.spatial_merge_size) == (2048, 64, 2)
    px, grid = V.patchify(_tower_image(256), cfg)
    assert grid.tolist() == [[1, 16, 16]] and len(px) == 256
    low = V.VisionLowering(cfg, w, patches_max=len(px), ddr_bytes=1 << 29)
    assert (low.K, low.m_fc1.k, low.m_fc2.n) == (1536, 4096, 2048)
    assert len(px) // low.ms2 == 64                       # visual tokens the text side receives
    assert low.end < (1 << 29) and low.scratch_end < (1 << 28), (low.end, low.scratch_end)


@pytest.mark.skipif(not CKPT_2B.exists(), reason="needs the VLX-Decide checkpoint")
def test_the_2b_tower_matches_the_w8a8_reference():
    """Its visual tokens on a 64x64 image (16 patches, 4 tokens) against the transformers tower with
    every linear emulated as W8A8: the first block, then the merged tokens, and it has to track the
    fp32 tower as closely as the W8A8 emulation itself does (the tolerance floor is the emulation's
    own sensitivity: 12 quantized blocks at 1024 wide turn a 1e-7 input change into ~7 % of the
    tokens)."""
    from tars_mini import qwen_vit as V
    cfg, w = V.vision_config(str(CKPT_2B)), V.load_vision(str(CKPT_2B))
    px, grid = V.patchify(_tower_image(64), cfg)
    pos, rope = V.position_embeddings(cfg, w, grid), V.rope_table(cfg, grid)
    ref = V.run_reference(cfg, w, px, grid, fake_quant=True, blocks=True)
    fp32 = V.run_reference(cfg, w, px, grid)
    px2 = (px + np.random.default_rng(0).normal(0, 1e-7, px.shape).astype(np.float32)).astype(np.float32)
    floor = np.abs(V.run_reference(cfg, w, px2, grid, fake_quant=True)["merged"] - ref["merged"]).max()
    low = V.VisionLowering(cfg, w, patches_max=len(px), ddr_bytes=1 << 29)
    got = low.run(px, pos, rope)
    assert got.shape == ref["merged"].shape == (4, 2048)
    first = low.run(px, pos, rope, blocks=1)
    assert np.abs(first - ref["blocks"][0]).max() <= 5e-3 * np.abs(ref["blocks"][0]).max()
    scale = np.abs(ref["merged"]).max()
    assert np.abs(got - ref["merged"]).max() <= 4 * floor + 1e-3 * scale
    rms = lambda a: float(np.sqrt((np.asarray(a) ** 2).mean()))
    assert rms(got - ref["merged"]) <= 1.5 * rms(ref["merged"] - fp32["merged"])


# ---------------------------------------------------------------------- the scratch bound

@pytest.mark.parametrize("big", [False, True])
@pytest.mark.parametrize("T", [1, 16, 32, 128])
def test_scratch_bound_covers_the_peak(big, T):
    cfg = Q.make_config(Q.CFG_08B if big else dict(Q.CFG_SMALL, intermediate_size=4608),
                        Q.LAYERS_08B[:4], vocab=Q.VOCAB_08B)
    w = Q.random_weights(cfg, seed=1)
    for noncausal in (False, True):
        if noncausal and T > 128:
            continue
        low = L.QwenLowering(cfg, w, max_tokens=T, ddr_bytes=1 << 30, head=False, keep_layers=False,
                             scratch_bytes=L.min_scratch_bytes(cfg, T, noncausal=noncausal),
                             noncausal=noncausal)
        low.chunk(0, T)
        assert low.scratch_high <= low.scratch_end - low.scratch0
