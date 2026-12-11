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


CKPT_2B = Path("<home>/models/VLX-Decide-1.0-2B")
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
