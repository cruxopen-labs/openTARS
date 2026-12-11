"""Export Qwen3.5-0.8B, Qwen3-0.6B, Gemma 3 1B, Gemma 4 E2B or VLX-Decide-1.0-2B (the checkpoint's
config.json model_type picks it) for the KV260 board runtime (deploy/kv260/sw/tars_board.py).

    python3 tools/export_kv260.py --ckpt ~/models/Qwen3.5-0.8B [--T 256] [--out deploy/kv260/data]
    python3 tools/export_kv260.py --ckpt ~/models/Qwen3-0.6B --out deploy/kv260/data_qwen3
    python3 tools/export_kv260.py --ckpt ~/models/gemma-3-1b-it --out deploy/kv260/data_gemma3  # T <= 512 (its window)
    python3 tools/export_kv260.py --ckpt ~/models/gemma-4-E2B-it --out deploy/kv260/data_gemma4 # T <= 512 (its window)
    python3 tools/export_kv260.py --ckpt ~/models/gemma-4-E2B-it --wbits 4 --out deploy/kv260/data_gemma4_w4
    python3 tools/export_kv260.py --mtp --out deploy/kv260/data_mtp  # Qwen3.5 with its MTP head: speculative decoding
    python3 tools/export_kv260.py --ckpt ~/models/VLX-Decide-1.0-2B --noncausal --T 128 \
        --out deploy/kv260/data_vlx2b     # one noncausal pass per prompt, no LM head
    python3 tools/export_kv260.py --out deploy/kv260/data --check-only      # redo the golden check
    python3 tools/export_kv260.py --chunks-only    # add the prefill chunk queues to an export

Writes into --out:
  image.bin        the DDR image from address 0: the zeroed states, the queue region, scratch, the
                   quantized weights (the core's address space is mapped onto 2 MB hugepages)
  embed_bf16.bin   the embedding table [vocab, H] as bf16 (the checkpoint's own values: exact; Gemma's
                   input embedding is a row times the manifest's embed_scale, in fp32)
  ple_bf16.bin     Gemma 4 only: per-layer token embedding table [vocab, L * ple_dim] as bf16,
                   read via mmap on the host and scaled by ple_scale
  queues.bin       one descriptor queue per token position t (t0 = t, one token), back to back
  queues_c<n>.bin  prefill: one queue per chunk of n tokens at t0 (a multiple of ALIGN): the weights
                   are read once for n tokens; bit-identical to n one-token steps (the same
                   operations on each row, the states the same)
  queues_s_*.bin   with --mtp: v2p0 / v2p1 verify two tokens at t on either DeltaNet state copy, m1 / m2
                   MTP rows with the draft head, mp1 / mp4 MTP rows of a prompt (no head), swap the state copy
  queues_rec.bin   with --noncausal: per LA layer the DeltaNet recurrence table of one T-token prompt
  queues_p.bin     with --noncausal: per prompt length P, the body (everything else) that the runtime
                   splices the recurrence prefixes into
  manifest.json    addresses and sizes the runtime needs, the queue index, tokenizer settings
  tokenizer.json   (and the chat template's prefix / suffix in the manifest)
  expected.json    the golden model run through the same runtime (tars_board.Qwen on the Golden
                   backend), token by token: each step's argmax and the SHA-256 of its logits.
                   The board must reproduce these bits exactly. With --noncausal: three sample
                   questions as deploy/kv260/sw/vlx_decide.py answers them, with the SHA-256 of their
                   final-norm rows and the readout, for `vlx_decide.py selftest`.
  selftest/        small random programs (the RTL regression's generator) with the golden
                   model's results, for a quick check of the hardware path
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy" / "kv260" / "sw"))

DDR = 1 << 30
HPAGE = 2 << 20
CHUNKS, ALIGN = (8, 4), 4            # prefill chunk sizes (the runtime uses those <= the GEMV rows: 4 from bitstream 3.0, 8 before); chunks start at multiples of ALIGN
CHECKS = [dict(name="plain", text="The capital of France is", chat=False, new=8),
          dict(name="chat", text="Write one sentence about the Great Wall.", chat=True, new=12)]


def model_config(ckpt):
    """The lowering's config for a checkpoint: Qwen3, Gemma 3 1B, Gemma 4 E2B or Qwen3.5."""
    from tars_mini import qwen_ref as Q
    mt = json.loads((Path(ckpt) / "config.json").read_text()).get("model_type", "")
    if mt == "qwen3":
        return Q.make_config(Q.CFG_Q3_06B, vocab=Q.VOCAB_Q3_06B)
    if mt in ("gemma3_text", "gemma3"):
        cfg = Q.make_config(Q.CFG_G3_1B, Q.LAYERS_G3_1B, vocab=Q.VOCAB_G3_1B)
        from transformers import AutoConfig
        have = AutoConfig.from_pretrained(ckpt)
        have = getattr(have, "text_config", have)
        keys = ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim",
                "query_pre_attn_scalar", "rms_norm_eps", "vocab_size", "layer_types", "hidden_activation",
                "attn_logit_softcapping", "final_logit_softcapping", "rope_parameters")
        diff = {k: (getattr(have, k, None), getattr(cfg, k)) for k in keys if getattr(have, k, None) != getattr(cfg, k)}
        if diff:
            raise ValueError(f"{ckpt}: not the Gemma 3 1B this export supports: {diff}")
        return cfg
    if mt == "vlx_decide":
        cfg = Q.make_config(Q.CFG_2B, Q.LAYERS_08B, vocab=Q.VOCAB_08B)
        have = json.loads((Path(ckpt) / "config.json").read_text()).get("text_config", {})
        keys = ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim",
                "rms_norm_eps", "layer_types", "linear_conv_kernel_dim", "linear_key_head_dim",
                "linear_value_head_dim", "linear_num_key_heads", "linear_num_value_heads",
                "attn_output_gate", "tie_word_embeddings", "rope_parameters")
        norm = lambda v: tuple(v) if isinstance(v, list) else v
        diff = {k: (norm(have.get(k)), norm(getattr(cfg, k, None))) for k in keys
                if norm(have.get(k)) != norm(getattr(cfg, k, None))}
        if diff:
            raise ValueError(f"{ckpt}: not the VLX-Decide-1.0-2B text backbone this export supports: {diff}")
        return cfg
    if mt in ("gemma4_text", "gemma4"):
        cfg = Q.make_config(Q.CFG_G4_E2B, Q.LAYERS_G4_E2B, vocab=Q.VOCAB_G4_E2B)
        from transformers import AutoConfig
        have = AutoConfig.from_pretrained(ckpt)
        have = getattr(have, "text_config", have)
        keys = ("hidden_size", "intermediate_size", "num_attention_heads", "rms_norm_eps", "vocab_size",
                "layer_types", "hidden_activation", "sliding_window", "hidden_size_per_layer_input",
                "vocab_size_per_layer_input", "num_kv_shared_layers", "use_double_wide_mlp",
                "final_logit_softcapping", "rope_parameters")
        diff = {k: (getattr(have, k, None), getattr(cfg, k)) for k in keys if getattr(have, k, None) != getattr(cfg, k)}
        hds = ([p.head_dim for p in have.per_layer_config], [p.head_dim for p in cfg.per_layer_config])
        nkvs = ([p.num_key_value_heads for p in have.per_layer_config],
                [p.num_key_value_heads for p in cfg.per_layer_config])
        if hds[0] != hds[1]:
            diff["per_layer_head_dim"] = hds
        if nkvs[0] != nkvs[1]:
            diff["per_layer_num_key_value_heads"] = nkvs
        if diff:
            raise ValueError(f"{ckpt}: not the Gemma 4 E2B this export supports: {diff}")
        return cfg
    return Q.make_config(Q.CFG_08B, Q.LAYERS_08B, vocab=Q.VOCAB_08B)


def _share_or_write_ple(ckpt, cfg, out: Path, share_from: str | None) -> tuple[int, int]:
    """Stream embed_tokens_per_layer.weight [vocab, L * ple_dim] to ple_bf16.bin without holding an
    8.75 GiB fp32 copy in RAM, or link an existing ple_bf16.bin from --share-from."""
    from safetensors import safe_open
    import torch
    from tars_mini import qwen_ref as Q
    want = (cfg.vocab_size_per_layer_input, cfg.num_hidden_layers * cfg.hidden_size_per_layer_input)
    dst = out / "ple_bf16.bin"
    if share_from:
        src = Path(share_from) / "ple_bf16.bin"
        if src.exists() and src.stat().st_size == 2 * want[0] * want[1]:
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            try:
                os.link(src, dst)
            except OSError:
                dst.symlink_to(src.resolve())
            return want
    prefixes = (Q.CKPT_PREFIX, Q.CKPT_PREFIX_Q3)
    for f in sorted(Path(ckpt).glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as st:
            for k in st.keys():
                if not any(k == pre + "embed_tokens_per_layer.weight" for pre in prefixes):
                    continue
                sl = st.get_slice(k)
                shape = tuple(sl.get_shape())
                if shape != want:
                    raise ValueError(f"{k}: shape {shape}, expected {want}")
                with open(dst, "wb") as fp:
                    for r in range(0, shape[0], 8192):
                        blk = sl[r:min(shape[0], r + 8192)]
                        if blk.dtype == torch.bfloat16:
                            arr = blk.view(torch.uint16).numpy()
                        else:
                            bits = np.ascontiguousarray(blk.to(torch.float32).numpy()).view(np.uint32)
                            assert not (bits & 0xFFFF).any(), "ple embedding is not bf16-exact"
                            arr = (bits >> 16).astype(np.uint16)
                        fp.write(arr.tobytes())
                return want
    raise ValueError(f"{ckpt}: missing embed_tokens_per_layer.weight")


def answer_codes(tok, limit: int = 255) -> tuple[list[str], list[int]]:
    """The first 255 codes (A..Z, AA..) that stay one token right after the assistant prefix, the way
    vlx_decide/compat/core_format.py picks them: the option is written as a bare token there."""
    import itertools
    import string
    prefix = tok.apply_chat_template([{"role": "user", "content": "Choose an option."}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    prefix_ids = tok.encode(prefix, add_special_tokens=False)
    codes, ids = [], []
    candidates = list(string.ascii_uppercase) + ["".join(p)
                                                 for p in itertools.product(string.ascii_uppercase, repeat=2)]
    for code in candidates:
        enc = tok.encode(code, add_special_tokens=False)
        if len(enc) != 1 or enc[0] in ids:
            continue
        if tok.encode(prefix + code, add_special_tokens=False) != prefix_ids + enc:
            continue
        codes.append(code)
        ids.append(int(enc[0]))
        if len(codes) == limit:
            return codes, ids
    raise ValueError(f"tokenizer provides {len(codes)} distinct single-token answer codes, {limit} needed")


def write_readout(ckpt, out: Path) -> dict:
    """VLX-Decide's readout as readout.npz (FP32, numpy on the host/board) and the decision config's
    constants: code logits are ``h_last @ readout.T / temperature``, and the pointer adds
    ``gate * <W_q h_last, W_k e_j> / sqrt(256)`` with e_j the last option token's hidden state."""
    from safetensors.numpy import load_file
    dec = json.loads((Path(ckpt) / "decision_config.json").read_text())
    ro = load_file(str(Path(ckpt) / "readout.safetensors"))["weight"].astype(np.float32)
    pt = load_file(str(Path(ckpt) / "pointer.safetensors"))
    np.savez(out / "readout.npz", readout=ro,
             pointer_query=pt["query.weight"].astype(np.float32),
             pointer_key=pt["key.weight"].astype(np.float32),
             pointer_gate=pt["gate"].astype(np.float32),
             temperature=np.float32(dec.get("temperature", 1.0)))
    return dec


def export(args) -> None:
    from tars_mini import llm as L
    from tars_mini import qwen_ref as Q
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    cfg = model_config(args.ckpt)
    g4 = Q.is_gemma4(cfg)
    w = Q.load_weights(args.ckpt, cfg, embed=True, ple_embed=False)
    if args.mtp:
        w.update(Q.load_mtp(args.ckpt))
    emb = np.ascontiguousarray(w["embed_tokens.weight"], np.float32)
    emb_dst = out / "embed_bf16.bin"
    if args.share_from and (Path(args.share_from) / "embed_bf16.bin").exists():
        src = Path(args.share_from) / "embed_bf16.bin"
        if src.stat().st_size == 2 * emb.size:
            if emb_dst.exists() or emb_dst.is_symlink():
                emb_dst.unlink()
            try:
                os.link(src, emb_dst)
            except OSError:
                emb_dst.symlink_to(src.resolve())
        else:
            args.share_from = None
    if not (args.share_from and emb_dst.exists()):
        bits = emb.view(np.uint32)
        assert not (bits & 0xFFFF).any(), "the embedding is not bf16-exact"
        (bits >> 16).astype(np.uint16).tofile(emb_dst)
    print(f"embedding {emb.shape} ({time.time() - t:.0f} s)", flush=True)
    if g4:
        ple_shape = _share_or_write_ple(args.ckpt, cfg, out, args.share_from)
        print(f"ple embedding {ple_shape} ({time.time() - t:.0f} s)", flush=True)
    nc = args.noncausal                                 # one noncausal pass over the whole prompt
    cap_bytes = (3 << 30) if (g4 or nc) else DDR        # VLX-Decide-2B: ~1.4 GiB of int8 weights
    keep_layers = not g4 and not nc
    scratch_bytes = L.min_scratch_bytes(cfg, args.T, noncausal=True) if nc \
        else ((16 << 20) if g4 else (1 << 22))
    low = L.QwenLowering(cfg, w, max_tokens=args.T, ddr_bytes=cap_bytes, head=not nc,
                         queue_cap=(nc and (6 * cfg.linear_num_value_heads
                                            * sum(t == "linear_attention" for t in cfg.layer_types)
                                            * args.T + 8192)) or 16384,
                         scratch_bytes=scratch_bytes, verify_rows=2 if args.mtp else 1, mtp=args.mtp,
                         state_dtype=args.state_dtype, keep_layers=keep_layers, wbits=args.wbits,
                         noncausal=nc)
    del w
    assert low.p.base == 0
    img = bytes(low.p.ddr[:low.end])
    pad = (-len(img)) % (1 << 20)
    image_bytes = len(img) + pad
    mem_bytes = max(DDR, ((image_bytes + HPAGE - 1) // HPAGE) * HPAGE)
    (out / "image.bin").write_bytes(img + bytes(pad))
    print(f"image {len(img) / 2**20:.0f} MiB, mem_bytes {mem_bytes >> 20} MiB ({time.time() - t:.0f} s)", flush=True)
    index, off = [], 0
    if not nc:
        with open(out / "queues.bin", "wb") as f:
            for t0 in range(args.T):
                a = len(low.p.descs)
                low.chunk(t0, 1)
                b = len(low.p.descs)
                assert b - a <= low.queue_cap
                f.write(b"".join(low.p.descs[a:b]))
                index.append([off, b - a])
                off += 64 * (b - a)
                del low.p.descs[a:b]
        print(f"queues: {args.T} positions, {off / 2**20:.1f} MiB ({time.time() - t:.0f} s)", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.ckpt, trust_remote_code=False)
    mark = "⁣MSG⁣"
    tmpl = tok.apply_chat_template([{"role": "user", "content": mark}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split(mark)
    bos = []
    if tok.bos_token and pre.startswith(tok.bos_token):      # Gemma: <bos> once, at position 0
        pre, bos = pre[len(tok.bos_token):], [int(tok.bos_token_id)]
    assert bos or not (low.gemma or low.gemma4), "Gemma's chat template starts with <bos>"
    turn_end = "<turn|>\n" if low.gemma4 else ("<end_of_turn>\n" if low.gemma else "<|im_end|>\n")
    gen = json.loads((Path(args.ckpt) / "generation_config.json").read_text()) \
        if (Path(args.ckpt) / "generation_config.json").exists() else {}
    eos = gen.get("eos_token_id", [])
    vocab = tok.get_vocab()
    eos = sorted({*(eos if isinstance(eos, list) else [eos]),
                  *(vocab[s] for s in ("<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<turn|>", "<eos>")
                    if s in vocab)} - {None})
    for fn in ("tokenizer.json", "tokenizer_config.json"):
        if (Path(args.ckpt) / fn).exists():
            shutil.copy(Path(args.ckpt) / fn, out / fn)
    nc_meta = {}
    if nc:                                                    # VLX-Decide: a system turn and the answer codes
        m1, m2 = "⁣SYS⁣", "⁣USR⁣"
        t3 = tok.apply_chat_template([{"role": "system", "content": m1}, {"role": "user", "content": m2}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
        sys_pre, rest = t3.split(m1)
        user_mid, asst_suf = rest.split(m2)
        codes, code_ids = answer_codes(tok)
        nc_meta = dict(sys_prefix=sys_pre, user_mid=user_mid, assistant_suffix=asst_suf,
                       answer_codes=codes, answer_ids=code_ids)
    la = not (low.q3 or low.gemma or low.gemma4)             # DeltaNet states: Qwen3.5 only
    min_fw = max(0x30500 if mem_bytes > DDR else 0, 0x30400 if args.state_dtype == "fp16" and la else 0,
                 0x00040001 if args.wbits == 4 else 0)   # bit 0: the W4A16 unit is present
    m = dict(model=Path(args.ckpt).resolve().name, max_tokens=args.T, hidden=low.H,
             vocab=int(emb.shape[0]) if nc else low.vocab,
             state_dtype=args.state_dtype if la else "fp32", wbits=args.wbits,
             min_firmware=min_fw,
             keep_layers=low.keep_layers,
             bos_ids=bos, turn_end=turn_end,
             embed_scale=float(L.input_embedding(cfg, np.ones((1, 1), np.float32))[0, 0])
             if (low.gemma or low.gemma4) else None,
             image_bytes=image_bytes, state_end=low.scratch_end, qbase=low.qbase,
             queue_cap=low.queue_cap, x0_off=low.x0.off, x0_ld=low.x0.ld,
             logits_off=low.logits.off if low.logits is not None else None,
             mem_bytes=mem_bytes, chat_prefix=pre, chat_suffix=post, eos_ids=[int(e) for e in eos],
             queue_index=index, head_blocks=[lin.n for lin in low.head_lins],
             noncausal=nc or None, y_off=low.y.off if nc else None, y_ld=low.y.ld if nc else None,
             # the rotary table the noncausal pass reads (row t = cos|sin of position t): a prompt
             # with image tokens overwrites rows [0, P) with its own M-RoPE values, no new descriptors
             rope_off=(low.rope_tab.off if getattr(low, "rope_tab", None) is not None else None),
             rope_ld=(low.rope_tab.ld if getattr(low, "rope_tab", None) is not None else None),
             rope_rot=(low.rot if getattr(low, "rope_tab", None) is not None else None),
             # what the host needs to write a prompt's own M-RoPE rows: the angles and the axis layout
             rope_theta=(float(cfg.rope_parameters["rope_theta"])
                         if getattr(low, "rope_tab", None) is not None else None),
             mrope_section=(list(cfg.rope_parameters.get("mrope_section") or [])
                            if getattr(low, "rope_tab", None) is not None else None),
             image_merge=int(getattr(cfg, "spatial_merge_size", 2)),
             **nc_meta)
    if nc:
        write_readout(args.ckpt, out)
    if low.ple_dim:
        m.update(ple_cols=len(low.types) * low.ple_dim,
                 ple_scale=float(L.ple_embedding(cfg, np.ones((1, 1), np.float32))[0, 0]),
                 ple0_off=low.ple0.off, ple0_ld=low.ple0.ld)
    (out / "manifest.json").write_text(json.dumps(m))
    print(f"manifest: {({k: v for k, v in m.items() if k != 'queue_index'})}", flush=True)
    if nc:
        export_noncausal(low, out, args.T)
        check_noncausal(low, out, args.T)
        del low                                       # the golden model's copy of the image needs the room
        vlx_selftest(out)
        return
    export_chunks(low, out, args.T)
    if args.mtp:
        export_spec(low, out, args.T)


def export_noncausal(low, out: Path, T: int) -> None:
    """A noncausal model (VLX-Decide) reads the prompt in one pass, so a queue depends only on the
    prompt length P (<= T). The per-token DeltaNet recurrence (6 * nv descriptors per token per LA
    layer) is address-identical for every P: one T-token table per LA layer (queues_rec.bin), and per
    P the body without it (queues_p.bin) plus the descriptor indices where each layer's table splices
    in (manifest prompts.plan: [P, byte offset, descriptor count, split_0 .. split_{L-1}]; rec holds
    [byte offset, descriptor count] per LA layer, so a layer's table is rec[offset : offset + 64 * 6 *
    nv * P])."""
    t = time.time()
    m = json.loads((out / "manifest.json").read_text())
    a = len(low.p.descs)
    low.chunk(0, T)                                  # the recurrence on: record the per-layer spans
    rec = [b"".join(low.p.descs[ra:rb]) for ra, rb in low.last_rec_spans]
    del low.p.descs[a:]
    per = 6 * low.nv
    assert all(len(b) // 64 == per * T for b in rec), "unexpected LA recurrence table size"
    off = 0
    with open(out / "queues_rec.bin", "wb") as f:
        m["rec"] = []
        for b in rec:
            f.write(b)
            m["rec"].append([off, len(b) // 64])
            off += len(b)
    print(f"recurrence: {len(rec)} LA layers, {off / 2**20:.1f} MiB ({time.time() - t:.0f} s)", flush=True)
    off, plan = 0, []
    with open(out / "queues_p.bin", "wb") as f:
        for P in range(1, T + 1):
            body, splits = low.chunk_body(P)
            assert len(splits) == len(rec)
            assert len(body) // 64 + per * len(rec) * P <= low.queue_cap, \
                f"P={P}: queue {len(body) // 64 + per * len(rec) * P} exceeds queue_cap {low.queue_cap}"
            f.write(body)
            plan.append([P, off, len(body) // 64, *splits])
            off += len(body)
    m["prompts"] = dict(rec_per_tok=per, plan=plan)
    (out / "manifest.json").write_text(json.dumps(m))
    print(f"prompts: {T} lengths, {off / 2**20:.1f} MiB ({time.time() - t:.0f} s)", flush=True)


def check_noncausal(low, out: Path, T: int) -> None:
    """Each P's assembled queue (body + the recurrence prefixes) must equal a direct single pass."""
    m = json.loads((out / "manifest.json").read_text())
    rec = (out / "queues_rec.bin").read_bytes()
    bodies = (out / "queues_p.bin").read_bytes()
    per = m["prompts"]["rec_per_tok"]
    for P, off, cnt, *splits in m["prompts"]["plan"]:
        body = bodies[off:off + 64 * cnt]
        got, prev = bytearray(), 0
        for li, sp in enumerate(splits):
            got += body[64 * prev:64 * sp]
            ro, _ = m["rec"][li]
            got += rec[ro:ro + 64 * per * P]
            prev = sp
        got += body[64 * prev:]
        a = len(low.p.descs)
        low.chunk(0, P)
        want = b"".join(low.p.descs[a:])
        del low.p.descs[a:]
        if bytes(got) != want:
            from tars_mini import contract as C
            n = min(len(got), len(want)) // 64
            what = f"lengths {len(got) // 64} vs {len(want) // 64}"
            for i in range(n):
                u, v = bytes(got[64 * i:64 * i + 64]), want[64 * i:64 * i + 64]
                if u != v:
                    du, dv = C.decode(u), C.decode(v)
                    what = "desc %d: %s" % (i, ", ".join(f"{k} {du[k]:#x} -> {dv[k]:#x}"
                                                         for k in du if du[k] != dv[k]))
                    break
            raise AssertionError(f"P={P}: the assembled queue differs from a direct pass: {what}")
    print(f"noncausal: {T} prompt lengths assemble byte-identically", flush=True)


def vlx_selftest(out: Path) -> None:
    """The golden model's run of three sample questions, written to expected.json: the final-norm rows
    (a SHA-256) and the readout the board must reproduce byte for byte. The board's selftest replays
    this file through deploy/kv260/sw/vlx_decide.py, so it checks the queue assembly, the embeddings,
    the core and the readout of the shipped image in one go."""
    import tars_board as B
    import vlx_decide as V
    os.environ.setdefault("TM_GEMV_ONLY", "1")        # the board's core: no array
    dev = B.Golden(mem=B.manifest_mem(out))
    model = V.Vlx(dev, out, log=lambda *a, **k: None)
    cases = []
    for key, question in VLX_CHECKS["questions"].items():
        q = V.normalize_question(question)
        ids, last, _ = V.prepare(model.tok, model.m, VLX_CHECKS["state"], q.rendered)
        t = time.time()
        h, _ = model.rows(ids, last)
        answer, r = V.decide(model.readout, q, h, last)
        cases.append(dict(id=key, state=VLX_CHECKS["state"], question=question, prompt_len=len(ids),
                          option_last_pos=list(last),
                          descriptors=len(model.queue(len(ids))) // 64,
                          rows_sha256=hashlib.sha256(h[last].tobytes()
                                                     + h[-1].tobytes()).hexdigest(),
                          logits={k: [float(v) for v in r[k]] for k in ("code", "pointer", "total")},
                          answer=answer))
        print(f"  selftest {key}: {len(ids)} tokens, {answer['type']} "
              f"({time.time() - t:.0f} s on the golden model)", flush=True)
    (out / "expected.json").write_text(json.dumps({"questions": cases}, indent=1, ensure_ascii=False))
    print(f"expected.json: {len(cases)} questions", flush=True)


VLX_CHECKS = {
    "state": {"user_message": "I was charged twice for my April subscription.", "account_tier": "pro"},
    "questions": {
        "route": {"type": "choice", "instructions": "Select the right support queue.",
                  "criteria": {"billing": "Billing & refunds", "technical": "Technical support",
                               "sales": "Account upgrades"}},
        "urgent": {"type": "noul", "instructions": "Does this ticket require urgent escalation?"},
        "severity": {"type": "score", "instructions": "Rate the issue severity.",
                     "criteria": ["low", "medium", "high"]},
    },
}


def export_spec(low, out: Path, T: int) -> None:
    """The speculative queues, one per position (see the docstring); their index into the manifest
    (spec: {name: [[t, offset, count], ...]})."""
    t = time.time()
    m = json.loads((out / "manifest.json").read_text())
    kinds = dict(
        v2p0=(range(T - 1), lambda r: low.chunk(r, 2, all_rows=True, parity=0, spec=True)),
        v2p1=(range(T - 1), lambda r: low.chunk(r, 2, all_rows=True, parity=1, spec=True)),
        m1=(range(T - 1), lambda r: low.mtp_chunk(r, 1)),
        m2=(range(T - 2), lambda r: low.mtp_chunk(r, 2)),
        mp1=(range(T - 1), lambda r: low.mtp_chunk(r, 1, head=False)),
        mp4=(range(0, T - 4, 4), lambda r: low.mtp_chunk(r, 4, head=False)),
        swap=(range(1), lambda r: low.swap_state()))
    m["spec"] = {}
    for name, (rows, emit) in kinds.items():
        index, off = [], 0
        with open(out / f"queues_s_{name}.bin", "wb") as f:
            for r in rows:
                a = len(low.p.descs)
                emit(r)
                b = len(low.p.descs)
                f.write(b"".join(low.p.descs[a:b]))
                index.append([r, off, b - a])
                off += 64 * (b - a)
                del low.p.descs[a:b]
        m["spec"][name] = index
        print(f"spec {name}: {len(index)} queues, {off / 2**20:.1f} MiB ({time.time() - t:.0f} s)", flush=True)
    (out / "manifest.json").write_text(json.dumps(m))


def export_chunks(low, out: Path, T: int, chunks=CHUNKS) -> None:
    """The prefill queues: for each chunk size n, one queue per t0 (a multiple of ALIGN, t0 + n <= T),
    into queues_c<n>.bin; their index into the manifest (chunks: {n: [[t0, offset, count], ...]})."""
    t = time.time()
    m = json.loads((out / "manifest.json").read_text())
    m["chunks"] = {}
    for n in chunks:
        index, off = [], 0
        with open(out / f"queues_c{n}.bin", "wb") as f:
            for t0 in range(0, T - n + 1, ALIGN):
                a = len(low.p.descs)
                low.chunk(t0, n)
                b = len(low.p.descs)
                f.write(b"".join(low.p.descs[a:b]))
                index.append([t0, off, b - a])
                off += 64 * (b - a)
                del low.p.descs[a:b]
        m["chunks"][str(n)] = index
        print(f"chunk {n}: {len(index)} queues, {off / 2**20:.1f} MiB ({time.time() - t:.0f} s)", flush=True)
    (out / "manifest.json").write_text(json.dumps(m))


def chunks_only(args) -> None:
    """Rebuild the lowering (the same layout: checked against image.bin) and add the chunk queues."""
    from tars_mini import llm as L
    from tars_mini import qwen_ref as Q
    out = Path(args.out)
    m = json.loads((out / "manifest.json").read_text())
    cfg = model_config(args.ckpt)
    g4 = Q.is_gemma4(cfg)
    nc = bool(m.get("noncausal"))
    w = Q.load_weights(args.ckpt, cfg, embed=True, ple_embed=False)
    low = L.QwenLowering(cfg, w, max_tokens=m["max_tokens"], ddr_bytes=int(m.get("mem_bytes", DDR)),
                         head=not nc, queue_cap=m["queue_cap"],
                         scratch_bytes=L.min_scratch_bytes(cfg, m["max_tokens"], noncausal=True) if nc
                         else ((16 << 20) if g4 else (1 << 22)),
                         state_dtype=m.get("state_dtype", "fp32"),
                         keep_layers=m.get("keep_layers", not g4), wbits=m.get("wbits", 8), noncausal=nc)
    del w
    img = bytes(low.p.ddr[:low.end])
    have = (out / "image.bin").read_bytes()[:len(img)]
    assert img == have and low.qbase == m["qbase"], "the lowering does not match image.bin: export again"
    print("lowering matches image.bin", flush=True)
    if nc:
        export_noncausal(low, out, m["max_tokens"])
        check_noncausal(low, out, m["max_tokens"])
        return
    export_chunks(low, out, m["max_tokens"])


def selftest(out: Path, n: int = 24) -> None:
    sys.path.insert(0, str(ROOT / "tests"))
    import test_rtl
    from test_rtl import QADDR, random_program
    from tars_mini.golden import Machine
    test_rtl.GEMV_ONLY = True                # the board's core has no systolic array: no conv in the queues
    d = out / "selftest"
    d.mkdir(parents=True, exist_ok=True)
    from tars_mini import contract as C
    cases, seed = [], 777000
    while len(cases) < n:
        ddr = random_program(seed)
        seed += 1
        g = Machine(bytearray(ddr), gemv_only=True)
        st = g.run_queue(QADDR, 8)
        if st.err_code == C.E_RANGE:          # the board's address space is >= 1 GB, not the image's size
            continue
        i = len(cases)
        (d / f"case{i}_in.bin").write_bytes(ddr)
        (d / f"case{i}_out.bin").write_bytes(bytes(g.ddr))
        cases.append(dict(name=f"case{i}", qaddr=QADDR, qlen=8, size=len(ddr), done=bool(st.done),
                          err=int(st.err_code), op=int(st.op_idx)))
    (d / "cases.json").write_text(json.dumps(cases, indent=1))
    print(f"selftest: {n} cases, {sum(c['err'] != 0 for c in cases)} with an injected error", flush=True)


def check(out: Path) -> None:
    import tars_board as B
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(out / "tokenizer.json"))
    dev = B.Golden(mem=B.manifest_mem(out))
    model = B.Qwen(dev, out, log=lambda *a, **k: None)
    res = []
    for c in CHECKS:
        model.new_conversation()
        ids = model.encode(tk, c["text"], chat=c["chat"])
        steps, t = [], time.time()
        cur = ids[0]
        gen = []
        for i in range(len(ids) + c["new"] - 1):
            lg = model.step(cur)
            steps.append(dict(pos=i, token=int(cur), argmax=int(np.argmax(lg)),
                              sha256=hashlib.sha256(lg.tobytes()).hexdigest()))
            if i + 1 < len(ids):
                cur = ids[i + 1]
            else:
                cur = int(np.argmax(lg))
                gen.append(cur)
            print(f"  {c['name']} step {i}: token {steps[-1]['token']} -> {steps[-1]['argmax']} "
                  f"({time.time() - t:.0f} s)", flush=True)
        res.append(dict(c, prompt_ids=ids, generated=gen, output=tk.decode(gen), steps=steps))
        print(f"{c['name']}: {c['text']!r} -> {tk.decode(gen)!r}", flush=True)
    (out / "expected.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(Path.home() / "models" / "Qwen3.5-0.8B"))
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--out", default=str(ROOT / "deploy" / "kv260" / "data"))
    ap.add_argument("--share-from", default=None,
                    help="hardlink/symlink embed_bf16.bin and ple_bf16.bin from an existing export directory")
    ap.add_argument("--wbits", type=int, choices=(8, 4), default=8,
                    help="linear weight bits: 8 = W8A8 (default), 4 = group-128 W4A16 (firmware v4.0)")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--vlx-selftest", action="store_true",
                    help="only write expected.json for a --noncausal export (re-runs the golden model)")
    ap.add_argument("--chunks-only", action="store_true")
    ap.add_argument("--mtp", action="store_true", help="Qwen3.5: the MTP head and the speculative queues")
    ap.add_argument("--noncausal", action="store_true",
                    help="VLX-Decide and the like: the prompt is one noncausal pass, no LM head; the "
                         "queues are per prompt length P (see export_noncausal)")
    ap.add_argument("--state-dtype", choices=("fp16", "fp32"), default="fp32",
                    help="DeltaNet S storage only; all arithmetic remains FP32. fp16 needs firmware v3.4, "
                         "changes outputs and measured slower on the KV260")
    args = ap.parse_args()
    out = Path(args.out)
    if args.vlx_selftest:
        vlx_selftest(out)
        return 0
    if args.chunks_only:
        chunks_only(args)
        return 0
    if not args.check_only:
        export(args)
        selftest(out)
    if args.noncausal:
        m = json.loads((out / "manifest.json").read_text())
        if m.get("noncausal"):
            return 0                     # check_noncausal ran inside chunks_only; the decode check does not apply
    check(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
