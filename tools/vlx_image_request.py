"""An image request for VLX-Decide-1.0-2B: N frames of a clip as options of one choice question.

The board's text pass takes a prompt whose image runs hold the vision tower's 49 tokens each and whose
rotary rows are the stream's M-RoPE values. This tool is the host half: it builds the prompt and the
golden answer (the W8A8 contract model, the numpy reference the lowering is checked against) and
compares the board's answer with it.

    # the tower's tokens per frame (on the board), then the golden answer for the request
    python tools/vlx_image_request.py --request /tmp/clip.json --frames tok0.npy,tok1.npy,tok2.npy \\
        --out /tmp/clip_golden
    # on the board
    cd /home/ubuntu/tars && sudo python3 sw/vlx_decide.py --backend fpga decide --json clip.json \\
        --frames tok0.npy,tok1.npy,tok2.npy
    # compare
    python tools/vlx_image_request.py --request /tmp/clip.json --frames ... --check /tmp/board.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy/kv260/sw"))

import numpy as np  # noqa: E402

import vlx_decide as V  # noqa: E402


def setup(ckpt: Path, data: Path):
    """The tokenizer, the readout and the manifest an image request reads (as tools/vlx_accuracy.py)."""
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=False)
    m1, m2 = "⁣SYS⁣", "⁣USR⁣"
    t3 = tk.apply_chat_template([{"role": "system", "content": m1}, {"role": "user", "content": m2}],
                                tokenize=False, add_generation_prompt=True, enable_thinking=False)
    sys_pre, rest = t3.split(m1)
    user_mid, asuf = rest.split(m2)
    sys.path.insert(0, str(ROOT / "tools"))
    import export_kv260 as E
    codes, _ = E.answer_codes(tk)
    m = json.loads((data / "manifest.json").read_text())
    manifest = {"answer_codes": codes, "sys_prefix": sys_pre, "user_mid": user_mid,
                "assistant_suffix": asuf, **{k: m[k] for k in
                                             ("rope_rot", "rope_theta", "mrope_section", "image_merge")
                                             if m.get(k) is not None}}
    return V.load_tokenizer(ckpt), V.load_readout(data), manifest


def build(frames, request, tok, manifest, grids=None):
    """``(ids, last, pos, q, text)``: the prompt with one image run per frame, its M-RoPE positions
    and the validated question -- the same calls the board makes."""
    state, question = request.get("state"), request["question"]
    q = V.normalize_question(question)
    frames = [np.asarray(f, np.float32) for f in frames]
    n = [f.shape[0] for f in frames]
    merge = int(manifest.get("image_merge") or 2)
    grids = list(grids) if grids else [V.default_grid(k, merge) for k in n]
    ids, last, text = V.prepare(tok, manifest, state, q, n_visual=n)
    pos = V.mm_positions(ids, n, V.image_token_id(tok), grids, merge)
    return ids, last, pos, q, text


def golden(ckpt: Path, data: Path, frames, request, grids=None, fake_quant: bool = True):
    """The reference answer for an image request and everything the board's logits are checked with."""
    from tars_mini import qwen_ref as Q
    tok, readout, manifest = setup(ckpt, data)
    frames = [np.asarray(f, np.float32) for f in frames]
    ids, last, pos, q, text = build(frames, request, tok, manifest, grids)
    cfg = Q.make_config(Q.CFG_2B, Q.LAYERS_08B, vocab=Q.VOCAB_08B)
    w = Q.load_weights(ckpt, cfg, embed=True)
    x = np.asarray(w["embed_tokens.weight"][np.asarray(ids)], np.float32)
    pick = [t for t, token in enumerate(ids) if token == V.image_token_id(tok)]
    rows = np.concatenate(frames)                         # one block per image, in prompt order
    assert len(pick) == len(rows), (len(pick), len(rows))
    x[np.asarray(pick)] = rows                            # the tower's rows over the image tokens
    t0 = time.time()
    out = Q.run_reference(cfg, w, x, [len(ids)], fake_quant=fake_quant, head=False, noncausal=True,
                          position_ids=pos)
    final = out.final[0]
    answer, r = V.decide(readout, q, final, last)
    del w
    return dict(answer=answer, logits={k: [float(v) for v in r[k]] for k in ("code", "pointer", "total")},
                prompt_len=len(ids), positions=int(pos.max()) + 1, last=list(last),
                frames=[f.shape[0] for f in frames],
                grid=[list(g) for g in (grids or [V.default_grid(f.shape[0]) for f in frames])],
                text=text, seconds=round(time.time() - t0, 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", default=str(Path.home() / "models" / "VLX-Decide-1.0-2B"))
    ap.add_argument("--data", default=str(ROOT / "deploy/kv260/data_vlx2b"))
    ap.add_argument("--request", required=True, help="{state, question} in the official format")
    ap.add_argument("--frames", default=None, help="comma-separated vision-token .npy files")
    ap.add_argument("--grid", default=None, help="comma-separated hhxww (default: square frames)")
    ap.add_argument("--out", default=None, help="write the golden answer here (golden.json)")
    ap.add_argument("--check", default=None, help="the board's answer.json to compare")
    ap.add_argument("--gap", type=float, default=0.6,
                    help="how far the board's logits may sit from the reference's (default 0.6: the "
                         "int8 pass and the fp32 reference differ by up to 0.44 on text prompts)")
    args = ap.parse_args(argv)
    request = json.loads(Path(args.request).read_text())
    frames = [np.load(p) for p in args.frames.split(",")] if args.frames else []
    grids = ([tuple(int(x) for x in g.lower().split("x")) for g in args.grid.split(",")]
             if args.grid else None)
    if args.check is None and not frames:
        print("--frames is required for the golden run")
        return 2
    if args.check is None:
        got = golden(Path(args.ckpt), Path(args.data), frames, request, grids)
        print(json.dumps({k: v for k, v in got.items() if k != "text"}, indent=1))
        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            (out / "golden.json").write_text(json.dumps(got, indent=1))
        return 0
    want = json.loads((Path(args.out) / "golden.json").read_text()) if args.out else None
    board = json.loads(Path(args.check).read_text())
    board = board.get("answer", board)
    if want is None:
        print("--check needs --out (the golden run)")
        return 2
    d = np.asarray(board["logits"]["total"], np.float64) - np.asarray(want["logits"]["total"], np.float64)
    gap = float(np.abs(d).max())
    a, b = board, want["answer"]
    if a["type"] != b["type"]:
        same = False
    elif a["type"] == "choice":
        same = a["choice"] == b["choice"]
    elif a["type"] == "noul":
        same = (a["noul"] >= 0.5) == (b["noul"] >= 0.5)
    else:
        same = abs(a["score"] - b["score"]) <= 0.05
    print(f"prompt {want['prompt_len']} tokens, {len(want['frames'])} frame(s), "
          f"positions {want['positions']}")
    print(f"logits max |d| {gap:.2e} (the int8 pass and the fp32 reference differ by up to 0.4 on "
          f"text prompts too), decision {'identical' if same else 'DIFFER'} -> "
          f"{a['type']} {a.get('choice') or a.get('noul') or a.get('score')}")
    return 0 if same and gap <= args.gap else 1


if __name__ == "__main__":
    raise SystemExit(main())
