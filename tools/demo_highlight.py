"""The whole video-highlight request on one PC: frames -> visual tokens -> decision, no board.

Every stage is the code the board runs, only on the machine's own cores: the vision tower is the
same descriptor program (`tars_mini.qwen_vit.VisionLowering`, what the KV260's core executes bit for
bit), the text pass is either the FP32+int8 reference (fast) or the golden descriptor model
(`--exact`, the same numbers the board prints). Nothing here needs a bitstream, hugepages or root.

    python tools/demo_highlight.py                       # a synthetic clip, 3 candidate frames
    python tools/demo_highlight.py --clip clip.mp4 --fps 2 --frames 0,6,12
    python tools/demo_highlight.py --exact                # the descriptor model, ~20 min

With no `--raw`/`--clip` the demo draws its own 12-frame stream (a bright spot moving across a
gradient), so it runs anywhere; `--clip` needs ffmpeg (raw rgb24, `fps=1,scale=224:224` with a crop,
which is what the live path feeds the tower).

It reads the two exports the board runs, so make them once (they land in git-ignored directories):

    python tools/prep_vision_kv260.py --ckpt ~/models/VLX-Decide-1.0-2B --patches-max 196 \\
        --ddr-mib 512 --out deploy/kv260/data_vit2b                      # 338 MiB tower
    python tools/export_kv260.py --ckpt ~/models/VLX-Decide-1.0-2B --noncausal --T 320 \\
        --out deploy/kv260/data_vlx2b                                    # 1457 MiB text image
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy/kv260/sw"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

SIDE = 224


def synthetic_clip(path: Path, n: int = 12, side: int = SIDE) -> Path:
    """A raw rgb24 stream: a bright disk crosses a gradient, one 224x224 frame per second."""
    yy, xx = np.mgrid[0:side, 0:side].astype(np.float32) / (side - 1)
    frame = np.empty((n, side, side, 3), np.uint8)
    for i in range(n):
        img = np.stack([0.25 + 0.5 * xx, 0.25 + 0.5 * yy, 0.35 + 0.3 * (1.0 - xx)], -1)
        cx, cy = 0.15 + 0.6 * i / max(n - 1, 1), 0.5
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        img += np.clip(1.4 - 18.0 * r, 0.0, 1.0)[..., None] * np.array([1.0, 0.85, 0.6], np.float32)
        frame[i] = np.clip(img, 0.0, 1.0) * 255.0
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.tofile(path)
    return path


def from_clip(clip: Path, raw: Path, fps: int) -> Path:
    """ffmpeg: fps frames out of the clip at 224x224 (scale up, then crop), raw rgb24."""
    cmd = ["ffmpeg", "-y", "-i", str(clip), "-vf",
           f"fps={fps},scale={SIDE}:{SIDE}:force_original_aspect_ratio=increase,crop={SIDE}:{SIDE}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", str(raw)]
    raw.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True)
    return raw


def request_for(indices, fps: int, clip: str = "demo_clip.raw") -> dict:
    """The official request: the clip in the state, one option per candidate frame."""
    keys = [chr(ord("A") + k) for k in range(len(indices))]
    return {
        "state": {"clip": clip, "duration": f"{len(indices) / fps:.1f} seconds",
                  "candidates": len(indices)},
        "question": {
            "type": "choice",
            "instructions": "Which frame is the best highlight for the clip?",
            "criteria": {k: f"the frame at {i / fps:.1f} seconds" for k, i in zip(keys, indices)},
        },
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(ROOT / "deploy/kv260/data_vlx2b"),
                    help="the text export (manifest.json, embed_bf16.bin, readout.npz, queues_*)")
    ap.add_argument("--meta", default=str(ROOT / "deploy/kv260/data_vit2b"),
                    help="the vision tower's export (program.bin, meta.json)")
    ap.add_argument("--ckpt", default=str(Path.home() / "models" / "VLX-Decide-1.0-2B"))
    ap.add_argument("--work", default=str(ROOT / "build/demo_highlight"))
    ap.add_argument("--clip", default=None, help="a video file (needs ffmpeg)")
    ap.add_argument("--raw", default=None, help="an existing raw rgb24 stream")
    ap.add_argument("--fps", type=int, default=1, help="frames per second taken from --clip")
    ap.add_argument("--frames", default=None, help="frame indices, e.g. 1,4,7 (default: 3 spread out)")
    ap.add_argument("--side", type=int, default=SIDE, help="raw frame side (default 224)")
    ap.add_argument("--exact", action="store_true",
                    help="run the text pass on the golden descriptor model (what the board prints)")
    args = ap.parse_args(argv)
    for flag, path, need in (("--data", Path(args.data), "manifest.json"),
                             ("--meta", Path(args.meta), "meta.json")):
        if not (path / need).is_file():
            print(f"{flag} {path} has no {need}: export it first (see this file's docstring)")
            return 2
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    print(f"== 1. the clip -> {SIDE}x{SIDE} rgb24 frames")
    if args.raw:
        raw = Path(args.raw)
    elif args.clip:
        raw = from_clip(Path(args.clip), work / "frames.raw", args.fps)
    else:
        raw = synthetic_clip(work / "demo_clip.raw")
        print("   (no --clip/--raw: drew a 12-frame synthetic clip, a bright spot crossing a gradient)")
    total = raw.stat().st_size // (args.side * args.side * 3)
    idx = ([int(x) for x in args.frames.split(",")] if args.frames
           else [int(round(x)) for x in np.linspace(1, total - 2, 3)] if total >= 4 else
           list(range(min(3, total))))
    print(f"   {raw}: {total} frames of {args.side}x{args.side}; candidates {idx}")

    print("== 2. the vision tower (the same descriptor program the board runs) -> 49 tokens a frame")
    t = time.time()
    subprocess.run([sys.executable, str(ROOT / "tools/vit_frame.py"), "--ckpt", args.ckpt,
                    "--meta", args.meta, "--raw", str(raw), "--size", str(args.side),
                    "--frames", ",".join(str(i) for i in idx), "--out", str(work / "frames"),
                    "--golden"], check=True)
    tokens = [np.load(work / "frames" / f"{i:04d}.npy") for i in idx]
    print(f"   {len(tokens)} frames in {time.time() - t:.1f} s ({tokens[0].shape} each)")

    req = request_for(idx, args.fps, Path(args.clip).name if args.clip else raw.name)
    (work / "request.json").write_text(json.dumps(req, indent=1))
    print(f"== 3. the request: {len(idx)} options ({', '.join(req['question']['criteria'].values())})")

    grids = [(args.side // 16, args.side // 16)] * len(idx)      # 224 -> 14x14 patches, 7x7 tokens
    print("== 4. the text pass" + (" on the golden descriptor model" if args.exact else
                                   " on the FP32+int8 reference"))
    t = time.time()
    if args.exact:
        import tars_board as B                                   # the PC's golden model
        import vlx_decide as V
        dev = B.Golden(mem=B.manifest_mem(args.data))
        model = V.Vlx(dev, args.data)
        ans = model.ask_images(req["state"], req["question"], tokens, grids)
        rows = {"prompt_len": ans["prompt_tokens"], "positions": ans["positions"],
                "logits": ans["logits"], "answer": ans, "seconds": ans["seconds"]}
    else:
        import vlx_image_request as W
        rows = W.golden(Path(args.ckpt), Path(args.data), tokens, req, grids)
    secs = rows.get("seconds", round(time.time() - t, 1))

    a = rows["answer"]
    print(f"   {rows['prompt_len']} tokens, {rows['positions']} positions in {secs} s "
          f"(the KV260 core: 33.4 s)")
    print("== the answer")
    keys = list(req["question"]["criteria"])
    logits = rows["logits"]["total"]
    order = np.argsort(logits)[::-1]
    for k in order:
        print(f"   {keys[k]}: {req['question']['criteria'][keys[k]]:<28} logit {logits[k]:+.4f}")
    print(f"   decoder decides: {a.get('choice') or a.get('noul') or a.get('score')} "
          f"({a['type']})")
    (work / "answer.json").write_text(json.dumps({"request": req, "answer": a,
                                                  "logits": rows["logits"]}, indent=1))
    print(f"== done in {time.time() - t_all:.0f} s; artefacts in {work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
