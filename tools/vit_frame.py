"""Turn video frames into what the KV260's vision tower reads (PC side).

    # one program, every frame: export the tower once, then a blob per frame
    python3 tools/prep_vision_kv260.py --ckpt ~/models/VLX-Decide-1.0-2B --patches-max 196 \\
        --ddr-mib 512 --out deploy/kv260/data_vit2b
    python3 tools/vit_frame.py --ckpt ~/models/VLX-Decide-1.0-2B --meta deploy/kv260/data_vit2b \\
        --raw frames.raw --size 224 --out build/frames          # frames.raw: fps=1, scale=224:224

`frames.raw` is ffmpeg's raw RGB stream, one 224x224 frame every `--size * --size * 3` bytes, so the
candidate frames are picked by offset:

    ffmpeg -i clip.mp4 -vf "fps=1,scale=224:224:force_original_aspect_ratio=increase,crop=224:224" \
           -f rawvideo -pix_fmt rgb24 frames.raw

ffmpeg does the resize (fast, whole clip at once); a frame the edit keeps at another size can be cut
from the original at that moment instead. Each frame becomes

    <out>/000.blob     patches || position rows || rotary rows || score mask || score bias
    <out>/000.npy      the golden model's visual tokens (with --golden; slow, for verification)

The blob is exactly the five regions `meta.json` lists under `host` — the board copies it into DDR at
those offsets and runs the queue the program already holds. `--image` takes a picture file instead
and bicubic-resizes it the way `Qwen2VLImageProcessorFast` does (a flat 224x224 resize of a video
frame is what `ffmpeg -vf scale` gives, which is cheaper and what the live path uses).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tars_mini import qwen_vit as V  # noqa: E402

def pos_embed_only(ckpt: Path) -> dict[str, np.ndarray]:
    """Just the tower's learned position table (~9 MB): the live path needs nothing else from the
    checkpoint, so it starts in a fraction of `load_vision`'s time (the tower is stored bf16)."""
    from safetensors import safe_open
    for f in sorted(Path(ckpt).glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as st:
            for key in ("model.visual.pos_embed.weight", "visual.pos_embed.weight"):
                if key in st.keys():
                    return {"pos_embed.weight": st.get_tensor(key).float().numpy().astype(np.float32)}
    raise SystemExit(f"no pos_embed.weight in {ckpt}")


def frame_rows(cfg, pos_tab: dict, img: np.ndarray, patches: int) -> dict[str, np.ndarray]:
    """One normalized [3, S, S] image as the five regions the program expects."""
    px, grid = V.patchify(img, cfg)
    if len(px) != patches:
        raise SystemExit(f"the frame gives {len(px)} patches, the program holds {patches}: "
                         f"{img.shape[1]}x{img.shape[2]} must be {patches} blocks of "
                         f"{cfg.patch_size * cfg.spatial_merge_size}")
    pos = V.position_embeddings(cfg, pos_tab, grid)
    rope = V.rope_table(cfg, grid)
    n = len(px)
    npad = -(-n // 16) * 16
    on, ng = np.zeros(npad, V.F32), np.zeros(npad, V.F32)
    on[:n], ng[n:] = 1.0, V.MASK_NEG
    return dict(patches=np.ascontiguousarray(px, V.F32), pos=pos, rope=rope, mask=on, mbias=ng)


def normalized(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB [S, S, 3] as the tower reads it: [3, S, S], (x/255 - 0.5) / 0.5."""
    x = np.asarray(rgb, np.float32).transpose(2, 0, 1)
    return np.ascontiguousarray((x / 255.0 - 0.5) / 0.5, V.F32)


def resize_bicubic(img: np.ndarray, size: int) -> np.ndarray:
    """[3, H, W] -> [3, size, size] with torch's bicubic + antialias (the processor's resize)."""
    import torch
    x = torch.from_numpy(np.asarray(img, np.float32))[None]
    y = torch.nn.functional.interpolate(x, size=(size, size), mode="bicubic", align_corners=False,
                                        antialias=True)
    return np.ascontiguousarray(y[0].numpy(), V.F32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(Path.home() / "models" / "VLX-Decide-1.0-2B"))
    ap.add_argument("--meta", required=True, help="the export's directory (meta.json)")
    ap.add_argument("--raw", default=None, help="ffmpeg raw RGB stream (rgb24)")
    ap.add_argument("--image", default=None, help="one picture file (bicubic-resized)")
    ap.add_argument("--size", type=int, default=224, help="raw frame side")
    ap.add_argument("--frames", default="all", help="raw only: 'all' or 0,3,7 (frame indices)")
    ap.add_argument("--offset", type=int, default=0, help="raw only: first frame index in the stream")
    ap.add_argument("--out", required=True)
    ap.add_argument("--golden", action="store_true", help="also run the golden model (slow)")
    args = ap.parse_args()
    if (args.raw is None) == (args.image is None):
        ap.error("give --raw or --image")

    m = json.loads((Path(args.meta) / "meta.json").read_text())
    regions, patches = m["host"], int(m["patches"])
    cfg = V.vision_config(args.ckpt)
    pos_tab = pos_embed_only(Path(args.ckpt))
    outd = Path(args.out)
    outd.mkdir(parents=True, exist_ok=True)

    frames: list[tuple[int, np.ndarray]] = []
    if args.raw is not None:
        side, per = args.size, args.size * args.size * 3
        data = np.fromfile(args.raw, np.uint8)
        total = data.size // per
        want = list(range(total)) if args.frames == "all" else [int(x) for x in args.frames.split(",")]
        for i in want:
            if i >= total:
                raise SystemExit(f"the stream holds {total} frames, asked for {i}")
            frames.append((i, normalized(data[i * per:(i + 1) * per].reshape(side, side, 3))))
    else:
        from PIL import Image
        im = Image.open(args.image).convert("RGB")
        frames.append((args.offset, resize_bicubic(normalized(np.asarray(im, np.uint8)), args.size)))

    gold = None
    if args.golden:
        w = V.load_vision(args.ckpt)
        gold = V.VisionLowering(cfg, w, patches_max=patches, ddr_bytes=int(m["ddr_bytes"]))
    order = list(regions)                      # the board slices the blob in this same order
    for i, img in frames:
        rows = frame_rows(cfg, pos_tab, img, patches)
        blob = b"".join(np.ascontiguousarray(rows[k], "<f4").tobytes() for k in order)
        assert len(blob) == sum(int(regions[k]["bytes"]) for k in order)
        (outd / f"{i:04d}.blob").write_bytes(blob)
        line = f"{outd / f'{i:04d}.blob'}: {len(blob)} B"
        if gold is not None:
            tok = gold.run(rows["patches"], rows["pos"], rows["rope"])
            np.save(outd / f"{i:04d}.npy", tok)
            line += f", golden tokens {tok.shape}"
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
