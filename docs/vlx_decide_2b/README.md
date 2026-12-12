# VLX-Decide-1.0-2B on the KV260 (results)

[VLX-Decide-1.0-2B](https://huggingface.co/omlab/VLX-Decide-1.0-2B) is a *decision* model: it reads a
JSON state and one question about it and answers with an option code, a yes/no probability or a score.
The backbone is Qwen3.5-2B (24 layers: 18 Gated DeltaNet + 6 gated full attention, H 2048, MLP 6144,
GQA 8/2 with head 256), its full attention is **noncausal**, and it has **no LM head** — a code
readout `[255, 2048]` scores the answer letters and a 256-wide pointer readout matches the last token
against each option's last token.

This directory holds the plan and status ([TODO.md](TODO.md)) and the measurements:

| File | What it is |
|---|---|
| [pipeline.md](pipeline.md) | the whole chain end to end (Chinese): the three execution bodies, the precision of each stage, where every shape comes from (196 = 14×14 patches, 1536 = 3 × 2 × 16 × 16, 49 = 7×7 after the 2×2 merger, 2048 = the backbone's width, the 2 MB blob, `P = P0 + 51N` tokens against `P − 42N` positions), the timings, and the commands |
| [step1_reference.json](step1_reference.json) | the official runtime on CPU (FP32 and bf16) for the three sample questions: prompt, ids, option last positions, code/pointer/combined logits, probabilities, answer |
| [step2_golden_readout.json](step2_golden_readout.json) | the same questions through the golden model (the descriptors the board runs), after the readout moved to the host |
| [step4_accuracy.json](step4_accuracy.json) | 240 questions: FP32 vs W8A8 (KL, agreement, ECE) plus the real golden model on the first 12 |

## What runs where

The prompt is one pass over all 24 layers (no decode, no KV cache beyond the pass); the host then does
the readout in numpy. On the board:

```
sudo ./run.sh vlx2b selftest                  # image (5 s) + the three sample questions, bit for bit
sudo ./run.sh vlx2b decide --json request.json  # a whole request: state + any number of questions
```

`tools/export_kv260.py --ckpt <ckpt> --noncausal --T 320 --out deploy/kv260/data_vlx2b` writes:
`image.bin` (1457 MiB, `mem_bytes` 1458 MiB), `queues_rec.bin` (one DeltaNet recurrence table per LA
layer, 33.8 MiB), `queues_p.bin` (one body per prompt length up to 320, 21.3 MiB), `readout.npz`
(code + pointer readout and the temperature) and `expected.json` (`--vlx-selftest`). The runtime splices
the P-token prefix of each table into the P body; all 320 lengths assemble byte-identically to a
direct single pass.

## Board results (2026-12-11, v4.0 bitstream, 100 MHz)

`selftest`: image loads in 5 s, every final-norm row of the three sample questions comes back bit for
bit, the readout logits agree within 5e-6 (host FP32 matmul rounding) and the answers are identical.

| Question | Prompt | Descriptors | Cycles | Time |
|---|---|---|---|---|
| score, 3 levels | 111 | 192k | 1.15 G | 11.6 s |
| noul | 113 | 196k | 1.18 G | 11.9 s |
| choice, 3 options | 122 | 212k | 1.27 G | 12.8 s |
| choice, 18 options | 241 | 444k | 2.56 G | 25.9 s |

The answers are the model's own: route `billing` at p 0.9974 (confidence 0.9817), P(urgent) 0.16745,
severity score 1.2124 — the golden model's numbers exactly.

## Accuracy of W8A8 against FP32

The benchmarks ship no data, so `tools/vlx_accuracy.py generate --n 240 --seed 20261211` builds a
seeded set from the official contract (104 choice questions with 2..20 options, 68 noul, 68 score with
3..5 levels, 122..273 tokens per prompt) and `evaluate` runs the FP32 reference, the W8A8 fake-quant
reference and the real golden model (first 12):

| | Questions | Same answer as FP32 | KL mean / max | Max logit gap |
|---|---|---|---|---|
| choice (6.8 options average) | 104 | 97.1% | 0.0091 / 0.093 | 1.31 |
| noul | 68 | 92.7% | 0.0086 / 0.054 | 0.79 |
| score (3..5 levels) | 68 | 97.1% | 0.0077 / 0.041 | 0.78 |
| all | 240 | **95.8%** | 0.0086 / 0.093 | 1.31 |

The numbers move with the answer: P(true) off by 0.040 on average, a score by 0.062 of its 0..10
scale (worst 0.33). ECE (max probability against keeping FP32's answer) is 0.14 / 0.15 / 0.39 — score
levels are confident near-ties. The golden model keeps the W8A8 reference's answer on all 12 replayed
questions and FP32's on 11.

## RTL

- small config, P = 5 and P = 24: the verilated core writes the golden model's bytes, all 7079
  descriptors of the P = 24 pass included (`test_noncausal_pass_on_the_rtl`, ~443 s).
- the real 2B's first four layers at P = 16 on the board's image: **every DDR byte equals the golden
  model's** (259 MB, 300 M cycles, 66 min of Verilator at ~76 k cycles/s;
  `TM_SLOW_RTL=1 TM_VLX_LAYERS=4 pytest -k real_2b`). All 24 layers would be ~1.8 G cycles (~6.6 h).
  The testbench drives a single core (16 MACs/cycle); the board's 4-row GEMV passes make it ~32x
  faster for the same work.

## Vision (host only)

The tower is the chat models' Qwen3.5 ViT with the 2B's numbers (24 blocks, 1024 wide, 16 heads x 64,
MLP 4096, 2x2 merger to 2048): a 256x256 image is one 16x16 grid, 256 patches and **64 visual tokens**
in a 344 MiB program of 2360 descriptors. Its tokens match the W8A8 emulation of the transformers
tower to the emulation's own sensitivity floor. On the board the 0.8B tower does the same 256 patches
in 289 M cycles; the 2B's ~82 G MACs are 3.4x that, so ~10 s.

M-RoPE for image tokens is `qwen_ref.mrope_table` (Qwen3.5's interleaved axis layout: H takes
frequencies 1, 4, 7, ... and W 2, 5, 8, ... of the 32 pairs at rot = 64) fed through
`QwenLowering.chunk(..., rope=table)`; checked against `Qwen3_5TextRotaryEmbedding` and end to end
against the reference. An image *request* on the board is not wired up: the export ships one prompt
body per length with text positions, so an image request needs its queue built on the board.

### The tower on the board (P1)

One program now serves every frame (`tools/prep_vision_kv260.py --patches-max 196`: 338 MiB, 2360
descriptors, the five per-frame regions listed in `meta.json` under `host`). `tools/vit_frame.py`
slices an ffmpeg raw stream (`fps=1,scale=224:224`) into one 2.06 MB blob per frame, and
`sw/vit_tower.py --blob` copies it into DDR at the exported offsets before the core starts:

| | size | result |
|---|---|---|
| tower program (2B, 196 patches = 49 tokens) | 338 MiB | loads into 338 MiB of hugepages |
| one frame's host rows | 2.06 MB | written in 5 regions |
| one frame on the core | 569 M cycles | **5.69 s**, tokens **identical to the golden model** (max \|diff\| 0) |

Two frames through the same loaded program both came back identical, so the per-frame cost is the
compute, not a reload. What is left for a whole highlight request is the text pass that consumes those
rows (see "Not done" below).

### An image request, end to end (P1)

A frame is an image in the prompt: `render(..., n_images)` writes one
`<|vision_start|><|image_pad|><|vision_end|>` run per frame where the chat template does (before the
user text), `prepare(..., n_visual=...)` expands each `<|image_pad|>` into that frame's 49 rows, and
`mm_positions` gives the stream the M-RoPE positions the backbone expects (`get_rope_index`: a frame's
tokens sit at `(pos, pos+i, pos+j)` of the merged grid, and the stream moves on by 7 for a 224x224
frame, not 49). The host then writes two things into the 1457 MiB image and the run uses no new
descriptors: those positions' rotary rows (`mrope_rows`, bit-equal to `mrope_table`) over the exported
table's first P rows, and the tower's rows over the `x0` rows of the image tokens.

| three frames of a clip, one choice | result |
|---|---|
| prompt | **307 tokens, 181 positions** (3 x 51 tokens, 3 x 7 positions) |
| on the core | **3.29 G cycles = 34.5 s**, answer **B**, logits 2.3648996 / 4.1938686 / 1.8057766 |
| the same run through the golden descriptor model on the PC | the **identical** logits |
| one clip in all | tower 3 x 5.69 s + 34.5 s = **51 s**, plus the image load (5 s warm, ~100 s cold) |

The int8 pass and the FP32+int8-emulation reference (`run_reference`) agree on the decision but not to
the last bit: the three selftest questions differ by up to 0.44 in logits and the image request by
0.32, i.e. the same spread, so the image path adds no deviation of its own. What *is* bit-exact is the
board against the golden descriptor model, and the M-RoPE positions and rows against the upstream
implementations. The step-by-step walkthrough — which machine does what at which precision, where each
shape comes from, the byte budget — is in [pipeline.md](pipeline.md) (Chinese).

### The whole thing on one PC (`tools/demo_highlight.py`)

No bitstream, no root: the tower is the same descriptor program (`VisionLowering`, i.e. what the core
executes) and the text pass is the reference, so the demo shows the pipeline end to end while it runs
in minutes rather than seconds.

    python tools/demo_highlight.py --data deploy/kv260/data_vlx2b --meta deploy/kv260/data_vit2b

Measured (2026-12-12, this machine, the demo's own 12-frame synthetic clip):

```
== 1. the clip -> 224x224 rgb24 frames        candidates [1, 6, 10]
== 2. the vision tower ...
   3 frames in 284.9 s ((49, 2048) each)        # ~95 s a frame in numpy; the core: 5.69 s
== 3. the request: 3 options (1.0 / 6.0 / 10.0 seconds)
== 4. the text pass on the FP32+int8 reference
   298 tokens, 172 positions in 26.8 s          # the core: 33.4 s
   A: the frame at 1.0 seconds   logit +2.9595
   B: the frame at 6.0 seconds   logit +2.8917
   C: the frame at 10.0 seconds  logit +2.0788
   decoder decides: A (choice)
== done in 316 s
```

`--exact` runs the text pass on the golden descriptor model instead (the numbers the board prints,
~20 min for ~300 tokens); `--clip clip.mp4` takes frames out of a real video with ffmpeg.

## Reproduce

```
PY=python; export PYTHONPATH=$PWD LD_LIBRARY_PATH=$HOME/miniforge3/envs/tars/lib
$PY -m pytest tests/test_vlx_decide.py tests/test_vlx_readout.py -q     # 61 tests, no board needed
$PY -m pytest tests/test_vlx_decide.py -q -k pass_on_the_rtl            # + Verilator, ~35 min
$PY tools/vlx_accuracy.py generate --n 240 --seed 20261211 --out /tmp/q.json
$PY tools/vlx_accuracy.py evaluate --questions /tmp/q.json --golden 12 \
    --out docs/vlx_decide_2b/step4_accuracy.json                        # ~3 h
```

## License

The checkpoint is under the **OmAI Model License v1.0** (see the checkpoint's `LICENSE` and `NOTICE`),
not this repository's license; none of its weights are in this repository. Everything here is code
that reads a checkpoint you download yourself.

## Not done

- W4A16 for this model: the 2B's activations/weights need more than the W4 path offers today, and the
  W4 bitstream is not published (see `docs/gemma4_w4/`).
- A resident daemon: every request reloads the 1457 MiB image (5 s warm). The tower and the text image
  cannot be resident at once yet (one DDR buffer per process), so a clip pays either a tower load or a
  text load unless the tower is exported above the text image.
- More than three 224x224 frames in one pass: T = 320 leaves room for 3 (307 tokens); 4 needs T >= 352.
- Longer prompts than T = 320, and batching several prompts in one queue.
