# VLX-Decide-1.0-2B on the KV260: TODO

Model: omlab/VLX-Decide-1.0-2B. Backbone Qwen3.5-2B (24 layers: 18 Gated DeltaNet + 6 gated full
attention, H 2048, I 6144, GQA 8/2 head 256). Vision tower: 24 blocks x 1024. Full attention is
noncausal. No LM head: FP32 code readout [255, 2048] plus a pointer readout (dim 256, last token of
each option). Target: W8A8 on the v4.0 bitstream (W4A16 does not fit on the device).

## Step 0: board check (done 2026-12-10)

- [x] ssh: Windows ssh.exe -> <user>@<board IP> (WSL cannot reach the board subnet)
- [x] Memory: MemTotal 3.82 GiB, MemAvailable 3.28 GiB, cma=1000M; hugepages allocated at run time
- [x] Firmware hash matches the repo's v4.0 (82915d78...)
- [x] Disk: freed old dirs + data_gemma4 -> 16 GB free on `/dev/mmcblk1p2`
- [x] `sudo ./run.sh qwen3.5 selftest` passes (24 random + plain + chat bit-exact), VERSION = `0x30500`
- [x] Check that hugepages are enough for a >= 1.8 GiB image (probed up to 1200 pages = 2.40 GiB OK)

## Step 1: model and FP32 reference

- [x] `hf download omlab/VLX-Decide-1.0-2B`; check the omai-1.0 license
- [x] Official runtime on CPU: save code logits and probabilities for choice / noul / score samples

## Step 2: lowering (text backbone)

- [x] `export_kv260.py:61`: model_type "vlx_decide" -> text_config, Qwen3.5 path; check weight prefixes
      (CFG_2B = CFG_08B with H 2048 / I 6144; the checkpoint's text_config is checked key by key;
      weights live under `language_model.` -> `CKPT_PREFIX_VLX`)
- [x] `llm.py:358` (and the FA MLP): down_proj uses lin_k (K=6144 > GEMV_K 4096) -> `_lin_auto`, two
      K=3072 blocks (the FA o_proj K = 2048 stays one block)
- [x] head=False (drop the 248k-vocab head)
- [x] Noncausal mode: the whole prompt as one chunk(0, P); FA (`llm.py:736-746`): add a row-vector mask
      (padded columns = -inf, ELT ADD BM_ROW), then softmax without a mask
      (softmax_causal(start=P) would let rows m > 0 see the padded columns)
- [x] scratch_bytes (`export_kv260.py:175`) sized for P tokens: `min_scratch_bytes(..., noncausal=True)`,
      measured peak 3.3 / 6.7 / 13.4 / 26.8 / 53.5 / 107.1 MB at T = 16 / 32 / 64 / 128 / 256 / 512
- [x] Write out the final-norm hidden: the last row and each option's last-token row
      (`final_of`, `hidden_for_options`; the manifest carries `y_off` / `y_ld`)

Checks (2026-12-11): FP32 `run_reference` reproduces the official CPU runtime on all three sample
questions (max |diff| 2e-6 on the combined logits, `docs/vlx_decide_2b/step1_reference.json`); the
W8A8 lowering against the same reference on CFG_SMALL with I=4608 (the K split) at P = 1/11/16/19/24
gives 8e-8 .. 3e-5 relative on the final-norm rows; on the real 2B at P = 122 / 113 / 111 the golden
readout keeps every argmax (|golden - FP32| <= 0.25, |golden - W8A8 torch| <= 0.44) --
`docs/vlx_decide_2b/step2_golden_readout.json`; `--noncausal --T 32` exports and every one of the 32
prompt lengths assembles byte-identically to a direct single pass.

## Step 3: host-side readout (numpy on the ARM)

- [x] code logits = h_last @ readout.T (FP32)
- [x] pointer: gate * <W_q h_last, W_k e_j> / 16, added to the code logits; mask invalid options; softmax
- [x] Prompt format and option_index as in the official `vlx_decide/data.py`

`deploy/kv260/sw/vlx_decide.py` (numpy only, no torch and no transformers: `tokenizers.Tokenizer`
for the ids and the character offsets). `tools/export_kv260.py` writes `readout.npz` and the chat
template's three pieces (`sys_prefix`, `user_mid`, `assistant_suffix`) plus `answer_codes` /
`answer_ids` into the manifest.

Checks (2026-12-11, `tests/test_vlx_readout.py`: 23 numpy tests always, one more with the checkpoint):
the rendered prompt text, the token ids and `option_last_pos` equal the official runtime's for all
three question types ([87, 94, 101] / [86, 92] / [82, 86, 90]) -- i.e. `option_spans` + `option_index`
reproduce `data.Collator._option_index` with a fast tokenizer; code, pointer and combined logits land
within 2e-6 of `step1_reference.json` and the probabilities within 6e-7; the answers (`choice` /
`noul` / `score`, with `confidence` and `legend`) match the official ones.

## Step 4: accuracy (golden model)

- [x] W8A8 vs FP32 on >= 200 text questions from DI / MADI: argmax agreement (target >= 95%), KL, ECE

The benchmarks ship no data, so `tools/vlx_accuracy.py generate --n 240 --seed 20261211` builds the
question set from the official contract instead: choice questions with 2..20 options, noul and 3..5
level score questions over JSON states of the kinds the model reads (support tickets, UI elements,
robot candidates, forms), 104 / 68 / 68 questions, prompt lengths 122..273 tokens.

`tools/vlx_accuracy.py evaluate --out docs/vlx_decide_2b/step4_accuracy.json --golden 12` (about 3 h:
23 s per question for the two numpy references, ~10 min for each golden replay):

| kind | questions | same answer as FP32 | KL mean / max | max logit gap | ECE |
|---|---|---|---|---|---|
| choice (6.8 options avg) | 104 | 97.1% | 0.0091 / 0.093 | 1.31 | 0.143 |
| noul | 68 | 92.7% | 0.0086 / 0.054 | 0.79 | 0.150 |
| score (3..5 levels) | 68 | 97.1% | 0.0077 / 0.041 | 0.78 | 0.386 |
| all | 240 | **95.8%** | 0.0086 / 0.093 | 1.31 | 0.208 |

- probabilities move with the answer: P(true) for noul off by 0.040 on average, a score by 0.062 of its
  0..10 scale (worst 0.33)
- the golden model (the descriptors the board runs) keeps the W8A8 reference's answer on all 12
  replayed questions and FP32's on 11 (one choice question is a near-tie in the reference as well)
- ECE here is max probability against keeping FP32's answer, i.e. how much of the quantization
  disagreement sits in confident questions; score levels are confident near-ties, hence the 0.386

## Step 5: RTL simulation

- [x] Small config and real 2B with P=16: every DDR byte equals the golden model's
- [x] `tests/test_vlx_decide.py` (noncausal mask, K split, readout)

`tests/test_vlx_decide.py::test_noncausal_pass_on_the_rtl` runs the small config (4 layers LA LA LA FA,
I = 4608 so the down projection splits) through the verilated core in the board's shape (R=8, C=2,
VG=1, GEMV only) at P = 5 and P = 24: the RTL writes the golden model's bytes, all 7079 descriptors of
the P=24 pass included. The verilated core manages ~70 k cycles/s on 8 threads (31.1 M cycles in 443 s
for that pass).

`test_the_real_2b_noncausal_pass_on_the_rtl` (needs `TM_SLOW_RTL=1` and the checkpoint) runs the real
weights on the image the board runs, at P = 16: **every byte of that image's DDR matches the golden
model** (259 MB, 300 M cycles, 66 min of Verilator at ~76 k cycles/s). All 24 layers would need
~1.8 G cycles (~6.6 h), so `TM_VLX_LAYERS=4` runs the checkpoint's first four layers — same ops, same
widths, K split included. Note the tb drives a single core (R = 8, C = 2 → 16 MACs/cycle) while the
board splits each GEMV into 4-row passes (`tm_kv260`, 512 MACs/cycle), so simulated cycles are ~32×
the board's for the same work.

## Step 6: export and run on the board (text)

- [x] `export_kv260.py --ckpt ... --out deploy/kv260/data_vlx2b`
- [x] `run.sh`: add vlx2b; add `sw/vlx_decide.py` (JSON in, decision out)
- [x] scp.exe to the board; selftest bit-exact; record latency (estimate 15-75 s for 100-300 tokens)

`--noncausal --T 320` (the question set reaches 273 tokens): image 1457 MiB, `mem_bytes` 1458 MiB,
recurrence tables 33.8 MiB (18 LA layers), prompt bodies 21.3 MiB (320 lengths), and all 320 lengths
assemble byte-identically to a direct single pass. `expected.json` holds three sample questions as the
runtime answers them on the golden model: the SHA-256 of their final-norm rows and their logits.

On the board (2026-12-11): `sudo ./run.sh vlx2b selftest` loads the image in 5 s and reproduces every
row bit for bit, logits within 5e-6 (the host's FP32 matmul, its last bits follow the CPU's BLAS) and
the same answers. One question is **one run**: 111 tokens 1.15 G cycles / 11.6 s, 113 tokens 1.18 G /
11.9 s, 122 tokens 1.27 G / 12.8 s, and an 18-option 241-token question 2.56 G cycles / 25.9 s. The
answers match the golden model's exactly (route `billing` p 0.9974, urgent p(true) 0.16745, severity
score 1.2124).

## Step 7: vision

- [x] `qwen_vit.py` parameterized to 24 x 1024, out 2048
- [x] mrope 3D positions for image tokens ([11,11,10] interleaved, tables from the host)
- [x] 256x256 image (64 visual tokens), tower estimate ~10 s

The tower needed no new parameterization: `vision_config(path)` already reads a checkpoint's
`vision_config` (24 blocks, 1024 wide, 16 heads x 64, MLP 4096, merger 4096 -> 2048) and
`load_vision` now also accepts the tower filed as plain `visual.*` (VLX) as well as `model.visual.*`
(the chat models). One layout bug came out of trying it: the per-image scratch region holds the
GEMMs' 24-bit row-scale rows, so it has to sit *below* the weights — the 0.8B tower's ~100 MB of
weights hid that, the 2B's 258 MB do not (srow 0x147a1900 exceeded 256 MiB).

- `test_the_2b_tower_serves_a_256_image_in_64_tokens`: 256x256 is one 16x16 grid = 256 patches = **64
  visual tokens**; the program is 344 MiB of DDR (258 MiB of weights) and 2360 descriptors
- `test_the_2b_tower_matches_the_w8a8_reference`: its tokens match the W8A8 emulation of the
  transformers tower (first block within 5e-3 of its scale, merged tokens within 4x the emulation's
  own 1e-7-sensitivity floor) and track fp32 as closely as the emulation does (rms 0.019 vs 0.020)
- cost: the 0.8B tower does the same 256 patches in 289 M cycles on the board (2.89 s, ~24 G MACs at
  ~83 MACs/cycle); the 2B's ~82 G MACs are 3.4x that, so **~10 s**, in line with the estimate

M-RoPE: `qwen_ref.mrope_table(cfg, position_ids)` builds the [T, rot] cos|sin table the backbone uses.
Qwen3.5 interleaves the axes in the frequency index — H takes frequencies 1, 4, 7, ... and W 2, 5, 8,
... of the 32 pairs at rot = 64, the rest is temporal — and `QwenLowering.chunk(..., rope=table)`
swaps the table in for a prompt whose positions are not 0..T-1 (it lives with the weights, so the
export's layout is unchanged when absent). Verified two ways: against
`Qwen3_5TextRotaryEmbedding` (1e-5) and end to end on a prompt with image positions, where the golden
model lands within 1e-3 of the reference while the same program with the plain table is 0.24% off. A
text prompt's table is bit-identical to the plain one (`test_mrope_table_is_the_plain_table...`).

Not done: the board. An image request needs its prompt body built for that request's M-RoPE
positions, and the export ships one body per prompt length with text positions, so an image request
would have to build its queue on the board (numpy there, no `tars_mini`) or export a second body set.

## Step 8: documentation

- [x] README: a Tested models row, a link to this directory; results in `docs/vlx_decide_2b/README.md`

The main README gained a Tested-models row (no decode: one noncausal pass per question), a vision
paragraph and links; [README.md](README.md) here has the results, the file inventory, the reproduce
commands and what is left out (W4A16, an image request on the board, T > 320, batching).

## Step 9: video highlights, first half (P1: the vision tower on the board)

Goal: pick the best frame of a clip for an edit. A frame is an *image* in the prompt (49 visual tokens
at 224x224), so the model compares candidates as options of one choice question; the plan is in the
report below. Done so far:

- [x] one tower program for **every** frame: `tools/prep_vision_kv260.py --patches-max 196` exports
      the 2B tower (338 MiB, 2360 descriptors) with the five per-image regions in `meta.json`
      (`host`: patches, position rows, rotary rows, the two score-mask rows); `VisionLowering.prepare`
      + `host_regions` lay them out, `test_a_generic_program_serves_every_image` shows a program with
      a frame's rows written in gives exactly the tokens of a program that baked that frame in
- [x] `tools/vit_frame.py`: an ffmpeg raw stream (`fps=1,scale=224:224`) → one 2.06 MB blob per frame
      (the five regions) and, with `--golden`, the golden model's tokens; the live path loads only the
      9 MB position table, not the 300 MB tower
- [x] `sw/vit_tower.py --blob`: copies a blob into DDR at the exported offsets and runs the queue
- [x] **on the board: two frames, one loaded program, `identical` to the golden model** (max |diff| 0,
      49x2048 tokens each), **569 M cycles = 5.69 s per frame** (100 MHz), vs 2.89 s measured for the
      0.8B tower's 256 patches — the 2B has 3.4x the MACs, so it lands where the estimate said

Not done (second half): the text pass with those visual rows. The design is settled: the exported
bodies share **one** rotary table (all prompt lengths slice its first P rows), so an image request
needs no new descriptors — the host writes the M-RoPE rows into that table and the visual rows into
its `x0` rows, and the manifest has to expose the table's offset. Then: 3 candidates at 224x224 =
3 x 5.7 s of tower + one ~29 s pass over 277 tokens, and the tower and the text image have to share
one DDR buffer (the core addresses one buffer), i.e. the tower exported at `base_addr` above the
1457 MiB text image.

### Step 9, second half: an image request end to end (done)

- [x] the export's manifest carries the rotary table's `rope_off` / `rope_ld` / `rope_rot` and what the
      host needs for the angles (`rope_theta`, `mrope_section`, `image_merge`); the image is
      byte-identical to the previous export (same sha256), so only the 40 KB manifest changed
- [x] `sw/vlx_decide.py` (the runtime on the board *and* the module the host tools import):
      `render(..., n_images)` puts one `<|vision_start|><|image_pad|><|vision_end|>` run per frame
      where the chat template does, `prepare(..., n_visual=...)` expands each `<|image_pad|>` into that
      frame's 49 rows (the processor's `replace_image_token`, on ids, with the option rows moved to
      their expanded positions), `mm_positions` is `get_rope_index` and `mrope_rows` the M-RoPE table,
      `rows(..., visual=, rope=)` writes both into DDR before the run; `ask_images` is the whole request
- [x] checked against the upstream code: `mm_positions` == `Qwen3_5Model.get_rope_index` on three
      streams (up to two 224x224 frames), and the rows the runtime writes into DDR are bit-equal to
      `mrope_table(position_ids)`, which the rotary-embedding test already pins to
      `Qwen3_5TextRotaryEmbedding`
- [x] a program built with the plain table plus the rows written **afterwards** is the same pass as
      handing that table to the lowering (`test_the_table_written_after_the_build_is_the_override`),
      so the exported program serves any prompt's positions, and a text prompt after an image prompt
      gets the exported rows back (restored from the image, `selftest` still bit-exact)
- [x] on the board, a real 3-frame highlight request: `{"state": {"clip": "dashcam_014.mp4", ...},
      "question": {"type": "choice", "criteria": {"A": "the frame at 3.0 seconds", ...}}}` with the
      three frames' tokens -- **307 tokens, 181 positions** (each 224x224 frame costs 51 tokens but
      only 7 positions, so the frames fit where tokens would not), **3.29 G cycles = 34.5 s**, answer
      **B (the frame at 6.0 seconds)**, and the same run through the golden descriptor model on the PC
      gives the **identical logits** (2.3648996353149414 / 4.193868637084961 / 1.805776596069336 both).

What the numbers mean for the pipeline: one clip = tower 3 x 5.69 s + one pass 34.5 s = **51 s** plus
the 1457 MiB image load (5-100 s, a daemon would keep it). The int8 pass and the FP32+int8-emulation
reference (`run_reference`) agree on the decision but not bit for bit: the same three selftest
questions differ by up to 0.44 in logits, and the image request by 0.32 -- i.e. the image path adds
no deviation of its own, the gap is the pre-existing int8-path spread.

Still out: an audio/caption path (decided against), a resident daemon, and a queue for a clip's frames
in one pass (T = 320 leaves room for 3 frames, 4 would need T >= 368).

- [x] `tools/demo_highlight.py`: the same pipeline on a PC, no board (`--exact` for the descriptor
      model): a synthetic 12-frame clip, three candidates, 316 s end to end, decision A. It is how the
      stages are shown before the board is involved.
