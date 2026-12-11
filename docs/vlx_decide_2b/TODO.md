# VLX-Decide-1.0-2B on the KV260: TODO

Model: omlab/VLX-Decide-1.0-2B. Backbone Qwen3.5-2B (24 layers: 18 Gated DeltaNet + 6 gated full
attention, H 2048, I 6144, GQA 8/2 head 256). Vision tower: 24 blocks x 1024. Full attention is
noncausal. No LM head: FP32 code readout [255, 2048] plus a pointer readout (dim 256, last token of
each option). Target: W8A8 on the v4.0 bitstream (W4A16 does not fit on the device).

## Step 0: board check (done 2026-12-10)

- [x] ssh: Windows ssh.exe -> <user>@<board IP> (WSL cannot reach <board subnet>)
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

- [ ] `qwen_vit.py` parameterized to 24 x 1024, out 2048
- [ ] mrope 3D positions for image tokens ([11,11,10] interleaved, tables from the host)
- [ ] 256x256 image (64 visual tokens), tower estimate ~10 s

## Step 8: documentation

- [ ] README: a Tested models row, a link to this directory; results in `docs/vlx_decide_2b/README.md`
