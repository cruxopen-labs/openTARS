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

- [ ] W8A8 vs FP32 on >= 200 text questions from DI / MADI: argmax agreement (target >= 95%), KL, ECE

## Step 5: RTL simulation

- [ ] Small config and real 2B with P=16: every DDR byte equals the golden model's
- [ ] `tests/test_vlx_decide.py` (noncausal mask, K split, readout)

## Step 6: export and run on the board (text)

- [ ] `export_kv260.py --ckpt ... --out deploy/kv260/data_vlx2b`
- [ ] `run.sh`: add vlx2b; add `sw/vlx_decide.py` (JSON in, decision out)
- [ ] scp.exe to the board; selftest bit-exact; record latency (estimate 15-75 s for 100-300 tokens)

## Step 7: vision

- [ ] `qwen_vit.py` parameterized to 24 x 1024, out 2048
- [ ] mrope 3D positions for image tokens ([11,11,10] interleaved, tables from the host)
- [ ] 256x256 image (64 visual tokens), tower estimate ~10 s

## Step 8: documentation

- [ ] README: a Tested models row, a link to this directory; results in `docs/vlx_decide_2b/README.md`
