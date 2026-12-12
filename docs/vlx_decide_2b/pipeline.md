# 从一段视频到一句决策：完整流程与每个数字的来源

本文把 VLX-Decide-1.0-2B 在 KV260 上做"视频高光帧挑选"的整条链路写全：每一步在哪台机器、做什么、
为什么是这个形状、花多少时间、以什么精度。命令与结果都能复现（见第 10 节）。

相关文档：[README.md](README.md)（结果与清单）、[TODO.md](TODO.md)（分步计划）、
`deploy/kv260/README.md`（板上文件与命令）。

---

## 1. 三段执行体

| 执行体 | 在哪 | 职责 |
|---|---|---|
| 主机（x86 + Python/numpy/torch） | 开发机 | 一次性导出两个"程序映像"；把视频切成帧、拼成一帧 2 MB 的 blob；算位置行/旋转行；算参考答案 |
| 板上 ARM（Ubuntu + Python/numpy，root） | KV260 | 把映像和每帧/每请求的几 MB 数据搬进 DDR，启动 core，读回结果行，算最终打分 |
| 板上 PL（100 MHz，`tars_kv260` 位流） | KV260 | 真正的矩阵运算：视觉塔 + 24 层文本主干，全部 W8A8 |

板上没有脉动阵列，只有一个 GEMV 单元（R=8, C=2, VG=1，单次 GEMV_K ≤ 4096），所以所有矩阵乘都被
拆成小块下发。视觉塔和文本主干是**两个独立的导出映像**，共用同一个位流。

---

## 2. 硬件与精度基线

| 项 | 值 |
|---|---|
| PL 时钟（实测有效） | 100 MHz |
| 权重 | per-channel 对称 INT8 |
| 激活 | per-token 对称 INT8（step = amax/127，fp32 计算） |
| 乘加 | 整数精确乘 + fp32 累加，再乘两个 scale |
| 残差、RMSNorm、softmax、旋转（rope）、门控 | fp32 |
| DeltaNet 递推状态 | fp32（按 prompt 长度预导出成表，运行时拼接） |
| 主机侧 embedding 查表 | bf16 表精确转 fp32（无损） |
| 主机侧 readout（code/pointer/gate/temperature） | fp32 numpy |
| 精度代价（240 题实测） | W8A8 与 FP32 同答率 **95.8%**，KL 均值 0.0086 |

---

## 3. 阶段 A：两个导出（只做一次）

```bash
# 视觉塔：一个程序服务所有帧，不含任何图像
python tools/prep_vision_kv260.py --ckpt ~/models/VLX-Decide-1.0-2B \
    --patches-max 196 --ddr-mib 512 --out deploy/kv260/data_vit2b

# 文本主干：非因果一次前向，T=320
python tools/export_kv260.py --ckpt ~/models/VLX-Decide-1.0-2B \
    --noncausal --T 320 --out deploy/kv260/data_vlx2b
```

| 导出 | 产物 | 大小 |
|---|---|---|
| 视觉塔 | `program.bin` + `meta.json` | **338 MiB**（354,418,688 B），2360 条描述符 |
| 文本主干 | `image.bin`（24 层权重，无 LM head） | **1457 MiB**（1,527,775,232 B） |
| 文本主干 | `queues_rec.bin`（18 个 DeltaNet 层的递推前缀表） | 33.8 MiB（35,389,440 B） |
| 文本主干 | `queues_p.bin`（320 个 prompt 长度的主体） | 21.3 MiB（22,384,640 B） |
| 文本主干 | `embed_bf16.bin` + `tokenizer.json`（主机查表用） | 970 MiB + 12.8 MB |
| 文本主干 | `readout.npz`、`manifest.json`、`expected.json` | 6.0 MiB + 40 KB + 3 KB |

`manifest.json` 里与图像请求有关的字段：`rope_off/rope_ld/rope_rot`（旋转表位置与行宽）和
`rope_theta/mrope_section/image_merge`（主机算 cos|sin 与位置压缩要用的参数）；另有
`x0_off/x0_ld`（写塔输出行）、`y_off/y_ld`（读回最终行）、`mem_bytes`（1458 MiB，板上申请的量）。

---

## 4. 阶段 B：帧 → blob（2,058,880 B/帧）

### 4.1 输入就是 224×224 的 RGB24

```bash
ffmpeg -i clip.mp4 -vf "fps=1,scale=224:224:force_original_aspect_ratio=increase,crop=224:224" \
       -f rawvideo -pix_fmt rgb24 frames.raw
```

一帧裸数据 = 224 × 224 × 3 = **150,528 B**。

### 4.2 blob 是"一帧要写进塔程序的五块数据"

塔程序里没有图像，只有权重和描述符；每帧"变"进去的部分由 `meta.json` 的 `host` 给出，主机按固定
顺序拼成一个文件（`tools/vit_frame.py`），板上按字节数切开、逐个 `memcpy` 到对应 DDR 偏移。

| 区域 | DDR 偏移（`meta.json`） | 形状 | 字节 | 为什么是这个形状 |
|---|---|---|---|---|
| `patches` | 128 | 196 × 1536 | 1,204,224 | 196 = 14×14；1536 = 3 × **2** × 16 × 16 |
| `pos` | 1,204,352 | 196 × 1024 | 802,816 | 每个 patch 一行；1024 = 塔 hidden |
| `rope` | 2,007,168 | 196 × 64 | 50,176 | 每个 patch 一行；rot = head_dim 64 |
| `mask` | 340,057,728 | 1 × 208 | 832 | 196 个 patch 为 1，补齐到 16 的倍数（208）为 0 |
| `mbias` | 340,058,624 | 1 × 208 | 832 | 上面填充位对应的大负数偏置 |
| **合计** | | | **2,058,880** | |

注意这五块的 DDR 偏移**不连续**（`mask`/`mbias` 落在 340 MB 处，紧跟权重之后），所以 blob 只是
"传输容器"：板上切开后按各自偏移写，blob 本身不是镜像里的一段。

输出侧在 `meta.json` 里是 `out_off = 353,711,488`、`out_ld = 8192`（行长 = 2048 × 4 B）、
`out_rows = 49`。

### 4.3 196 从哪来

塔的配置（`tars_mini.qwen_vit.vision_config`）：

```
patch_size 16   temporal_patch_size 2   in_channels 3
hidden_size 1024   num_heads 16 (head_dim 64)   intermediate_size 4096
spatial_merge_size 2   out_hidden_size 2048   num_position_embeddings 2304 (= 48²)
```

224 / 16 = **14**，14 × 14 = **196** 个 patch。边长必须是 `patch_size × spatial_merge_size = 32`
的倍数，224 满足。196 出现在 `patches`、`pos`、`rope` 三种区域的行数上；`mask`/`mbias` 取整到 208。

### 4.4 1536 = 3 × 2 × 16 × 16

一个 patch 不是"16×16 的灰度块"，而是 **conv3d 的一个感受野**：

- `in_channels` = 3（RGB）
- `temporal_patch_size` = 2（时间维固定 2，**静图时同一帧填两次**）
- 空间 16 × 16

3 × 2 × 16 × 16 = **1536**，展平顺序为 (channel, temporal, row, column)，与官方 `patch_embed`
的 Conv3d 权重布局一致（`patchify`，有测试与 `Qwen2VLImageProcessor.patchify` 逐位比对）。

顺带一个恒等式：196 × 1536 = 301,056 = **2 × 150,528**，即每个像素通道值在时间维里存了两份。

### 4.5 1024 = 塔的 hidden；位置嵌入是 **patch 级**

`pos` 把官方 48×48（2304 条）的 `pos_embed` 表按双线性（`align_corners=True`）重采样到 14×14 网格，
每条 1024 维，所以是 196 行而不是 49 行。空间合并发生在塔的**最后**：位置嵌入加在 patch 级。

### 4.6 为什么 blob 比图大 13.7 倍

2,058,880 / 150,528 = 13.7。原因：blob 里全是 fp32 的**派生**张量（patch 展开到 1536 维、位置行
1024 维、旋转行 64 维），且这些必须在主机算好：板上既没有图像解码库，也没有那 9 MB 的位置表，
它的活只是"拷 + 跑"。

---

## 5. 阶段 C：视觉塔（5.69 s/帧）

```bash
sudo python3 sw/vit_tower.py --data ../data_vit2b --blob ../data_vit2b/0000.blob \
    --out ../data_vit2b/0000.npy
#   frame rows 2058880 B into 5 regions
#   done err=0 descriptors=2360/2360 cycles=569,294,142 wall=5.69 s (100 MHz)
#   tokens (49, 2048) -> 0000.npy
```

一个 338 MiB 的程序加载一次，之后每帧只换 2 MB blob，所以"帧数×5.69 s"之外没有别的开销。

### 5.1 输出为什么是 49 × 2048

```
224×224×3 ──patchify──► 196 × 1536 ──patch_embed──► 196 × 1024（+pos）
          ──24 个 block──► 196 × 1024 ──merger: 2×2 相邻 4 patch 拼接 (4×1024=4096) → 线性 ──► 49 × 2048
```

- **49**：合并 2×2 后 14/2 = 7，7 × 7 = 49 个视觉 token（于是 prompt 里每张图恰好 49 个 `<|image_pad|>`）
- **2048**：不是塔的宽度（1024），是**文本主干**的 hidden（`out_hidden_size`）

`0000.npy` = 49 × 2048 × 4 B = 401,408 B + 128 B 头 = 401,536 B，就是 DDR 里 `out_off` 起、
行长 `out_ld = 8192` 的 49 行。

塔的算力账：224²/196 patch 一次前向约 **81 G MAC**（patch-embed 0.31 G + 24 层 ×3.3 G + merger 0.41 G），
569 M cycles 跑完，即 100 MHz 下 5.69 s（README 的性能表）。

### 5.2 验证

两帧走同一个已加载的程序，与本机 golden（同一描述符程序在 numpy 上执行）**逐位相同**：
49×2048 token，max |diff| = 0。即 5.69 s 只是算力，不是重载。

---

## 6. 阶段 D：prompt 组装（图像 → token 流 → 位置）

### 6.1 位置标记由 chat template 决定

官方模板对每个 image item 输出：

```
<|vision_start|><|image_pad|><|vision_end|>
```

`replace_image_token` 再把那个 `<|image_pad|>` 展开成 49 个。于是**每帧占 51 个 token**（1 + 49 + 1）。

### 6.2 prompt 长度公式

设**完全不带图像**的 prompt 长度为 `P0`（system + state + question + options + assistant 前缀），
候选帧 N 张。模板每张图插 3 个 token（`vision_start` + `image_pad` + `vision_end`），其中
`image_pad` 再展开成 49 个，于是净增 51：

```
P = P0 + 51 N
```

实测（`prepare()` 直接数出来）：

| 情形 | P0 | N | P | 位置流长度 |
|---|---|---|---|---|
| `tools/demo_highlight.py` 的合成片段 | 145 | 3 | **298** | **172** |
| 板上例子的 `clip.json` | 154 | 3 | **307** | **181** |

### 6.3 位置（M-RoPE）公式

`get_rope_index` 的规则：文本 token 每个前进 1 个位置；一张图的所有 token 共享起点 `pos`，
内部按合并后网格的 (t, h, w) 落在 `pos + i, pos + j`（raster 序），然后**流只前进
`max(gh, gw) / merge = 7`**（14/2 = 7）。因此

```
非图像 token 数 = P − 49 N        （各占 1 个位置）
位置流长度      = P − 49 N + 7 N = P − 42 N
```

- demo：298 − 126 = **172** 个位置（最大位置值 171）
- `clip.json`：307 − 126 = **181** 个位置（最大位置值 180）

这就是"**51 个 token 只占 7 个位置**"的压缩：3 帧共 147 个图像 token 只花掉 21 个位置。
它是官方的设计（帧内 token 共享位置，流按帧前进），不是我们为省表而做的近似；好处是整个视频的
绝对位置增长慢（每帧 7），一张 320 行的旋转表就能覆盖任意帧数的片段。
每个 token 仍然各有一组 (t, h, w)（旋转行按 token 逐行写），只是图像 token 的行彼此只差 i/j。

实现：`deploy/kv260/sw/vlx_decide.py::mm_positions`，与 `Qwen3_5Model.get_rope_index` 在 3 组流
（纯文本、一张 4×4、两张 224²）上完全相等；cos|sin 行由 `mrope_rows` 生成，与 `mrope_table`
逐位相等，而后者已被测试钉在 `Qwen3_5TextRotaryEmbedding` 上。

### 6.4 描述符完全不变，主机只写两块内存

| 写入 | 位置 | 大小 |
|---|---|---|
| 该 prompt 的旋转行（前 P 行） | `manifest.rope_off + t × rope_ld` | P × 256 B ≈ 78 KB |
| 塔的输出行（覆盖 `<|image_pad|>` 行的 `x0`） | `x0_off + t × x0_ld` | N × 49 × 8192 B ≈ 1.2 MB |

导出时 320 个长度的 prompt 主体共用**同一张**旋转表（各长度只是切前 P 行），所以图像请求不需要
任何新描述符。文本 prompt 跑完后再来一次文本请求也没问题：运行时会先恢复镜像里的原始旋转行。

---

## 7. 阶段 E：文本主干 + readout（33.4 s）

```bash
sudo ./run.sh vlx2b decide --json clip.json \
    --frames data_vit2b/0000.npy,data_vit2b/0001.npy,data_vit2b/0002.npy \
    --grid 14x14,14x14,14x14 --out /tmp/ans.json
# 307 token / 181 位置 / 3,291,463,862 cycles / 33.4 s / 答案 B
```

| 项 | 值 |
|---|---|
| 层 | 24 层：**18 层 DeltaNet**（线性注意力）+ **6 层全注意力**，hidden 2048，8 头 × head_dim 256，MLP 6144 |
| 前向 | **非因果一次前向**（整段 prompt 一次算完，无逐 token decode） |
| 耗时 | 3.29 G cycles / 33.4 s，约 **0.109 s/token**（307 token） |
| 精度 | W8A8（见第 2 节），残差/softmax/rope 全 fp32 |

板上只回传 `1 + n_options` 行最终归一化结果（`y_off + t × y_ld`，本请求 4 行：最后一个 token +
每个 option 末 token），其余在 ARM 上用 fp32 算 readout（`readout.npz`）：

```
code[j]    = W_ro[j, :2048] · h_last / temperature          # W_ro: (255, 2048)，255 个 answer code
pointer[j] = gate · (e_j W_k) · (W_q h_last) / sqrt(256) / temperature
             # W_q, W_k: (256, 2048) → 256 维 = head_dim；e_j = option 末 token 的输入嵌入行
total[j]   = code[j] + pointer[j]
answer     = argmax softmax(total over the n options)
```

---

## 8. 阶段 F：输出

`ask_images` 返回的字段（`decide --out` 写的就是它，外面包一层 `{"answer": …}`；请求里写
`questions` 而不是单个 `question` 时是一个 `key → answer` 的字典）：

```json
{"answer": {
  "type": "choice",
  "choice": "B",
  "probabilities": {"A": 0.104, "B": 0.578, "C": 0.318},
  "confidence": 0.36,
  "prompt_tokens": 307,
  "frames": [49, 49, 49],
  "grid": [[14, 14], [14, 14], [14, 14]],
  "positions": 181,
  "cycles": 3291464862,
  "seconds": 33.4,
  "logits": {"code": [...], "pointer": [...], "total": [2.3649, 4.1939, 1.8058]}}}
```

- `prompt_tokens` = P（第 6.2 节）；`frames` = 每帧拼接进 `x0` 的行数（49）
- `positions` = 位置流长度 = `pos.max() + 1` = P − 42N（第 6.3 节）
- `cycles` / `seconds` = 核心周期与 ARM 侧墙钟（含搬数）
- `confidence` = 1 − 归一化熵，`logits` 三项齐全以便复核（`code + pointer = total`）

---

## 9. 时间与内存预算

| 项 | KV260（板上） | 开发机（`tools/demo_highlight.py`） |
|---|---|---|
| 视觉塔 | **5.69 s/帧**（569 M cycles，81 G MAC） | 95 s/帧（numpy 跑同一描述符程序） |
| 文本 298–307 token | **33.4–34.5 s**（3.29 G cycles） | 27 s（FP32+int8 参考） |
| 一个 3 帧片段 | **约 51 s** | 316 s（含建 blob） |
| 1 / 2 帧 | 约 28 s / 39 s | — |
| 镜像加载 | 热 5 s，冷约 100 s | — |
| DDR | 塔 338 MiB + 文本 1457 MiB（每次只有一个驻留） | — |

一个片段 ≈ `N × 5.69 s + (P0 + 51N) × 0.109 s`。

---

## 10. 复现

```bash
export LD_LIBRARY_PATH=<home>/miniforge3/envs/tars/lib PYTHONPATH=$PWD
PY=<home>/miniforge3/envs/tars/bin/python

# 一次性导出（第 3 节），然后：
# A. 开发机上完整演示（无需位流 / 无需 root，约 5 分钟）
$PY tools/demo_highlight.py                       # 自带 12 帧合成片段
$PY tools/demo_highlight.py --clip clip.mp4 --fps 1 --frames 1,6,10
$PY tools/demo_highlight.py --exact               # 换成 golden 描述符模型（与板上同数）

# B. 板上（第 5、7 节）
sudo xmutil unloadapp; sudo xmutil loadapp tars_kv260
cd /home/ubuntu/tars/sw && sudo python3 vit_tower.py --data ../data_vit2b \
    --blob ../data_vit2b/0000.blob --out ../data_vit2b/0000.npy
cd /home/ubuntu/tars && sudo ./run.sh vlx2b decide --json clip.json \
    --frames data_vit2b/0000.npy,data_vit2b/0001.npy,data_vit2b/0002.npy \
    --grid 14x14,14x14,14x14 --out /tmp/ans.json

# C. 与参考对照
$PY tools/vlx_image_request.py --request clip.json \
    --frames build/frames/0001.npy,build/frames/0006.npy,build/frames/0010.npy --out /tmp/clip_golden
$PY tools/vlx_image_request.py --request clip.json --out /tmp/clip_golden --check /tmp/ans.json
```

---

## 11. 哪些是逐位的，哪些不是

| 比较 | 结果 |
|---|---|
| 板上 token vs 本机 golden（同一描述符程序） | **逐位相同**（max \|diff\| = 0） |
| 板上 logits vs 本机 golden 描述符模型 | **完全相同**（含 3 帧请求） |
| M-RoPE 位置 vs `Qwen3_5Model.get_rope_index` | 完全相等 |
| 旋转行 vs `mrope_table`（对 `Qwen3_5TextRotaryEmbedding`） | 逐位相等 |
| 板上 selftest（3 个纯文本问题） | 行逐位、logits ≤ 5e-6 |
| 板上 vs FP32+int8 参考（`run_reference`） | 决策一致；logits 差 0.32（纯文本问题也差到 0.44） |

最后一行是既有 int8 通路与仿真器之间的固有差，不是图像路径引入的：图像请求的偏差与纯文本同量级。

---

## 12. 边界

- **最多 3 个 224² 候选**：导出的 T = 320，而 `P = P0 + 51N`。3 帧是 298–307（P0 = 145–154），
  已经贴近上限；4 帧要 `P0 + 204` = 349–358，需要重新导出更大的 T。
- 候选帧怎么选仍在外部（例如每 N 秒一帧）；要比较更多帧就分组跑，或扩 T。
- 塔与文本两个映像不能同时驻留（core 只认一个 DDR 缓冲区），一次片段要付两次加载之一。
- 每次请求重载 1457 MiB 镜像；常驻 daemon 还没做。
- 音频/字幕不参与，纯视觉。
