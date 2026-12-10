# v5 实验记录

本文档只记录可复现的训练与评估结果，不替代 [`PLAN.md`](PLAN.md) 中的架构和 gate 定义。
所有实验均在 V100-PCIE-32GB 上运行；数据为 `/root/autodl-tmp/msd_data`，代码为 `/root/vc4k/repo`。

## 1. 数据与 checkpoint

| 项目 | 值 |
|---|---|
| chart 目录 | 1,870 |
| 可用 chart（有 mel，训练实际使用） | 1,854 |
| MSD style 标签 | 1,500 首 |
| 训练集排除 | 30 个 held-out set（见启动脚本） |
| base checkpoint | `v4a21_census400_step450.pt` |
| 2k checkpoint | `v5_stage1.pt`（74.6 MB，18.6M 参数） |
| 10k checkpoint | `v5_stage1_10k.pt`（74.6 MB） |

模型配置：`d_model=256`，`nhead=4`，encoder/decoder 各 6 层，`conv_stride=8`，
`stem_strides=1,2,2,2`，RoPE，banded attention，window=8 bars，6 个 plan channel。

## 2. 训练记录

### 2.1 Stage 1：2,000 步

- 完成时间：2026-12-09 14:22 CST
- 初始化：`v4a21_census400_step450.pt`（仅 warm start backbone，新模块 zero-init）
- `lr=5e-5`，`accum=4`，`band=16`，`enc_band=64`
- `plan_weight=1.0`，`plan_teacher_prob=1.0`，`plan_dropout=0.1`
- `align_start=0.1`，`align_decay_steps=2000`
- `style_dim_dropout=0.25`，`style_dropout=0.1`
- 最终：`loss=0.5325`，`align=0.0000`，无 NaN/OOM
- checkpoints：step 500 / 1000 / 1500 / 2000 + 最终 `v5_stage1.pt`

### 2.2 Stage 1 延长：10,000 步

- 从 step 2000 全量 resume（不是只 warm start backbone），保留 style / plan / FiLM 权重
- 完成时间：2026-12-09 15:56 CST；14:42 启动，约 66 分钟跑完 8,000 步
- `lr=5e-5`，`accum=4`，`plan_teacher_prob=1.0`，`plan_dropout=0.1`
- `align_start=0.01`，`align_decay_steps=2000`（只做轻量维护，不重新回到 0.1）
- `style_dim_dropout=0.25`，`style_dropout=0.1`
- 最终：`loss=0.4208`，`align=0.0000`，无 NaN/OOM
- checkpoints：2,500–10,000 每 500 步保存；最终 `v5_stage1_10k.pt`

### 2.3 Checkpoint 配置 bug（已修复）

2k 首次评估时 `generate.py` / `plan_probe.py` 无法加载：checkpoint 的 `config` 没有持久化
从 v4a21 继承的 `stem_strides=1,2,2,2` 和 `rope=True`，重建出的模型使用 legacy 2-conv stem
和 learned positional embedding，state dict 不匹配。

修复：

- `scripts/v5/generate.py`：旧 checkpoint 从 state dict 推断 stem 和 RoPE；
- `scripts/v5/train.py`：训练 checkpoint 持久化 `stem_strides`、`rope`、`attention`、
  `state_head`、`time_embed`、`max_bars`；
- V100 上已把 `v5_stage1*.pt` 的 config 回写，并保留 `v5_stage1.prestemfix.pt` 备份。

提交：`1ba6f53 fix(v5): persist architecture config in checkpoints`。

## 3. Plan authority

### 3.1 方法

选取一首中等密度、带 audio 和 MSD 标签的曲子 `2166237_4570038`，做两类检查：

1. **plan predictor 精度**：比较 `predict_window_plan()` 与 teacher `window_features()`，
   逐 8-bar window 计算 MAE 和 Pearson r。
2. **plan 注入是否被 decoder 使用**：分别传 `predicted` / `zero` / `oracle` plan，
   用同一 seed 生成，再从生成 token 重新计算 window features，与传入 plan 比较。

所有指标在 10 个非重叠 8-bar window 上计算。

### 3.2 2k 结果（修复加载后）

predicted plan vs teacher：

| channel | MAE | r |
|---|---:|---:|
| rows/bar | 0.024 | **+0.894** |
| cells/row | 0.104 | **-0.198** |
| hold fraction | 0.174 | -0.381 |
| min gap | 0.083 | +0.170 |

生成谱与 plan 的窗口相关（oracle / predicted）：

| channel | oracle r | predicted r |
|---|---:|---:|
| rows/bar | +0.903 | +0.845 |
| cells/row | **+0.831** | -0.004 |
| hold | -0.011 | +0.562 |

结论：plan 注入路径是通的（oracle cells/row r=0.83），但 predictor 基本只学会了 rows/bar；
predicted 条件下 cells/row 仍然接近 zero。

### 3.3 10k 结果

predicted plan vs teacher（`2166237_4570038`）：

| channel | 2k r | 10k r | 10k MAE |
|---|---:|---:|---:|
| rows/bar | +0.894 | **+0.960** | 0.024 |
| cells/row | -0.198 | **+0.220** | 0.046 |
| hold fraction | -0.381 | -0.691 | 0.123 |
| min gap | +0.170 | +0.248 | 0.104 |

10k 生成谱与 plan 的窗口相关：

| channel | mid song predicted | mid song oracle | dense song predicted | dense song oracle |
|---|---:|---:|---:|---:|
| rows/bar | 0.877 | 0.920 | 0.927 | 0.920 |
| cells/row | 0.183 | **0.864** | **0.824** | **0.970** |
| hold | 0.183 | 0.533 | 0.499 | **0.896** |
| jack | n/a | n/a | 0.781 | 0.762 |
| min gap | n/a | 0.028 | 0.791 | 0.791 |
| abrupt | n/a | n/a | 0.271 | 0.466 |

dense song 为 `1463567_3006284`（18 个 window，6.7*）。

mid song 上 predicted / zero / oracle 的生成均值：

| channel | predicted | zero | oracle |
|---|---:|---:|---:|
| cells/row | 0.586 | 0.657 | 0.577 |
| hold fraction | 0.232 | 0.456 | 0.224 |
| rows/bar | 0.556 | 0.577 | 0.577 |

10k 的 predicted 已经明显靠近 oracle，尤其是 hold 和 cells/row；
但 cells/row 的逐窗口预测只在 dense 曲上稳定，mid 曲仍较弱。

## 4. Style controllability

### 4.1 方法

- 固定曲目 `2166237_4570038`，同 seed 生成
- `cfg_scale=2.0`，`temperature=1.0`
- 分别把 Jumpstream(index 1)、JackSpeed(index 4)、Chordjack(index 5) 从 `-2` 扫到 `+2`
- 每个点用 seed 0 和 1 各生成一次，比较 chart 指标

指标：notes、rows、cells/row、chord rate、hold fraction、jack/note。

### 4.2 2k 结果

`+2 - (-2)` 的 per-seed delta：

| dim | seed | cells/row | chord | hold |
|---|---:|---:|---:|---:|
| Jumpstream | 0 | -0.007 | +0.004 | -0.110 |
| Jumpstream | 1 | -0.083 | -0.073 | -0.079 |
| JackSpeed | 0 | +0.104 | +0.137 | -0.097 |
| JackSpeed | 1 | +0.062 | +0.087 | +0.205 |
| Chordjack | 0 | -0.113 | -0.064 | -0.157 |
| Chordjack | 1 | -0.047 | -0.026 | -0.189 |

Jumpstream 和 Chordjack 的 chord 方向与预期相反，style 基本不可用。

### 4.3 10k 结果

| dim | seed | cells/row | chord | hold |
|---|---:|---:|---:|---:|
| Jumpstream | 0 | **+0.135** | **+0.132** | +0.056 |
| Jumpstream | 1 | **+0.076** | **+0.076** | -0.080 |
| JackSpeed | 0 | -0.034 | -0.034 | +0.012 |
| JackSpeed | 1 | -0.042 | -0.044 | +0.051 |
| Chordjack | 0 | +0.010 | +0.008 | +0.038 |
| Chordjack | 1 | -0.084 | -0.085 | +0.045 |

10k 后 Jumpstream 在两个 seed 上方向一致且符合预期；
JackSpeed 方向稳定但当前 jack 指标饱和，无法确认；Chordjack 仍不一致。

## 5. 当前判断

- **Plan**：10k 相比 2k 明显改善。predicted rows/bar 已接近 teacher，dense 曲上
  cells/row / hold / jack / min_gap 都可被 predicted plan 控制；稀疏/中密度曲仍偏弱。
  还不能仅凭单曲宣称 G2 通过，需要 15 首 held-out 多曲审计。
- **Style**：只有 Jumpstream 在 10k 后表现出稳定、方向正确的影响；
  Chordjack 仍不合格。原因可能是训练步数仍不足（约 5 个 epoch），或 style 监督信号太弱。
- **Stage 2**：尚未启动。建议先做 15-song / 3-seed held-out 审计，确认 plan 与 style 的
  多曲稳定性，再决定是否进入 stage 2 或继续加训。

## 6. 复现命令

2k 训练：

```bash
python scripts/v5/train.py \
  --data-root data/vc4k/samples --cache data/vc4k/mel \
  --style-targets data/vc4k/out/msd_targets.npz \
  --init-ckpt data/vc4k/out/v4a21_census400_step450.pt \
  --out data/vc4k/out/v5_stage1.pt \
  --steps 2000 --accum 4 --lr 5e-5 --band 16 --enc-band 64 \
  --plan-weight 1.0 --plan-teacher-prob 1.0 --plan-dropout 0.1 \
  --align-start 0.1 --align-decay-steps 2000 \
  --style-dim-dropout 0.25 --style-dropout 0.1 \
  --save-every 500 --device cuda
```

10k 续训：

```bash
python scripts/v5/train.py \
  --data-root data/vc4k/samples --cache data/vc4k/mel \
  --style-targets data/vc4k/out/msd_targets.npz \
  --resume data/vc4k/out/v5_stage1.pt \
  --out data/vc4k/out/v5_stage1_10k.pt \
  --steps 10000 --accum 4 --lr 5e-5 --band 16 --enc-band 64 \
  --plan-weight 1.0 --plan-teacher-prob 1.0 --plan-dropout 0.1 \
  --align-start 0.01 --align-decay-steps 2000 \
  --style-dim-dropout 0.25 --style-dropout 0.1 \
  --save-every 500 --device cuda
```

plan probe（基础版）：

```bash
python scripts/v5/plan_probe.py \
  --ckpt data/vc4k/out/v5_stage1_10k.pt \
  --osu data/vc4k/samples/2166237_4570038/4570038.osu \
  --style 0.257,0.287,-0.586,0.267,-0.104,-0.074,0.093 \
  --modes predicted,zero,oracle --seed 0 --device cuda
```

style sweep（单点示例）：

```bash
python scripts/v5/generate.py \
  --ckpt data/vc4k/out/v5_stage1_10k.pt \
  --osu data/vc4k/samples/2166237_4570038/4570038.osu \
  --out out/style_sweep_10k/jump_2_s0.osu \
  --style 0.257,0.287,-0.586,0.267,-0.104,-0.074,0.093 \
  --cfg-scale 2.0 --seed 0 --device cuda
```

## 8. 15 首 held-out 审计（10k）

### 8.1 设置

- eval15：15 首 held-out 曲，全部不在训练 samples 中
- checkpoint：`v5_stage1_10k.pt`
- 每首 3 个 seed（0/1/2），`temperature=1.0`，`max_hold_beats=32`
- 不传 style（unconditional），plan 使用 predicted，不干预
- 指标复用 `scripts/hpc/audit_compare.py`（rosu_pp star + rows/cells/hold/jack/one-hand/
  repetition/ident_run）
- 生成时遇到 `audio.ogg` 无法解码，V100 安装 ffmpeg 后补齐 3 个缺失文件

### 8.2 结果

以下 `human` 列为同一批 human chart 的均值；`signed/abs/slope` 是 15 首汇总。

| metric | human | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|---:|
| notes | 2867 | 2645 | 2697 | 2637 |
| rows/bar | 11.76 | 11.39 | 12.00 | 11.51 |
| cells/row | 1.566 | 1.484 | 1.427 | 1.436 |
| jack | 0.044 | 0.079 | 0.058 | 0.063 |
| hold | 0.242 | 0.127 | 0.174 | 0.128 |
| density_sd | 4.260 | 4.867 | 4.716 | 4.626 |
| one_hand mean | 2.70 | 4.21 | 3.28 | 4.19 |
| one_hand max | - | 10.4 | 8.4 | 11.0 |
| rep25 | 0.095 | 0.173 | 0.110 | 0.136 |
| rep50 | 0.157 | 0.220 | 0.166 | 0.183 |
| ident_run mean | 4.13 | 6.53 | 5.93 | 7.80 |
| ident_run max | 15 | 16 | 11 | **30** |

| star 指标 | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| signed error | -0.02 | +0.03 | -0.06 |
| abs error | 0.45 | 0.56 | 0.60 |
| corr | 0.87 | 0.85 | 0.81 |
| slope | 0.87 | 0.91 | 0.80 |
| \|err\|>1 | 1/15 | 3/15 | 4/15 |
| \|err\|>2 | 0/15 | 0/15 | 0/15 |

重复模式：

- n-gram repetition warnings：`0/15`（三个 seed 都是）
- tandem repeat：绝对 `0/15`，相对 human `0/15`
- 但 `ident_run >= 8`：human `1/15`，seed0 `4/15`，seed1 `5/15`，seed2 `5/15`
- seed2 最差：`1386965_2864883` ident_run=30，`642016_1361219` ident_run=24

### 8.3 解释

1. **Star 校准整体还可以**：signed 接近 0，abs 0.45–0.60，没有超过 2 星的错误；
   但 slope 只有 0.80–0.91，说明难度跨度被压缩（简单曲偏难、困难曲偏简单）。
2. **重复是当前最大问题**：n-gram/tandem 指标没报警，但存在很长的 identical-chord run；
   `ident_run` 在 4–5 首上超过 human 基线，seed2 出现 30 的极端值。
3. **纹理偏硬**：jack 约是 human 的 1.4–1.8 倍，hold 只有 human 的 0.52–0.72；
   同时 one-hand 在 1–2 首上超过 8 拍。
4. **seed 方差较大**：abs error 0.45–0.60，ident_run max 11–30，说明采样策略需要 guard。
   seed2 的 `1386965_2864883`（ident_run=30）实际是 88 ms 间隔、连续 30 个同一列的
   单键 jack，不是重复 chord loop；`642016_1361219`（24）也是长 `[0,1]` 重复。
5. 与之前 v4a21 的 15 首参考（signed -0.06，abs 0.46，slope 1.04，ident_run 6.3）相比，
   v5 的 star abs 三 seed 均值为 0.54，接近但略差；ident_run 明显更差。
   按 2026-12-09 放宽后的 G1 口径（pretraining gate，不要求 loop 指标 parity），
   这组结果可以算 **G1 provisional pass**；`ident_run` / hold / one-hand 记录为 Stage 3 目标。

### 8.4 结论

- G1 按放宽口径 provisional pass，不再用 `ident_run` 阻塞 Stage 2。
- 长 jack、hold 偏低、one-hand 超限是已知的 Stage 1 弱点，交给 Stage 3 的
  DAgger loop cut + contrastive repetition 处理。
- 按计划进入 Stage 2（plan authority），G2 通过后再做 Stage 3。
- `1386965_2864883` / `642016_1361219` 仍保留为 Stage 3 的案例，不作为当前阻塞项。

### 8.5 本次没有使用的训练信号

10k 是纯 Stage 1 teacher-forced 训练，loss 只有 CE + plan Huber + alignment。
**没有**接入 DAgger self-prefix cut，也**没有** contrastive repetition loss。

这两项目前只存在于 v4 的 [`scripts/hpc/train_self_prefix.py`](../../scripts/hpc/train_self_prefix.py)：
`--self-cuts 6` 会加入随机 cut 和 before/entry/inside/after loop cut，
`--repeat-weight` 使用 `contrastive_repetition_loss` 让 human continuation 的 NLL 低于模型循环 continuation。
v4 的 `selfsp_formal_rep.sbatch` 用过 `--self-cuts 6 --repeat-weight 0.2`，但 v5 还没有端口；
且 v4 的 prefix 生成/损失没有 style/plan/window 条件，不能直接用于 v5。

## 9. 待办

- [x] 上传 eval15，跑 15 首 × 3 seed 的 held-out 审计
- [x] 统计 star signed/abs/slope、`ident_run`、one-hand、hold、repetition warnings
- [ ] 用同一批 eval15 直接跑 v4a21 base，做同条件 no-regression 对比
- [x] 检查 seed2 的 ident_run=30 / 24 两个案例（确认是长单列/双列 jack，不是重复 chord loop）
- [x] 按放宽后的 G1 口径记录 Stage 1；进入 Stage 2（plan teacher 1.0 → 0.5，1,000 步）
- [ ] 若 style 仍不合格，增加 style 监督或更长训练，而不是直接进 stage 2
## 10. Stage 2 plan authority

### 10.1 训练

- 2026-12-09 17:16–17:27 CST，从 `v5_stage1_10k.pt` 初始化（warm load 295 keys，new 0）
- 1000 步，`lr=2e-5`，`accum=4`
- plan teacher probability 1.0 → 0.5（`plan_teacher_steps=1000`）
- `align_start=0.02`，500 步衰减到 0
- 最终 `loss=0.7928`，`align=0.0000`，无 NaN/OOM
- checkpoints：250 / 500 / 750 / 1000；最终 `v5_stage2.pt`

### 10.2 G2 plan probe（进行中）

`2166237_4570038`（mid，10 windows）predicted vs teacher：

| channel | Stage1 10k | Stage2 |
|---|---:|---:|
| rows/bar r | 0.960 | **0.969** |
| cells/row r | 0.220 | **0.320** |
| hold r | -0.691 | -0.634 |
| min_gap r | 0.248 | **0.357** |

生成后的 predicted tracking：

| channel | Stage1 10k | Stage2 |
|---|---:|---:|
| rows/bar r | 0.877 | **0.932** |
| cells/row r | 0.183 | **-0.233** |
| hold r | 0.183 | **0.541** |
| min_gap r | n/a | 0.254 |

`1463567_3006284`（dense，18 windows）predicted tracking：

| channel | Stage1 10k | Stage2 |
|---|---:|---:|
| rows/bar r | 0.927 | 0.907 |
| cells/row r | 0.824 | **0.678** |
| hold r | 0.499 | 0.425 |
| jack r | 0.781 | 0.709 |
| min_gap r | 0.791 | **0.900** |

逐窗口相关系数有升有降：mid 曲 cells/row 变差，dense 曲 cells/row / hold 低于 Stage1。
但 G2 的“produced/plan tracking”看的是水平比，不是逐窗口相关；Stage2 的 rows/cells
水平比在 mid 为 1.03/1.07，dense 为 1.00/0.96，已接近 1。最终判定见 10.4。

### 10.3 G2 审计

- `v5_stage2.pt` 在 eval15 seed0 上生成 15 首，指标对比 Stage1 seed0
- 结果：

| metric | human | Stage1 seed0 | Stage2 seed0 |
|---|---:|---:|---:|
| star signed | - | -0.02 | -0.07 |
| star abs | - | 0.45 | **0.43** |
| star corr | - | 0.87 | **0.91** |
| star slope | - | 0.87 | **0.95** |
| jack | 0.044 | 0.079 | **0.033** |
| hold | 0.242 | 0.127 | **0.218** |
| one_hand mean | 2.70 | 4.21 | **2.68** |
| one_hand max | - | 10.4 | **6.5** |
| ident_run mean | 4.13 | 6.53 | **4.13** |
| ident_run max | 15 | 16 | **9** |
| rep25 | 0.095 | 0.173 | **0.064** |
| repetition warnings | 1/15 | 0/15 | 0/15 |

Stage2 seed0 的 texture 明显回到 human 附近，`ident_run` 也不再出现 30 的极端值。

### 10.4 G2 判定

- predicted vs zero 在 mid 曲：rows/bar 0.596 vs 0.570，cells/row 0.658 vs 0.592；
  dense 曲：0.740 vs 0.715，0.623 vs 0.661。两者确实产生了不同输出。
- predicted 的 produced/plan 水平比：mid rows 1.03、cells 1.07、hold 1.28；
  dense rows 1.00、cells 0.96、hold 1.01。rows/cells 的水平跟踪已接近 1。
- star 和 `ident_run` 没有退化，反而改善。

因此 G2 记为 **provisional pass（seed0）**。仍需注意：mid 曲 cells/row 的逐窗口相关仍弱，
且这里只跑了 seed0；Stage3 的 G3 审计会补 15 首 × 3 seed。
## 11. Stage 3：DAgger + contrastive repetition

### 11.1 实现

- `src/vc4k/v5/selfprefix.py`：v5 专用 self-prefix CE，条件使用 style 和 predicted window plan，
  只对 prefix 之后的 continuation 计 loss；
- `scripts/v5/gen_prefix.py`：用当前 v5 policy 从 mel cache 生成 prefix token 流（无需 audio），
  保存 `heads/states/bars/meter`；
- `scripts/v5/train_self_prefix.py`：
  - 复用 v4 的 `self_pair_row` / `loop_cut_rows` / `row_records`；
  - 50% self-prefix、50% teacher-forced；
  - loop cut：before / entry / inside / after；
  - `contrastive_repetition_loss`，margin 1.0；
  - teacher 半保留 v5 style dropout 和 plan 条件。
- 测试：`tests/test_v5.py` 12 passed。

与完整 PLAN 的差距：self-prefix 半的 `style=None`，没有 style 条件；没有做显式 CFG
unconditional-branch 训练；teacher 子集是 1,200 首而不是全量。

### 11.2 第一次 Stage 3 的规模

- prefix pool：60 首训练曲（4 shards 生成），611 个候选 cut；
- 其中 13 首有 loop/stutter cut；
- loop cut 池：before 31、entry 26、inside 164、after 32；
- teacher 子集：1,200 首（不是全量 1,854；加载全量时容器内存被 kill，改为有界 teacher 集）；
- 这是第一次 Stage 3，规模小于 PLAN 的 1k prefix / 4k–8k 步目标。

### 11.3 训练配置

- checkpoint：`v5_stage2.pt`
- 4,000 步，`accum=4`，`lr=2e-5`
- `self_prob=0.5`，`self_cuts=6`
- `repeat_weight=0.2`，`repeat_song_prob=0.1`，`repeat_margin=1.0`
- `repeat_min_identical=8`
- style/plan dropout 保持
- 启动：2026-12-09 18:27 CST
- 完成：2026-12-09 20:21 CST，最终 `loss=0.2891`
- 速度约 40 步/分钟；checkpoint 每 500 步保存
- `repeat` 项在训练后段基本降到 0，说明 human continuation 已经优于 loop continuation

### 11.4 G3

训练完成后做：

1. 15 首 × 3 seed star/abs/slope
2. `ident_run` / one-hand / hold / rep25
3. 30-song audit 只在 G3 通过后考虑
## 12. G3 审计结果：未通过

Stage3 完成后在 eval15 上生成 15 首 × 3 seed：

| 指标 | human | Stage2 seed0 | Stage3 seed0 | Stage3 seed1 | Stage3 seed2 |
|---|---:|---:|---:|---:|---:|
| star signed | - | -0.07 | +0.11 | -0.14 | -0.13 |
| star abs | - | 0.43 | 0.64 | 0.52 | 0.38 |
| star slope | - | 0.95 | 0.89 | 0.91 | 0.69 |
| \|err\|>2 | - | 0/15 | 1/15 | 0/15 | 0/15 |
| hold | 0.242 | 0.218 | **0.054** | **0.056** | **0.041** |
| ident_run mean | 4.13 | 4.13 | 8.93 | 5.33 | 6.73 |
| ident_run max | 15 | 9 | 25 | 13 | 31 |
| ident_run>=8 | 1/15 | 1/15 | 7/15 | 2/15 | 3/15 |
| one_hand max | - | 6.5 | 16.5 | 32.8 | 10.5 |
| rep25 | 0.095 | 0.064 | 0.142 | 0.070 | 0.125 |
| repetition warnings | 1/15 | 0/15 | 0/15 | 1/15 | 1/15 |

结论：**G3 未通过，而且比 Stage2 明显退化。**

最严重的是 hold fraction 从 Stage2 的 0.218 掉到 0.04–0.06，三个 seed 一致；
同时 ident_run 和 one-hand 变差，seed0 还出现了 1 个 >2 星的错误。

可能原因：

- prefix pool 只有 60 首，self-prefix 分布过窄；
- 4,000 步在 1,200 首 teacher 子集上偏多，可能过拟合；
- `repeat` loss 后段已降到 0，contrast 信号消失，但 self-prefix CE 仍在继续；
- self-prefix 半没有显式 hold/plan 正则，hold 头可能在 own-prefix 分布上退化。

当前处理：

- **保留 `v5_stage2.pt` 作为当前最好 checkpoint，不回退到 `v5_stage3.pt`**；
- 不跑 30 首审计；
- 重新设计 Stage3 前先做小规模对照（更多 prefix、较少步数、较低 lr、逐步监控 hold），
  不直接把这次 4k 步配置再放大。
## 13. Stage 3 失败诊断（控制实验）

为定位 hold 崩溃，跑了小规模对照。所有对照都从 `v5_stage2.pt` 初始化，
用同一批 60 个 prefix / 1,200 首 teacher。

### 13.1 崩溃时间

在 3 首代表曲上生成 step500 / step1000 / step2000 / final：

| checkpoint | hold（3 首） |
|---|---|
| Stage2 | 0.172 / 0.089 / 0.496 |
| Stage3 step500 | 0.040 / 0.083 / 0.023 |
| Stage3 step1000 | 0.017 / 0.006 / 0.008 |
| Stage3 step2000 | 0.017 / 0.005 / 0.108 |
| Stage3 final | 0.085 / 0.168 / 0.035 |

hold 在 **step500 之前就已经崩**，不是 4,000 步过拟合造成的。

### 13.2 去掉 contrast 仍然崩

`repeat_weight=0`、其余相同，跑 500 步；step100 的三首 hold：

```text
0.034 / 0.103 / 0.026
```

contrast 不是唯一原因。

### 13.3 teacher-only 也会漂移

`self_prob=0`（只做 teacher-forced 微调）、100 步、lr2e-5，三首 hold：

```text
0.243 / 0.046 / 0.056
```

说明单纯在 1,200 首 teacher 子集上继续微调，也会让 per-song hold 大幅漂移。

### 13.4 降 lr 到 2e-6 仍然低

`self_prob=0.5`、100 步、lr=2e-6，三首 hold：

```text
0.054 / 0.011 / 0.098
```

比 lr2e-5 好一点，但仍然远低于 Stage2。

### 13.5 当前结论

- 不是 contrast loss 单独造成；
- 不是 4k 步数单独造成；
- 不是单纯 lr 太高；
- teacher-forced hold marginal 没有明显变化（见 13.6），所以不是 hold 头被直接抹掉；
  generation 的 hold 下降更可能是 loop/density 退化后的次生现象。

### 13.6 teacher-forced hold marginal

在 hold 较高的训练曲 `1986830_4127622` 上，用 human prefix 做 teacher-forced forward，
统计每个 note 的 predicted hold marginal：

| checkpoint | actual hold/note | predicted hold/note |
|---|---:|---:|
| Stage2 | 0.087 | 0.284 |
| Stage3 lr2e-6 | 0.087 | 0.281 |

state head 的 hold marginal 基本没变，因此 Stage3 生成谱的 hold 崩溃不是 state 头被直接训练坏，
而是生成过程进入无 hold 的 loop/jack 模式后的结果。下一步应优先查 DAgger 为什么让 loop/jack
分布恶化，而不是只修 hold loss。
### 13.7 prefix corpus 本身已有病态 jack

对 60 个 Stage2 生成的 prefix 计算最长 same-column run：

| corpus | ident_run mean | ident_run max |
|---|---:|---:|
| Stage2 prefix | 6.15 | **52** |
| human | 4.18 | 21 |

prefix 中已经包含比 human 更长的 jack/loop。DAgger 会把这些状态当作训练输入；
即使只用随机 cut（`--no-loop-cuts`）、完全不用 contrast，100 步后仍然出现 ident_run=37。

### 13.8 其他控制

- `--no-loop-cuts`（只用随机 cut，无 contrast）100 步：
  hold `0.094 / 0.144 / 0.314`，ident `37 / 7 / 5`；
  说明 loop cut 不是唯一问题，随机 DAgger 也会放大 prefix 里的病态 jack。
- teacher-only、1,500 首、100 步：
  hold `0.121 / 0.059 / 0.263`；比 1,200 首略接近 Stage2，但仍有漂移。
  所以 teacher 子集不是唯一原因。

### 13.9 修正后的判断

当前证据更支持：**Stage3 的失败主要来自 prefix 数据质量 + self-prefix CE 分布，而不是 contrast loss 或 hold 头代码错误。**
Stage2 policy 自己生成的 prefix 已经带有严重 jack；DAgger 在这些状态上继续训练，
会把病态 pattern 进一步放大。下一步应先过滤 prefix/cut：

- 跳过 ident_run 超过阈值（例如 8 或 12）的 cut；
- 只保留 loop 的 before / entry / correction 点，不训练 loop 内部的长 jack；
- 或在生成 prefix 时加严格 jack guard，再重跑小规模 Stage3。

当前仍以 `v5_stage2.pt` 为最好可用模型，Stage3 相关 checkpoint 仅保留作诊断。
## 14. Stage 2 延长训练扫描（1k → 2k）

从 `v5_stage2.pt`（step 1000）全量 resume，再训练 1,000 步；
`lr=2e-5`，plan teacher 固定 0.5（step > 1000 后 schedule 已饱和），align=0。
在 eval15 seed0 上比较 step1250 / 1500 / 1750 / 2000。

| checkpoint | signed | abs | slope | \|err\|>2 | hold | ident mean | ident max | one_hand max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000（baseline） | -0.07 | **0.43** | **0.95** | 0 | **0.218** | **4.13** | **9** | **6.5** |
| 1250 | +0.25 | 0.62 | 1.08 | 0 | 0.139 | 5.53 | 22 | 6.0 |
| 1500 | +0.47 | 0.75 | 1.11 | 1 | 0.169 | 5.40 | 23 | 5.0 |
| 1750 | +0.13 | 0.43 | 1.05 | 0 | 0.146 | 7.60 | **31** | 17.7 |
| 2000 | +0.25 | 0.77 | 1.25 | 2 | 0.115 | 4.73 | 16 | 6.7 |

规律：

- 1000 步仍是综合最好：abs 0.43、hold 0.218、ident max 9、one-hand max 6.5；
- 继续训练后 signed 变正（整体偏难），abs 变差；
- 1250–1750 的 jack/ident/one-hand 明显变差，1750 出现 ident_run=31、one-hand=17.7；
- 2000 的 star slope 变大，但 signed +0.25、abs 0.77，且有 2 个 >2 星错误。

结论：**Stage 2 不需要延长，保留 step1000 的 `v5_stage2.pt`。**
继续微调会破坏已有的 hold/jack 平衡；下一步应转去做 Stage 2 的 style sweep，而不是加步数。
## 15. Stage 2 style sweep

固定 `v5_stage2.pt`，曲目 `2166237_4570038`，seed 0/1，`cfg_scale` 分别 1.0 / 2.0；
Jumpstream / JackSpeed / Chordjack 从 -2 扫到 +2。

### 15.1 cfg=1.0

`+2 - (-2)` 的 per-seed delta：

| dim | seed | cells/row | chord | hold |
|---|---:|---:|---:|---:|
| Jumpstream | 0 | +0.074 | +0.089 | +0.025 |
| Jumpstream | 1 | +0.108 | +0.104 | -0.038 |
| JackSpeed | 0 | -0.104 | -0.111 | +0.012 |
| JackSpeed | 1 | -0.297 | -0.293 | +0.198 |
| Chordjack | 0 | -0.043 | -0.047 | +0.132 |
| Chordjack | 1 | -0.165 | -0.165 | +0.015 |

### 15.2 cfg=2.0

| dim | seed | cells/row | chord | hold |
|---|---:|---:|---:|---:|
| Jumpstream | 0 | +0.073 | +0.076 | +0.062 |
| Jumpstream | 1 | +0.181 | +0.181 | +0.034 |
| JackSpeed | 0 | -0.151 | -0.147 | +0.047 |
| JackSpeed | 1 | -0.068 | -0.065 | -0.003 |
| Chordjack | 0 | -0.028 | -0.030 | +0.093 |
| Chordjack | 1 | +0.081 | +0.083 | +0.020 |

### 15.3 结论

- **Jumpstream**：两个 seed、两个 cfg 下 cells/row 和 chord 都上升，方向稳定正确；
- **JackSpeed**：两个 seed、两个 cfg 下 cells/row 和 chord 都下降，符合“更多单键 jack、更少和弦”的预期；
  当前这张谱本身 jack 很稀疏，直接 jack rate 接近 0，方向主要由 chord/density 推断；
- **Chordjack**：cfg1 两个 seed 都下降，cfg2 一个下降一个上升，方向仍不稳定，不合格。

产品判断：Stage 2 的 style 控制**部分可用**，Jumpstream 已可演示，Chordjack 还不能承诺。
## 16. 生成谱重新跑 MSD

MSD 8 维为：`Overall, Stream, Jumpstream, Handstream, Stamina, JackSpeed, Chordjack, Technical`。
其中 Overall 是难度，其余 7 维是 style；第一次 style screen 只测了 Jumpstream / JackSpeed / Chordjack 三个。

用 `.tmp/osumania_map_analyser` 的 Etterna 0.72.3 对 24 个 style sweep 生成谱重新跑 MSD，
再按训练 targets 的同一变换（Overall z-score，其余对 Overall 回归后取 residual z-score）归一化：

| cfg | dim | seed | target MSD residual Δ | Overall Δ |
|---|---|---:|---:|---:|
| 1.0 | Jumpstream | 0 | +0.30 | -0.07 |
| 1.0 | Jumpstream | 1 | +0.48 | +0.19 |
| 1.0 | JackSpeed | 0 | +0.92 | -0.01 |
| 1.0 | JackSpeed | 1 | -0.07 | -0.24 |
| 1.0 | Chordjack | 0 | +0.20 | +0.06 |
| 1.0 | Chordjack | 1 | +0.02 | -0.13 |
| 2.0 | Jumpstream | 0 | +0.23 | +0.02 |
| 2.0 | Jumpstream | 1 | +1.13 | +0.15 |
| 2.0 | JackSpeed | 0 | +1.66 | -0.10 |
| 2.0 | JackSpeed | 1 | +0.42 | -0.14 |
| 2.0 | Chordjack | 0 | -0.01 | +0.08 |
| 2.0 | Chordjack | 1 | -0.06 | +0.08 |

结论与 proxy 指标一致：Jumpstream 稳定有效；JackSpeed 在 cfg2 下明显有效；
Chordjack 的 target residual 基本不动，仍不合格。Overall 变化很小，说明这些效果不是单纯改难度。
## 17. 剩余 4 维 style sweep（MSD）

同样固定 `v5_stage2.pt`，曲目 `2166237_4570038`，2 seeds，cfg 1.0 / 2.0；
对生成谱重跑 Etterna MSD，并按训练 targets 的 residual z-score 归一化。
表中是 `+2 - (-2)` 的 target 维度 residual delta。

| cfg | 维度 | seed0 Δ | seed1 Δ | Overall Δ |
|---|---|---:|---:|---:|
| 1.0 | Stream | -0.21 | +0.35 | +0.20 / -0.18 |
| 1.0 | Handstream | +0.34 | -0.39 | +0.02 / +0.13 |
| 1.0 | Stamina | +0.79 | -0.10 | +0.11 / +0.18 |
| 1.0 | Technical | -0.22 | +0.07 | -0.10 / -0.02 |
| 2.0 | Stream | -0.02 | -0.22 | -0.07 / -0.09 |
| 2.0 | Handstream | +0.36 | -0.02 | +0.03 / +0.36 |
| 2.0 | Stamina | **+0.56** | **+1.35** | +0.40 / +0.23 |
| 2.0 | Technical | -0.12 | +0.11 | -0.21 / +0.19 |

### 17.1 完整 7D 状态

| 维度 | 状态 |
|---|---|
| Jumpstream | 可用（cfg1/2、2 seeds 都为正） |
| JackSpeed | 基本可用（cfg2 较强，cfg1 一个 seed 不稳） |
| Chords / Handstream / Stream / Technical | 目前不可用 |
| Stamina | 仅 cfg2 两个 seed 都为正（+0.56 / +1.35），但 Overall 也上升 |

### 17.2 结论

- 完整 7D 中，目前只有 **Jumpstream、JackSpeed、Stamina（仅 cfg2）** 有可复现的 MSD 方向；
- Stream / Handstream / Technical / Chordjack 仍不能承诺；
- Stamina 的 Overall 同向上升，可能混入了整体难度变化，需要换曲复测；
- 单曲 2 seeds 仍是 screening，不是产品级结论。

## 18. 7D style 多曲复测

§16–17 的单曲 screening 有两个问题：只用了 `2166237_4570038` 一首歌，且没有检查
style 变化是否只是把整体难度改高。因此对目前有方向的三个维度
（Jumpstream / JackSpeed / Stamina）做 6 曲 held-out 复测。

### 18.1 设计

- 曲目：从 eval15 选 6 首，覆盖 Overall `-0.61 ~ +1.93`，长度 100–276 s：
  `1602476_3272578`、`1638216_3343805`、`642016_1361219`、`1386965_2864883`、
  `1429714_2943194`、`2019520_5130443`；
- 每首的 style 基线用**该曲 human 谱**的 MSD，经训练同一变换（Overall z-score，
  其余对 Overall 回归取 residual）得到，而不是全局均值；
- 每个维度把对应分量设为 `-2.0 / +2.0`，固定其余 6 维；
- 2 seeds × `cfg_scale` 1.0 / 2.0；共 `6 × 3 × 2 × 2 × 2 = 144` 张谱；
- 全部生成谱用 Etterna 0.72.3 重跑 MSD，再做同一归一化；统计 `+2 - (-2)` 的
  target 维度 residual delta。

### 18.2 cfg=2.0 汇总

| 维度 | seed 正向 | 曲目正向 | mean | median | 去掉最大曲目 | Overall raw Δ |
|---|---:|---:|---:|---:|---:|---:|
| Jumpstream | 10/12 | 6/6 | +1.23 | +1.37 | +1.06 | **-1.34** |
| JackSpeed | **12/12** | 6/6 | +1.29 | +0.87 | +0.78 | +0.69 |
| Stamina | 9/12 | 6/6 | +1.27 | +0.39 | +0.32 | **+3.47** |

`去掉最大曲目` 是去掉该维度绝对值最大的那一首后重新取均值（不是剔除 seed）。

cfg=1.0 对照：

| 维度 | seed 正向 | 曲目正向 | mean | median | Overall raw Δ |
|---|---:|---:|---:|---:|---:|
| Jumpstream | 8/12 | 4/6 | +0.24 | +0.11 | +0.66 |
| JackSpeed | 10/12 | 5/6 | +0.46 | +0.31 | +1.20 |
| Stamina | 9/12 | 5/6 | +1.51 | +0.35 | +1.87 |

cfg1 下三个维度的 median 都只有 +0.1~+0.35，方向不足以跨曲成立；**cfg2 是必要条件**。

### 18.3 cfg=2.0 逐曲 delta

| 曲目 | Jumpstream | JackSpeed | Stamina |
|---|---:|---:|---:|
| 1602476_3272578 | +0.15 | +0.52 | +0.29 |
| 1638216_3343805 | +0.44 | +0.35 | +0.48 |
| 642016_1361219 | +1.17 | +3.85 | **+6.02** |
| 1386965_2864883 | +1.98 | +0.80 | +0.20 |
| 1429714_2943194 | +1.56 | +0.94 | +0.62 |
| 2019520_5130443 | +2.09 | +1.31 | +0.00 |

（每格是该曲 2 seeds 的均值；括号内逐 seed 值见 `.tmp/multisong/analyze2.py` 输出。）

### 18.4 Stamina 的问题

Stamina 表面 6/6 曲目为正，但均值完全由 `642016_1361219` 拉起：该曲两个 seed
分别是 `-0.05` 和 `+12.08`，后者把谱写到 Overall 27.15 MSD（human 19.88）。
去掉该曲后 Stamina 只剩 mean `+0.32`、median `+0.42`，且 Overall raw 仍 `+3.09`。

同时 Stamina 的 crosstalk 不具特异性：

```
cfg2 Stamina  Overall=+0.51  Stream=-0.77  Jumpstream=-1.82  Handstream=-1.34
              Stamina=+1.27  JackSpeed=+0.10  Chordjack=-0.91  Technical=+0.96
```

即提高 Stamina 的同时整体更难、Jumpstream/Handstream 明显下降；这不是干净的
stamina 控制。根因可能是 Etterna 的 Stamina 在 20+ MSD 区间非线性放大，以及
高难曲上 Stage 2 的难度校准本来就有偏差（见 18.5）。

`642016` 的 JackSpeed 也有 `+3.85`（单 seed `+5.81`），但 JackSpeed 去掉该曲后
仍是 5/5 曲目、mean `+0.78`，所以结论不受影响。

### 18.5 生成谱的难度偏差

每首生成谱（全部 24 张）的 Overall 均值 vs human：

| 曲目 | human Overall | 生成均值 | 偏差 |
|---|---:|---:|---:|
| 1602476_3272578 | 11.01 | 9.98 | -1.03 |
| 1638216_3343805 | 13.42 | 14.32 | +0.90 |
| 642016_1361219 | 19.88 | 22.20 | +2.32 |
| 1386965_2864883 | 20.51 | 23.20 | +2.69 |
| 1429714_2943194 | 23.68 | 25.51 | +1.83 |
| 2019520_5130443 | 28.14 | 30.12 | +1.98 |

在这 6 首子集里，除最简单的 `1602476` 外，生成谱平均比 human 难 1.8–2.7 MSD
（子集均值 +1.45）；`642016` 的部分谱甚至到 27 MSD。这是该子集的难度偏差，
不完全是 style sweep 引入的。但 eval15 全量数据表明它**不是全局性偏高**，
而是随曲目散布，见 18.7。

### 18.6 结论

- **Jumpstream：跨曲可用（cfg2）**。6/6 曲目、median +1.37，且 Overall raw -1.34，
  说明是 style 变化而非单纯加难度；
- **JackSpeed：跨曲可用（cfg2）**。12/12 seed 为正、median +0.87，去掉最极端曲目
  仍有 +0.78；代价是 Chordjack crosstalk +1.09；
- **Stamina：仍不可用**。median +0.39、去极值 +0.32、Overall raw +3.47，且
  `642016` 单 seed 出现 +12.08 的崩坏；只能算“方向偏正”，不能承诺；
- cfg1 三个维度都太弱，产品应使用 cfg2；
- eval15 全量显示难度偏差不是全局偏高，而是逐曲散布（§18.7）；这 6 首子集的
  偏差见 §18.5，显式 style 目标的幅度收缩见 §18.8；
- 下一步若继续 style，应先做 absolute-target 校准或对 Stamina 做独立的
  pattern 级验证，而不是继续扫 style 值。

复现：生成脚本 `/root/vc4k_test/v5_multisong/run_multisong.sh`（4 shard），
manifest 在 `/root/vc4k_test/v5_multisong/manifest.tsv`；本地打分/统计脚本
`.tmp/multisong/analyze2.py`。

### 18.7 eval15 的 15 首 MSD 对照（补测）

从 `exports/v5_stage2_eval15_seed0.zip` 取回 15 张 eval15 seed0 生成谱，
重新跑 Etterna 0.72.3，与本地同曲 human MSD 逐首对照。生成条件与 §10.3 相同：
`--style` 未指定，`--difficulty` 取该曲 `meta.json` 的 osu star。

逐曲 Overall（Etterna 0.72.3，raw）：

| 曲目 | human | generated | Δ |
|---|---:|---:|---:|
| 1602476_3272578 | 11.01 | 9.49 | -1.52 |
| 1638216_3343805 | 13.42 | 13.49 | +0.07 |
| 1359424_2813040 | 14.09 | 13.98 | -0.11 |
| 1128596_2357883 | 14.47 | 14.94 | +0.47 |
| 2163301_4562249 | 14.96 | 15.95 | +0.99 |
| 1307846_2711344 | 19.28 | 20.61 | +1.33 |
| 642016_1361219 | 19.88 | 17.19 | -2.69 |
| 415886_901049 | 20.21 | 23.52 | +3.30 |
| 1072867_2245375 | 20.36 | 24.04 | +3.69 |
| 1386965_2864883 | 20.51 | 21.80 | +1.29 |
| 1557840_3182324 | 22.66 | 23.32 | +0.67 |
| 1677199_4399292 | 23.03 | 22.28 | -0.75 |
| 1429714_2943194 | 23.68 | 23.83 | +0.16 |
| 1347618_2790753 | 27.36 | 27.56 | +0.20 |
| 2019520_5130443 | 28.14 | 30.64 | +2.50 |

汇总（raw MSD delta，以及按训练变换归一化后的 z）：

| 维度 | raw mean | raw median | raw 偏高 | z mean | z median | z 偏高 |
|---|---:|---:|---:|---:|---:|---:|
| Overall | +0.64 | +0.47 | 11/15 | +0.09 | +0.07 | 11/15 |
| Stream | +0.47 | +0.15 | 8/15 | -0.03 | -0.12 | 7/15 |
| Jumpstream | -0.12 | -0.11 | 7/15 | -0.48 | -0.26 | 2/15 |
| Handstream | -1.23 | -0.88 | 4/15 | -0.81 | -0.43 | 3/15 |
| Stamina | +0.64 | +0.55 | 10/15 | +0.03 | +0.19 | 11/15 |
| JackSpeed | +0.45 | +0.64 | 10/15 | +0.03 | +0.16 | 8/15 |
| Chordjack | -0.11 | +0.16 | 9/15 | -0.38 | -0.22 | 5/15 |
| Technical | +1.08 | +1.08 | 12/15 | +0.46 | +0.29 | 12/15 |

Overall 的绝对误差 `abs = 1.32`，human/generated 相关 `0.96`、slope `1.10`；
越难的曲子误差越大：最难的 5 首 `abs = 1.57`，最简单的 5 首 `abs = 0.63`。

### 18.8 “指定难度”到底指什么

这里有两个不同的目标，不能混在一起：

1. **生成时的条件**是 osu star（`meta.json` 的 `difficultyrating`），不是 MSD Overall。
   对照 §10.3 的 star 审计，eval15 seed0 的 `signed = -0.07`、`abs = 0.43`、
   `slope = 0.95`，说明模型对真正的输入条件校准是好的；
2. **评估时用的 MSD Overall** 是另一套尺度，没有作为条件传给模型。因此
   “MSD Overall 比 human 高”只能说明两套难度尺度的偏差，不能直接说“高于指定难度”。

对 multi-song 的显式 style 目标，结论更明确：**不是偏高，而是明显向 0 收缩**。
cfg2 下把某一维设成 `-2 / +2` 后，生成谱的实际 residual：

| 维度 | 请求 -2 | 生成均值 | 请求 +2 | 生成均值 | 控制增益 |
|---|---:|---:|---:|---:|---:|
| Jumpstream | -2 | -0.49 | +2 | +0.74 | 1.23 / 4 |
| JackSpeed | -2 | -0.35 | +2 | +0.95 | 1.30 / 4 |
| Stamina | -2 | -0.65 | +2 | +0.62 | 1.27 / 4 |

也就是说 ±2 的目标大约只兑现了 30–33% 的幅度；请求 +2 的 36 张里只有 2 张
达到 +2（都在 JackSpeed），请求 -2 的 36 张里有 33 张高于 -2。方向有效，但
绝对幅度严重不足。

这解释了为什么 §18.2 的 ±2 delta 只有 +1.2 左右，而不是 +4：模型学到的是
“方向”，不是“目标值”。如果产品需要精确的 MSD style 档位，需要显式的
absolute-target 校准（例如对 style 输出做 gain 校正，或直接回归 MSD 目标），
而不是继续加大 style 输入。

### 18.9 七维 style 的偏移与增益

eval15 生成时没有传 `--style`（`style=None`，模型用 learned unknown），所以
§18.7 的 7 维 delta 是“无条件先验 vs human”，不能当作 style 目标的校准误差。
能测 style 校准的只有 multi-song：每张谱都传了完整 7 维，其中一维设 ±2，
其余 6 维设该曲 human 基线。按请求值逐维比较（cfg2）：

| 维度 | 样本 | 请求均值 | 生成均值 | signed | abs | slope | corr |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stream | 72 | +0.38 | -0.41 | -0.80 | 1.00 | 0.44 | 0.46 |
| Handstream | 72 | +0.72 | +0.27 | -0.44 | 0.79 | 0.27 | 0.19 |
| Technical | 72 | +0.09 | +0.44 | +0.35 | 0.62 | 0.24 | 0.11 |
| Chordjack | 72 | -0.46 | -0.32 | +0.15 | 0.55 | 2.00 | 0.36 |
| Jumpstream | 48 | +0.33 | +0.02 | -0.31 | 1.07 | 0.17 | 0.16 |
| JackSpeed | 48 | -0.49 | +0.61 | +1.11 | 1.17 | -0.51 | -0.17 |
| Stamina | 48 | +0.43 | +0.42 | -0.01 | 0.36 | 0.51 | 0.37 |

前四维在所有 72 张里都只作为基线传入，因此它们的 signed 就是纯偏移；
Jumpstream / JackSpeed / Stamina 只统计 48 张未受控样本。

统计口径：`x` 是 manifest 里的请求值，`y` 是生成谱重打分后的归一化值；
slope 为 OLS 斜率，corr 为 Pearson 相关。前四维的 72 个点来自 6 首 × 3 种受控
维度 × ±2 × 2 seeds，每首的 base 重复 12 次，因此**有效独立样本只有 6 首**，
slope/corr 只作描述，不应当作显著性检验。受控维的 gain 另算：
`(mean(y|+2) - mean(y|-2)) / 4`。

另需注意：受控维用的是**绝对 ±2**，不是 `base ± 2`。例如 `642016` 的 human
Jumpstream 基线是 -2.13，请求 -2 时几乎等于基线，请求 +2 则相对基线偏移 4.13。
这会让基线本身极端的曲目对比区间不对称。

结论：

- **Overall 没有全局偏移**（+0.09 z），这点成立；
- **七维不是“基本无偏移”**：Stream 低 0.80 z、Handstream 低 0.44 z、
  Technical 高 0.35 z；JackSpeed 在基线样本上高 1.11 z，且 slope 为负，
  说明它主要不是跟随目标，而是跟着歌曲/seed 走；
- 所有维度的 slope 只有 0.2–0.5（Chordjack 的 2.0 由窄范围和离群点造成，
  corr 仅 0.36），corr 仅 0.1–0.5：**模型对 7 维的绝对幅度和排序都弱**，
  不只是极端值被压缩。

## 19. MSD style 标签的归一化

`--style` 的 7 个值不是 raw MSD，也不是把 8 维各自独立标准化。构造分两步，
统计量全部来自 **1500 首有 MSD 标签的训练曲**（不是 eval15，也不是逐曲）：

1. **Overall**：对 raw Overall 做 z-score，
   `z_O = (O - 15.1284) / 6.7478`；
2. **7 个 style 维**：先用训练集拟合 `raw_j ~ a_j * O + b_j`，取残差
   `r_j = raw_j - (a_j * O + b_j)`，再除以该残差的训练集标准差：
   `z_j = r_j / sd_j`。

回归系数与残差 sd：

| 维度 | a | b | sd |
|---|---:|---:|---:|
| Stream | +0.7970 | +0.7792 | 1.5152 |
| Jumpstream | +0.8760 | +0.4661 | 1.4363 |
| Handstream | +0.8492 | -2.5449 | 2.1925 |
| Stamina | +0.9694 | -0.2435 | 0.6910 |
| JackSpeed | +0.6473 | -1.6444 | 1.2748 |
| Chordjack | +0.7650 | -1.4625 | 1.5885 |
| Technical | +0.9095 | +0.8546 | 1.0925 |

所以 `z_j = 0` 表示“该维正好等于这个 Overall 的预期值”，`z_j = +1` 表示
“比同等 Overall 的预期高 1 个 residual SD”。不同维的 `+1` 对应不同的 raw MSD
幅度；例如 Stamina 的 sd 只有 0.69，Technical 是 1.09，不能横跨维度直接比较。

例：`642016_1361219` 的 human raw Jumpstream 是 14.82，Overall 是 19.88。
预期 `0.8760 × 19.88 + 0.4661 = 17.88`，残差 `14.82 - 17.88 = -3.06`，
除以 sd 1.4363 得 `-2.13`，即 manifest 里的 `-2.1318`。

两个容易混淆的点：

- 7 维标签**不包含 Overall**；训练时 8 列 `msd` 会丢掉第 0 列（`load_style_targets`）；
- 模型实际接收的 `--difficulty` 是 **osu star**（`meta.json` 的 `difficultyrating`），
  不是 MSD Overall，也没有用上面的 MSD 统计量归一化。MSD Overall 只用于
  residual 构造和评估。
