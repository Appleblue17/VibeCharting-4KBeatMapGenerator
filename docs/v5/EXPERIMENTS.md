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

## 7. 待办

- [ ] 上传 eval15，跑 15 首 × 3 seed 的 held-out 审计
- [ ] 统计 star signed/abs/slope、`ident_run`、one-hand、hold、repetition warnings
- [ ] 审计通过后再决定是否启动 stage 2（plan teacher 1.0 → 0.5，1,000 步）
- [ ] 若 style 仍不合格，增加 style 监督或更长训练，而不是直接进 stage 2