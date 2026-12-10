# v7：8k + 8 维 style

## 目标

在 v5 模型/归一化/masking 基础上，只改变：

1. 数据集从 1.5k 扩大到 8k；
2. style 从 7 维扩到 8 维，新维度为 hold ratio；
3. all-blank style 概率从 10% 提高到 20%。

## 接口

- 难度：osu star（`--difficulty`）
- style 顺序：
  `Stream, Jumpstream, Handstream, Stamina, JackSpeed, Chordjack, Technical, HoldRatio`
- 前 7 维：v5 normalized residual-z
- HoldRatio：`hold_notes / total_notes`，raw 0–1，模型输入乘 5

## 目标表

`v7_targets.npz`：

- `msd`: (8000, 8)，Overall z + 7 维 residual z
- `hold`: (8000,)，raw hold ratio
- `hold_scale`: 5.0
- `hold_rows`: 行级 hold 比例，备用
- 统计量在 8k 上重估

## 模型

- v5 代码，无 v6 CFG 修改
- 参数量 18,630,778
- StyleConditioner `n_dims=8`
- 初始化：v4a21 backbone warm start，style head 新建 zero-init

## Masking

- independent masking
- `style_dim_dropout=0.25`
- `style_dropout=0.2`
- 实测 all-blank 20.1%，平均保留 4.79/8

## 训练

两段：

1. 0 → 2,000：`align_start=0.1`，decay 2,000
2. 2,000 → 10,000：resume，`align_start=0.01`，实际 step 2001 起 align=0

超参：

- lr 5e-5
- accum 4
- band 16 / enc_band 64
- plan_weight 1.0
- plan_teacher_prob 1.0
- plan_dropout 0.1
- seed 0
- 每 500 / 1,000 步保存

启动脚本：`run_v7_stage1.sh`

## Stage 2

- 从 `v7_stage1_8k_step8000.pt` 初始化（8k stage1 中综合最好）
- 总长 2,000 步，每 200 步保存
- `lr=2e-5`，`accum=4`
- plan teacher 1.0 → 0.5，前 1,000 步完成
- `align_start=0.02`，decay 500
- style 配置与 stage1 相同：independent mask、`style_dim_dropout=0.25`、`style_dropout=0.2`
- 启动脚本：`run_v7_stage2.sh`
- 先评估 step1000 / step2000 的 3 首 base

## 检查

- 8k 样本与 mel 均为 8000
- target 8000，无重复、无 NaN
- 7 维 normalized std=1
- hold*5 std=0.747
- loader 第 8 维 = raw hold * 5
- smoke 训练、resume、8 维生成均通过
