# 模型与备份清单

数据截止：2026-12-10。权重不进入 git；本地备份在 `exports/models/`（被 `.gitignore` 忽略），
HPC 备份在 `vc4k/backups/2026-12-10/models/`。

## 选定的模型

| 文件 | 角色 | 参数 | 训练 | 本地 | HPC |
|---|---|---:|---|---|---|
| `v5_stage2.pt` | **当前最佳生成模型** | 18,629,754 | v5 stage1 10k + stage2 1k | `exports/models/v5_stage2.pt` | `vc4k/backups/2026-12-10/models/v5_stage2.pt` |
| `v7_stage2_8k_step400.pt` | v7 最佳完整 eval15 checkpoint（实验用） | 18,630,778 | 8k stage1 8k + stage2 step400 | `exports/models/v7_stage2_8k_step400.pt` | `vc4k/backups/2026-12-10/models/v7_stage2_8k_step400.pt` |
| `v7_stage1_8k_step8000.pt` | v7 stage2 的父 checkpoint（复现用） | 18,630,778 | 8k stage1 10k，step8000 | `exports/models/v7_stage1_8k_step8000.pt` | `vc4k/backups/2026-12-10/models/v7_stage1_8k_step8000.pt` |

## SHA256

```text
754d6d23b76ef2b70e6c565ae041051fad1d9beadb6c128195f9a1d1713eb0dc  v5_stage2.pt
dbd65893f072c2a9acd9bcf19a9738ec39a9be0ec60f10c518b745ea34054dc1  v7_stage2_8k_step400.pt
b9bbeb25d201b8478a13857a1be1fe856639858d1aaeb496bdeb5513344b16b3  v7_stage1_8k_step8000.pt
```

## 口径

- v5：osu star + 7 维 normalized MSD style；style 入口是 residual-z。
- v7：osu star + 8 维 style；第 8 维是 `hold_notes / total_notes * 5`。
- v7 stage2 400 在完整 eval15 上仍差于 v5 stage2；保留它是为了复现实验和对照，不作为生产模型。

## 恢复

```bash
# 本地产品 CLI
PYTHONPATH=src python -m vc4k generate --ckpt exports/models/v5_stage2.pt \
  --audio song.mp3 --bpm 155 --offset-ms 0 --star 4.0 --out song.osz

# HPC 备份（在 HPC 上）
ls vc4k/backups/2026-12-10/models/
```