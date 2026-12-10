# v7 结果

评估口径：3 首 held-out，seed0，8 维 style 全 blank，Etterna 0.72.3。

## Stage 1

| 模型 | star abs | MSD abs | hold | ident 均值/最大 | one-hand 均值/最大 | rep25 |
|---|---:|---:|---:|---:|---:|---:|
| human | - | - | .262 | 3.3 / 5 | 1.1 / 1.2 | .033 |
| v5 stage1 | .29 | 1.42 | .122 | 5.0 / 7 | 3.2 / 6.0 | .103 |
| v6 stage1 8k | .22 | 1.09 | .123 | 3.3 / 4 | 2.8 / 6.0 | .061 |
| v6 stage1 10k | .31 | .92 | .208 | 3.0 / 5 | 1.5 / 2.0 | .104 |
| v7 stage1 8k | .23 | 1.11 | .106 | 2.7 / 4 | 1.7 / 2.0 | .050 |
| v7 stage1 10k | .42 | 2.01 | .090 | 7.0 / 16 | 2.3 / 4.5 | .107 |

v7 stage1 8k 优于 v5 stage1；与 v6 stage1 8k 大致持平，tradeoff 在 hold/ident/one-hand 与 rep。

## Stage 2

从 v7 stage1 8k 初始化，2,000 步，plan teacher 1.0→0.5 前 1,000 步完成。

| 模型 | star abs | MSD abs | hold | ident 均值/最大 | one-hand 均值/最大 | rep25 |
|---|---:|---:|---:|---:|---:|---:|
| v7 stage1 8k | .23 | 1.11 | .106 | 2.7 / 4 | 1.7 / 2.0 | .050 |
| v7 stage2 1k | .71 | 2.86 | .137 | 3.0 / 4 | 19.8 / 55.2 | .089 |
| v7 stage2 2k | .21 | .95 | .143 | 3.0 / 3 | 2.5 / 4.0 | .084 |
| v5 stage2（参考） | .27 | 1.11 | .241 | 3.3 / 5 | 2.5 / 3.7 | .053 |

结论：

- step1k 明显退化，`1429714` 出现 one-hand 55.2 的异常长手序；
- step2k 恢复并改善 star/MSD/hold，但 repetition 和 one-hand 变差；
- v7 stage2 2k 仍没有超过 v5 stage2，主要差在 hold 和 rep25；
- 若要继续，应用 step2k，不要用 step1k。