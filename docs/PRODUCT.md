# VC4K 产品接口（v5 stage2）

当前是本地 GPU 形态：FastAPI 服务跑在 V100 上，本地通过 SSH 隧道访问，不暴露公网。
Web 页面文案为英文；服务默认加载 v5 stage2。

## CLI

安装可选 Web 依赖不是 CLI 必需的；在 repo 根目录直接运行：

```bash
PYTHONPATH=src python -m vc4k generate \
  --audio song.mp3 --bpm 155 --offset-ms 3292 --star 3.46 \
  --out song.osz
```

模式 B：

```bash
PYTHONPATH=src python -m vc4k generate \
  --osu map.osu --star 3.46 --out map.osz
```

默认 checkpoint 是 `exports/models/v5_stage2.pt`；V100 上建议显式传：

```bash
--ckpt /root/vc4k/repo/data/vc4k/out/v5_stage2.pt
```

常用选项：

- `--seed`
- `--temperature`
- `--top-k`
- `--style "_,_,_,_,_,_,_"`（高级）
- `--no-repair-min-gap`
- `--min-gap-ms`
- `--bar-gate 0.5`：非空小节在行位置达到小节长度的这个比例之前不允许 BAR 提前收尾；
  `0` 关闭。默认 `0.5`（至少补一行到小节后半段）。
- `--bar-gate-min-rows 1`：小节已有多少行才启用门控。默认 `1`。
- `--json`

## Web 面板

安装 Web 依赖：

```bash
pip install -e '.[web]'
```

在 V100 上启动：

```bash
cd /root/vc4k/repo
source /root/miniconda3/bin/activate base
export PYTHONPATH="$PWD/src"
export VC4K_CHECKPOINT=/root/vc4k/repo/data/vc4k/out/v5_stage2.pt
uvicorn vc4k.web:app --host 127.0.0.1 --port 8000
```

本地开隧道：

```bash
ssh -F /dev/null -i ~/.ssh/id_ed25519 -p 17228 \
  -L 8000:127.0.0.1:8000 root@region-46.seetacloud.com
```

浏览器打开 `http://127.0.0.1:8000`。

## 两种输入

- 音频模式：恒定 BPM + offset；从音频开头（timing 的 bar 0）开始生成；
- 源谱模式：上传 .osz，或同时上传 .osu 和对应音频；复用源谱 timing/audio，
  从音频开头开始生成，只覆盖 star/metadata。

变 BPM 请使用源谱模式。

## 接口行为

- 上传上限 50 MB；
- 单 worker 队列，一次一个生成任务；
- 长曲会明显更慢：162 秒、145 bars 的谱面约需 2–3 分钟；Web 会显示当前阶段和已用时间；
- `.osz` 输出会包含真实 MP3（Opus 等会转码）；
- 返回 requested star、estimated star 和 gap repair 报告；
- 默认启用同列最小间距修复。
- 默认启用“早退 BAR 门控”：如果模型在一个已经有音符的小节前半段就输出 BAR，
  解码器会屏蔽 BAR，让模型沿用当前小节的节奏继续输出行，直到越过中点；不会清空前半段，
  也不会直接跳到中点。空小节（真正的休息段）不受影响。真正的安静休息段也可能被补行；
  如果不想要这个行为，把 `--bar-gate` 设为 `0`。

style 参数目前只有 Jumpstream / JackSpeed 在多曲上有稳定方向；其余维度是实验性的，
不建议暴露给普通用户。

## API

```text
POST /api/jobs              multipart
GET  /api/jobs/{id}         状态/结果
GET  /api/jobs/{id}/download
GET  /api/health
```

## 当前限制

- 没有鉴权，只适合 SSH 隧道；
- 单 GPU 单任务；
- 生成任务异常后不会再自动重试；
- `.osz` 内有多张难度时，当前取排序后的第一张 `.osu`；难度选择器待做；
- style 入口是实验性参数，不建议暴露给普通用户；
- 模型训练数据为 1.8k 谱，不是完整 16.4k 语料，极难曲和罕见曲风可能不稳。
