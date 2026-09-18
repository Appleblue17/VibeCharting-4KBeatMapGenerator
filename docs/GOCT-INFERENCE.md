# Running GOCT inference (Stage 0)

> Practical how-to for manually running the **GOCT reference model** on a single
> song. Stage 0 is a reproduction of the closest prior work, not our own model —
> see `DEVELOPMENT-LOG.md` for the results and the compatibility notes.

The entry point is `goct/infer.py`, run as a module from the project root with `PYTHONPATH=src`
(so `goct` is on the path and it can import the shared `vc4k` parser). Stage 0 is fully separate
from our code and from our environment (`scripts/setup_env.sh` -> `.venv`).

---

## 1. One-time setup

### 1.1 Environment

GOCT runs in its own virtualenv (independent of the project environment, `.venv`):

    bash goct/setup_env.sh
    source .venv-goct/bin/activate

This creates `.venv-goct` with Python, CPU-only PyTorch, and the audio stack. It
installs nothing system-wide.

### 1.2 Checkpoint

The released checkpoints are a ~287 MB zip on Google Drive. Download and extract
just the `mel` model (the one trained on osu!mania with action tokens):

    .venv-goct/bin/gdown "https://drive.google.com/uc?id=1d6J7Mtgdvx3ecqrK6K3Eakj136QR2S_9" -O data/goct_ckpts.zip
    cd data && unzip -o goct_ckpts.zip "mel/*" -d goct_ckpts && cd ..

Result:

    data/goct_ckpts/mel/0.0002_and_32/ckpt_epoch_9.pth   # default --ckpt

`mel/ckpt_epoch_9.pth` is also extracted; the `0.0002_and_32` one is used by default.

### 1.3 A song

You need a folder containing:

| File | Required | Notes |
|---|---|---|
| `<name>.osu` | yes | osu!mania 4K (`Mode: 3`, `CircleSize: 4`); **`[HitObjects]` may be empty** |
| the audio file named in the `.osu`'s `AudioFilename:` line | yes | any format `soundfile` can read (mp3 / ogg / wav / opus) |
| `meta.json` | no | only used by the fetcher; inference does not read it |

The folder name is used as the song id in output filenames.

The `.osu` must contain `[TimingPoints]` (BPM / offset / meter) and the
`[General]` `AudioFilename`. **An empty `[HitObjects]` section is the intended way
to generate a brand-new chart** — the notes you leave out are never used.

**Format version.** osu!(stable) writes `osu file format v14` and osu!(lazer) writes
`v128`; both are accepted (a UTF-8 BOM is tolerated too). GOCT's own parser understands
only `v14`, so a `v128` source is transparently copied to a temporary `v14` file for
preprocessing alone — the notes never reach the model, so this does not affect the result.
The rendered chart keeps the source's version, so a `v128` source produces a
lazer-ready chart; pass `--format-version 14` to force a stable-compatible file.

**Why the `.osu` is needed — and why it is not a leak.** The model never sees the
chart: its input is the log-mel spectrogram plus **one difficulty scalar**. The
`.osu` is used only to obtain three things:

- **timing** (BPM / offset / meter), needed to beat-align the audio and place notes;
- **`difficulty_fine`**, which GOCT's `osu_to_ddc` looks up in a *bundled ranked-map
  library* keyed by beatmap ID (falling back to `2.00` for maps it does not know — so
  an unseen song is conditioned on a default, not on its real rating);
- **ground-truth notes**, used *only* to compute the F1 score.

So a true "audio in, chart out" run only needs **audio + timing + a chosen target
difficulty**. The harness reads all three from an `.osu`, and leaving `[HitObjects]`
empty is fully supported: it then takes a **timing-only** path, generates a full chart,
and reports `F1 n/a` because there is nothing to score. Since the difficulty lookup
falls back to `2.00` for an unknown beatmap ID, pass `--difficulty` to set the target
explicitly.

To grab a few ready-made samples from the HuggingFace dataset instead:

    python3 goct/fetch_samples.py --count 10

which writes `data/goct_samples/<setid>_<beatmapid>/` with the `.osu`, the audio,
and a `meta.json`.

---

## 2. Run inference for one song

Always run from the repository root, with `PYTHONPATH=src`:

    PYTHONPATH=src .venv-goct/bin/python -m goct.infer \
        --osu "data/goct_samples/255431_610383/610383.osu" \
        --dump-dir data/goct_out

Everything runs on CPU by default. Useful flags:

| Flag | Default | Meaning |
|---|---|---|
| `--osu PATH` | — | run a single `.osu`. If omitted, all `*/*.osu` under `--samples` are run. |
| `--samples DIR` | `data/goct_samples` | directory to glob when `--osu` is not given |
| `--ckpt PATH` | `data/goct_ckpts/mel/0.0002_and_32/ckpt_epoch_9.pth` | checkpoint to load |
| `--device` | `cpu` | `cpu` or, with CUDA and the device patch, `cuda` |
| `--max-windows N` | all | generate only the first N two-beat windows (fast smoke test) |
| `--limit N` | all | cap the number of songs when globbing a directory |
| `--difficulty X` | the chart's own | override the difficulty conditioning value (use this for a notes-less chart) |
| `--format-version N` | the source's | force the rendered `.osu` version (`14` for stable, `128` for lazer) |
| `--dump-dir DIR` | none | write generated + reference tokens, one JSON per song |
| `--render-dir DIR` | none | write a rendered `.osu` per song |
| `--osz-dir DIR` | none | package rendered charts as importable `.osz` files |

Expected console output (one line per song):

    loaded checkpoint on cpu
    ginkiha - EOS -INFINITE EDIT- [255431_610383]  fine=2.49 windows=246  P=0.9374 R=0.8278 F1=0.8792

`P`, `R`, `F1` are GOCT's onset micro-metrics: for every 1/48-beat slot the
evaluator asks whether *any* key has an event, then aggregates true/false
positives and negatives over all slots and songs.

---

## 3. What is produced, and where

For an input at `data/goct_samples/<setid>_<bid>/<bid>.osu`:

| Output | Location | Content |
|---|---|---|
| DDC intermediate | next to the `.osu`: `<bid>.osu.json` | GOCT's parsed chart: notes, BPMs, offset, difficulty, audio path |
| Beat→sample map | next to the `.osu`: `<bid>.osu.json.beat.json` | one `(beat, sample)` row per 1/48 beat (mel frame alignment) |
| Token dump | `--dump-dir/<folder>.json` | metrics plus the **generated** and **reference** token sequence for every window |
| Console line | stdout | `fine` difficulty, window count, precision/recall/F1 |
| Rendered chart | `--render-dir/<folder>.osu` | a playable `.osu` built from the generated tokens |
| Importable archive | `--osz-dir/<folder>.osz` | zip of the rendered chart + its audio, ready to import |

Rendering (`goct/render.py`) copies every non-`[HitObjects]` section (General,
Metadata, Difficulty, Events, TimingPoints) from the source `.osu` and writes new hit
objects from the generated tokens. Unlike GOCT's `gen_to_beatmap_all.ipynb`, it works
from the token structure directly rather than parsing console logs, and it decodes
columns in the **encoder's own** combination order — the notebook's helper reverses the
base-3 digits and so does not invert its encoder, which mirrors the columns.

One ambiguity is inherent to GOCT's format: the encoder maps a hold-end to the same
value as a tap (`replace('3','1')`), so a hold is reconstructed as *state 2 opens,
the next non-zero event on that column closes*. This is exactly the ambiguity our own
tokenizer removes by keeping an explicit `hold-tail`.

The two intermediate files are cached: they are reused on the next run. To force
regeneration, delete them (the module also supports a `force` argument).

---

## 4. Reading the token dump

Each window is a token sequence over GOCT's 178-token vocabulary:

| Token | Meaning |
|---|---|
| `0–95` | time token: offset within the two beats, in 1/48-beat units |
| `96` | beat separator |
| `97–176` | chart token: the 4 keys' states as a base-3 number (80 non-empty combinations) |
| `177` | bar / padding / end-of-sequence |

`reference` is the ground truth, `generated` is the model's output, both aligned
per two-beat window. A window whose reference is all `177` has no notes, and if the
model also emits nothing its `F1` contributes `0/0`, which is reported as 0.

---

## 5. Notes and gotchas

- **Empty early windows are normal.** Intro sections often have no notes; GOCT's own
  bundled `generated.zip` logs show the same empty output. Do not read a low
  `--max-windows` result as a failure — score a full song or a song known to start
  with notes.
- **Speed.** A full song is ~30 s on CPU (246 windows, 8.9 M parameters). No GPU needed.
- **Wrong model class is a silent-ish failure.** The released `mel` checkpoint was
  trained with `conf/model/finediffdecoderprelnbipast.yaml` (`GorstFineDiffInDecoderInput`
  + `bidirectional_past_context: True`), not the plain `mel.yaml` entry. Loading the
  `...Timing` variant has matching parameter shapes but a different forward, and
  output collapses to immediately emitting `177`.
- **`--difficulty` is applied on every run.** It is deliberately *not* baked into the
  cached `.osu.json`, so changing it always changes the output (on one test song: 233 notes
  at `1.0` versus 1810 at `7.0`). An earlier build only applied it while building the cache,
  so it looked like the flag did nothing; if your cache was written by that build it may hold
  a stale override — delete the `.osu.json` to recover the chart's own difficulty.
- **Re-cloning GOCT needs the device patch re-applied:** `python3 goct/patch_cpu.py`.
- **No system packages are installed** by any of these steps; everything lives in
  `.venv-goct` and `data/` (both git-ignored).
---

## 6. Importing into osu!

osu! does not import a bare `.osu`; it imports **`.osz`**, which is just a zip
containing the chart plus its audio (and optionally a background and hitsounds).
`--osz-dir` writes one:

    PYTHONPATH=src .venv-goct/bin/python -m goct.infer \
        --osu data/goct_samples/empty_test/chart.osu --difficulty 3.2 \
        --osz-dir data/goct_osz

The archive holds the rendered chart and the audio it references. `BeatmapID` and
`BeatmapSetID` are stripped from the chart, so importing a generated map cannot be
confused with, or overwrite, the source map it was derived from.

**Audio is checked and transcoded.** The HuggingFace `compressed` variant stores
**Ogg Opus** while naming every file `.mp3`, and osu! **stable cannot decode Opus** —
imported as-is the chart is completely silent. Packaging therefore inspects the actual
container and, when it is not an MP3, transcodes to a real MP3 with `ffmpeg` and
rewrites the chart's `AudioFilename` to match. The file grows in the process (Opus
64 kbps → MP3 192 kbps). `ffmpeg` must be on `PATH`; otherwise packaging raises an
error rather than silently producing a muted chart.

**osu! (stable, under Wine / Lutris / Bottles)**

- Double-click the `.osz`, or drag it onto the game window, or
- copy it into the `Songs` folder and restart. That folder lives inside the Wine
  prefix, typically `~/.wine/drive_c/users/<you>/AppData/Local/osu!/Songs`, or wherever
  your wrapper maps the install.

**osu!lazer (native Linux)**

- Drag the `.osz` onto the window, or use File > Import.
- Maps are stored under `~/.local/share/osu/Songs` (or your configured data directory).

**Manual folder install** works in both: put a folder containing the `.osu` and its
audio into `Songs` and restart the game.

One caveat: the chart's `Version` (difficulty name) is copied from the source, so if
the original map is also installed you will see two maps with the same name. Edit
`Version` in the `.osu` to tell them apart.
