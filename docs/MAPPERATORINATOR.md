# Mapperatorinator reproduction and comparison (next phase)

Status: **plan / not started.** The original goal is to "match or beat Mapperatorinator on
playability and quality", and that has never been measured. Everything so far is our model against
human charts. This is the missing bar.

## What Mapperatorinator is

- Repo: github.com/OliBomby/Mapperatorinator (OliBomby). A multi-model framework that turns a
  spectrogram into a fully featured osu! beatmap for all gamemodes, including mania.
- Built on osuT5 (github.com/gyataro/osuT5) and osu-diffusion (github.com/OliBomby/osu-diffusion).
- Trained on the same WebDataset we use, project-riz/osu-beatmaps (plus osu-beatmap-tags).
- V32 weights: HuggingFace OliBomby/Mapperatorinator-v32, with a diffusion position-refinement
  checkpoint OliBomby/osu-diffusion-v2 (configs/inference/v32.yaml).
- Inference CLI (Hydra overrides) supports: gamemode (3 = mania), difficulty (star rating),
  keycount (4), hold_note_ratio, scroll_speed_ratio, beatmap_path + in_context=[TIMING], seed,
  output_path, export_osz. Web GUI and interactive CLI also exist.

## Why this is a fair comparison only if we control these

| Factor | Our model | Mapperatorinator | How we match |
|---|---|---|---|
| Input | beat-aligned log-mel from the same audio | log-spectrogram from the same audio | use the same audio files |
| Timing | inherited from the reference .osu | derived, or taken from beatmap_path | pass beatmap_path + in_context=[TIMING] |
| Difficulty | meta.json difficultyrating | difficulty=<same star rating> | same value |
| Length | whole-song one pass | windowed with lookback/lookahead | let it run whole-song |
| Sampling | temperature 1.0, seed 0 | temperature 0.9, top_p 0.9, seed | run several seeds and report the spread |
| Output | .osu / .osz | .osu / .osz | both scored by the same scripts |

Hard confound to state explicitly: both systems trained on project-riz/osu-beatmaps, so our
"held-out" 30 songs are held out from **our** training, not necessarily from Mapperatorinator's.
The v32 model may have seen them. Treat any win as suggestive, not proof; also run the comparison on
a handful of songs that are clearly outside the common dataset if one can be found.

## Setup on the cluster (planned)

Resource limits are real, so use a separate venv and keep it off the training environment.

1. Clone to the home filesystem (192 T free):
       cd ~
       git clone https://github.com/OliBomby/Mapperatorinator.git mapperatorinator
2. Python: the README asks for 3.10 (later versions may be incompatible). The cluster login node has
   system Python 3.8.10 and our training venv is 3.11.9. First try a 3.10 venv if a module is
   available; otherwise try 3.11 and pin requirements.
3. Dependencies (requirements.txt): torch, torchaudio, transformers 4.57.3, hydra-core, lightning,
   nnAudio, rosu-pp-py, torchcodec, peft, datasets, flask, pywebview, etc. ffmpeg must be on PATH.
4. Weights: download on the login node with the mirror that already works here:
       export HF_ENDPOINT=https://hf-mirror.com
       huggingface-cli download OliBomby/Mapperatorinator-v32
       huggingface-cli download OliBomby/osu-diffusion-v2
   (hf-mirror.com returns HTTP 200 from the login node; huggingface.co is unreliable.)
5. Smoke test: one short song, gamemode=3 keycount=4, on a GPU via sbatch.

## Inference command for the benchmark (draft)

Per held-out song (folder = <setid>_<bid>, osu = its reference chart):

    python inference.py \
        audio_path="'"$PWD'/data/vc4k/samples/<id>/song.mp3'" \
        output_path="'"$PWD'/mapperatorinator_out/<id>'" \
        beatmap_path="'"$PWD'/data/vc4k/samples/<id>/<bid>.osu'" \
        in_context=[TIMING] \
        gamemode=3 keycount=4 difficulty=<meta.difficultyrating> \
        seed=0 export_osz=true

Repeat for seeds 0-2 to measure the spread. Score every output with the same held-out list and the
same metric code.

## Metrics to run on the Mapperatorinator outputs

- corr(rows/bar, bar energy), row ratio, quiet fraction, per-bar correlation: identical definitions
  to our benchmark.
- pattern_report: rows/bar, notes/row, jack_frac, hold_frac, max_hold, onset_pct.
- Human reference on the same songs is already in the report.
- Listening / playtest by the user, at matched difficulty (the deciding metric).

**Tool gap:** audio_alignment_report.py currently only scores model checkpoints, not arbitrary .osu
files. Before the comparison we need a small scorer that takes a .osu plus the song audio (or a
cached mel) and emits the same corr/ratio/quiet. Plan: add a --chart name=path.osu mode to
audio_alignment_report.py (reuse chart_metrics from pattern_report) or a new scripts/score_chart.py.
This is a prerequisite, not part of the model work.

## Comparison protocol

1. Dump the exact 30 held-out folders from the same selection used by eval_globs.sbatch
   (val_folders(charts=30, limit=10000, seed=0, top_n=10000, rank_by=playcount)).
2. Generate our 15k output and Mapperatorinator V32 outputs for those songs at the same
   difficulty, seed 0 (our seed) and seeds 0-2 (theirs).
3. Score all with the new scorer + pattern_report; report mean and paired deltas.
4. Blind-listen/play a subset and record a preference, plus any obvious playability defects
   (abandoned holds, jacks, difficulty mismatch).
5. Write the result up in docs/ABLATIONS.md or a new docs/COMPARISON.md.

## Cost estimate

- Inference is per song, windowed; budget ~1-3 min/song on an A800, so 30 songs x 3 seeds is
  roughly 2-4 GPU-hours. That fits one i64m1tga800u job; run it as a resumable loop.
- No training involved.

## Open decisions for the user

- Scope: all 30 held-out songs (metric-only), or 8-10 songs with a human playtest?
- Seed count for Mapperatorinator (1 vs 3).
- Whether to feed it our timing (in_context=[TIMING]) or let it derive timing, for the most
  "as-a-user-would" comparison.
- Whether a clear dataset-overlap caveat is enough, or we should seek out-of-distribution songs.
