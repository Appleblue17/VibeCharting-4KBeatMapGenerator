# Model card - v5 stage2 (4K chart generator)

## Recommended checkpoint

**`v5_stage2.pt`** - the current production generator. 18,629,754 parameters, whole-song,
difficulty-conditioned, with 7D style and 8-bar window-plan conditioning.

| property | value |
| --- | --- |
| file | `exports/models/v5_stage2.pt` (local); `data/vc4k/out/v5_stage2.pt` on V100 |
| SHA256 | `754d6d23b76ef2b70e6c565ae041051fad1d9beadb6c128195f9a1d1713eb0dc` |
| architecture | `V5Model` on the v2 backbone: d_model 256, 6+6 layers, nhead 4, RoPE |
| attention | banded self-attention (enc 64 / dec 16), banded cross-attention `cross_band=128` |
| tokenizer | `R=48` positions/beat, 4 columns, joint `5^4` state head |
| conditioning | osu star + masked 7D normalized-MSD style + 6-channel 8-bar window plan |
| training | 1,854 charts (1,500 with MSD labels), stage 1 10k + stage 2 1k steps |
| inference | whole-song KV-cache decode, T=1.0, hold guard 32 beats, early-BAR gate 0.5, min-gap repair |

## Generate

The supported interface is the product CLI:

```bash
# audio mode: constant BPM and offset
PYTHONPATH=src python -m vc4k generate \
  --audio song.mp3 --bpm 155 --offset-ms 3292 --star 3.46 \
  --out song.osz

# chart mode: reuse the source chart's timing and audio
PYTHONPATH=src python -m vc4k generate \
  --osu map.osu --star 3.46 --out map.osz
```

Useful options: `--seed`, `--temperature`, `--style "_,_,_,_,_,_,_"`,
`--no-repair-min-gap`, `--ckpt`, `--json`. Chart mode needs the source audio next to the
`.osu` (or an `.osz` containing it). See [PRODUCT.md](PRODUCT.md).

For research probes, `scripts/v5/generate.py` exposes the same model with plan/style overrides.

## Benchmark

Held-out evaluation, seed 0, difficulty set to the human chart's osu star, unconditional style,
predicted plan. Stars are `rosu_pp`; MSD is Etterna 0.72.3.

| metric | human eval15 | v5 stage2 eval15 | human eval15b | v5 stage2 eval15b |
| --- | ---: | ---: | ---: | ---: |
| star signed / abs | - | -0.07 / **0.43** | - | - / **0.55** |
| star slope / corr | - | 0.95 / 0.91 | - | - / - |
| MSD Overall abs | - | **1.32** | - | **1.85** |
| hold fraction | 0.242 | 0.218 | 0.190 | 0.181 |
| `ident_run` mean / max | 4.13 / 15 | **4.13 / 9** | 3.27 / 7 | 3.73 / 12 |
| one-hand mean / max (beats) | 2.70 / - | **2.67 / 6.5** | 2.86 / 7.2 | 2.53 / 5.0 |
| `rep25` | 0.095 | **0.064** | 0.034 | 0.096 |
| n-gram warnings | 1/15 | **0/15** | - | - |

eval15 is the primary split; eval15b is the other 15 held-out sets and is harder. The model
degrades gracefully there but does not collapse. Full per-song numbers:
[v5/EVALUATION.md](v5/EVALUATION.md).

### Style control

Measured on 6 held-out songs x 2 seeds, `cfg_scale=2.0`, rescored with Etterna MSD:

| dimension | direction | coverage | median residual delta | verdict |
| --- | --- | ---: | ---: | --- |
| Jumpstream | positive | 6/6 songs | +1.37 | usable |
| JackSpeed | positive | 12/12 seeds | +0.87 | usable |
| Stamina | positive | 6/6 songs | +0.39 | not reliable (confounded with Overall) |
| Stream / Handstream / Chordjack / Technical | - | - | - | not usable |

The model learns the **direction** of a style request, not its absolute value: a requested +/-2
residual is realised at roughly 30-33% of the requested amplitude.

## Intended use

- Generate a playable draft chart for a known song and difficulty, then edit by hand.
- Research on controllable chart generation, difficulty calibration and repetition.

## Limitations

- **No human playability study.** All numbers are automatic metrics; charts have not been ranked
  or playtested at scale.
- **Difficulty error remains per-song.** Average absolute star error is 0.43-0.55, but some hard
  songs are off by 1-2 stars; MSD Overall error is larger than star error.
- **Repetition is reduced, not eliminated.** Inference repair removes pathological same-column
  jacks, but some hard songs still have high `rep25` or long identical runs.
- **Style is partial.** Only Jumpstream and JackSpeed are usable across songs; the amplitude is
  compressed.
- **Training data is 1.8k charts**, not the full 16.4k corpus. The 8k v7 attempt did not improve
  the complete evaluation.
- **Timing is input.** Audio mode supports constant BPM only; variable BPM requires chart mode.
- **Not for ranked play.** Generated charts may contain errors and must not be uploaded as human
  work without review. Respect the source audio and beatmap licenses.

## Provenance

The model was trained on `project-riz/osu-beatmaps`; style labels are Etterna MSD values
normalized on 1,500 training charts. Backups and checksums: [MODELS.md](MODELS.md). Version
history: [VERSIONS.md](VERSIONS.md).
