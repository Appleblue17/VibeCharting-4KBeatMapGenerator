#!/usr/bin/env python3
"""Is the decoder cross-attention aligned to the music, or diffuse?

Teacher-force one whole song, capture each decoder layer's cross-attention weights, and per POS
step measure: normalised entropy (1 = uniform), the softly-attended audio slot, the distance to
the row's true slot (beats), attention mass within +/-1 audio token of the true token, and
whether attention advances with decoder time.

With --generate the song is first decoded free-running and the probe is then run on the *generated*
chart. Because decoding is causal, teacher-forcing the generated prefix reproduces exactly the
attention the free-running decode used at every step, so this measures whether the model looks at
the audio region of the positions it actually emits (self-consistency), not just the reference.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "src")

from vc4k.audio import log_mel_for_song
from vc4k.dataset import whole_song_example
from vc4k.model import load_state
from vc4k.osu import load
from vc4k.samples import parse_stem_strides
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import HEAD_BAR
from vc4k.train import build_model

SONG = "1412241_2911240"
RADII = (1, 2, 4, 8, 16, 32, 64, 128)  # cross-attention mass within +/-r audio tokens


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    st = ck["state_dict"]
    head_mode = "single" if "head_out.weight" in st else "factored"
    state_head = "joint" if "state_joint_out.weight" in st else "independent"
    model = build_model(
        d_model=cfg.get("d_model", 160), nhead=4,
        enc_layers=cfg.get("layers", 3), dec_layers=cfg.get("layers", 3),
        conv_stride=cfg.get("conv_stride", 8),
        stem_strides=parse_stem_strides(cfg.get("stem_strides")),
        dropout=0.0, attention=cfg.get("attention", "banded"),
        max_bars=st["bar_pos.weight"].shape[0],
        max_audio_tokens=(st["enc_pos.weight"].shape[0] if "enc_pos.weight" in st
                          else cfg.get("max_audio_tokens", 16384)),
        max_tokens=(st["dec_pos.weight"].shape[0] if "dec_pos.weight" in st
                    else cfg.get("max_tokens", 16384)),
        difficulty_in_decoder=cfg.get("difficulty_in_decoder", True),
        head_mode=head_mode,
        state_head=state_head,
        use_summaries=cfg.get("use_summaries", True),
        time_embed=cfg.get("time_embed", "dec_bar_pos.weight" in st),
        model_version=cfg.get("model_version", "v1"),
        cross_band=cfg.get("cross_band", 32),
        rope=cfg.get("rope", False),
    )
    load_state(model, st)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default="data/vc4k/hpc_out/formal2.pt")
    parser.add_argument("--generate", action="store_true",
                        help="decode the song first, then probe the generated chart (self-consistency)")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="sampling temperature for --generate (0 = greedy)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--song", default=SONG)
    parser.add_argument("--band", type=int, default=16, help="decoder self-attention band (rows)")
    parser.add_argument("--enc-band", type=int, default=64,
                        help="encoder band in audio tokens; a stride-3 model trained with 160 needs 160")
    args = parser.parse_args()
    folder = Path("data/vc4k/samples") / args.song
    osu = sorted(folder.glob("*.osu"))[0]
    audio = sorted(f for f in folder.iterdir() if f.suffix.lower() in (".mp3", ".ogg", ".wav", ".flac"))[0]
    bm = load(osu)
    schedule = TimingSchedule.from_beatmap(bm)
    mel, _ = log_mel_for_song(str(audio), schedule)
    ex = whole_song_example(bm, schedule, mel, difficulty=5.0, window="audio")
    path = args.checkpoint
    model = load_model(path)
    if getattr(model, "model_version", "v1") == "v2":
        print("checkpoint", path, "is v2 (banded cross-attention); the dense attention probe does "
              "not apply -- use style_report.py and audio_alignment_report.py")
        return
    print("checkpoint", path, "time_embed", model.time_embed)
    stride = model.conv_stride
    audio_len = len(ex.mel) // stride
    n_bars = ex.n_bars
    if args.generate:
        with torch.no_grad():
            gen_heads, gen_states = model.generate(
                torch.tensor(ex.mel[None]), torch.tensor([[5.0]]), bars=ex.n_bars,
                meter=ex.meter, band=args.band, enc_band=args.enc_band, bar_slots=ex.bar_slots,
                temperature=args.temperature, seed=args.seed)
        ex.head_ids, ex.state_ids = gen_heads, gen_states
        print("generated rows", len(gen_heads), "bars",
              sum(1 for h in gen_heads if h == HEAD_BAR),
              "T", args.temperature, "(probe is teacher-forced on this generated prefix)")
    heads = torch.tensor(ex.head_ids)[None]
    states = torch.tensor(ex.state_ids)[None]
    with torch.no_grad():
        _, _, _, captured = model(
            torch.tensor(ex.mel[None]), heads[:, :-1], states[:, :-1], torch.tensor([[5.0]]),
            band=args.band, enc_band=args.enc_band, meter=ex.meter, bar_slots=ex.bar_slots,
            return_attn=True)
    captured = [w.detach() for w in captured]
    slots, bar = [], -1
    for h in ex.head_ids:
        if h == HEAD_BAR:
            bar += 1
            slots.append(None)
        else:
            slots.append(sum(ex.bar_slots[:bar]) + (h - 1))
    print("song", args.song, "rows", len(ex.head_ids), "memory audio", audio_len, "summaries", n_bars)
    pooled_ent, pooled_dist, pooled_near, pooled_corr = [], [], [], []
    pooled_signed, pooled_future, pooled_past, pooled_summary = [], [], [], []
    pooled_within = {r: [] for r in RADII}
    for layer_index, weights in enumerate(captured):
        w = weights[0].numpy()
        ent, dist, near, att, tgt = [], [], [], [], []
        signed, future, past = [], [], []
        summ_pos, summ_bar = [], []
        within = {r: [] for r in RADII}
        for t in range(w.shape[0] - 1):
            target = slots[t + 1]
            p = w[t] / max(w[t].sum(), 1e-9)
            # Mass on the per-bar summary tokens (memory[audio_len:]) vs the audio tokens. The
            # summaries are the encoder's only whole-song / whole-bar context channel.
            (summ_bar if target is None else summ_pos).append(float(p[audio_len:].sum()))
            if target is None:
                continue
            ent.append(float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p))))
            pa = p[:audio_len] / max(p[:audio_len].sum(), 1e-9)
            attended = float((np.arange(audio_len) * pa).sum() * stride)
            j = min(target // stride, audio_len - 1)
            near.append(float(p[max(0, j - 1):j + 2].sum()))
            for r in RADII:
                within[r].append(float(pa[max(0, j - r): j + r + 1].sum()))
            att.append(attended)
            tgt.append(target)
            dist.append(abs(attended - target) / 48.0)
            # Signed lookahead: the encoder is non-causal, so mass may sit on later audio. Positive
            # signed = attended later than the row (anticipation); future/past are audio mass beyond
            # +/-1 token of the true slot.
            signed.append((attended - target) / 48.0)
            future.append(float(pa[j + 2:].sum()))
            past.append(float(pa[: max(0, j - 1)].sum()))
        c = float(np.corrcoef(att, tgt)[0, 1]) if np.std(att) > 0 else float("nan")
        print("layer %d  n=%d  norm_entropy=%.3f  |attended-true|=%.2f beats  signed=%+.2f  near_mass=%.3f (chance %.3f)  future/past=%.3f/%.3f  corr(attended,true)=%+.2f  summary_mass=%.3f (BAR %.3f/POS %.3f)"
              % (layer_index, len(ent), np.mean(ent), np.mean(dist), np.mean(signed), np.mean(near), 3.0 / audio_len, np.mean(future), np.mean(past), c, np.mean(summ_bar + summ_pos) if (summ_bar or summ_pos) else 0.0, np.mean(summ_bar) if summ_bar else 0.0, np.mean(summ_pos) if summ_pos else 0.0))
        print("  mass within radius (audio tokens): "
              + "  ".join("<=%d %.3f" % (r, np.mean(within[r])) for r in RADII))
        pooled_ent += ent
        pooled_dist += dist
        pooled_near += near
        pooled_corr.append((att, tgt))
        pooled_signed += signed
        pooled_future += future
        pooled_past += past
        pooled_summary += summ_bar + summ_pos
        for r in RADII:
            pooled_within[r] += within[r]
    att_all = np.concatenate([a for a, _ in pooled_corr])
    tgt_all = np.concatenate([t for _, t in pooled_corr])
    print("POOLED norm_entropy=%.3f  |attended-true|=%.2f beats  signed=%+.2f  near_mass=%.3f  future/past=%.3f/%.3f  corr=%+.2f  summary_mass=%.3f"
          % (np.mean(pooled_ent), np.mean(pooled_dist), np.mean(pooled_signed), np.mean(pooled_near),
             np.mean(pooled_future), np.mean(pooled_past),
             float(np.corrcoef(att_all, tgt_all)[0, 1]), np.mean(pooled_summary)))
    print("POOLED mass within radius (audio tokens): "
          + "  ".join("<=%d %.3f" % (r, np.mean(pooled_within[r])) for r in RADII))


if __name__ == "__main__":
    main()
