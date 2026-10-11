#!/usr/bin/env python3
"""Is the decoder cross-attention aligned to the music, or diffuse?

Teacher-force one whole song through formal2, capture each decoder layer's cross-attention
weights, and per POS step measure: normalised entropy (1 = uniform), the softly-attended audio
slot, the distance to the row's true slot (beats), attention mass within +/-1 audio token of the
true token, and whether attention advances with decoder time.
"""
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


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    st = ck["state_dict"]
    head_mode = "single" if "head_out.weight" in st else "factored"
    model = build_model(
        d_model=cfg.get("d_model", 160), nhead=4,
        enc_layers=cfg.get("layers", 3), dec_layers=cfg.get("layers", 3),
        conv_stride=cfg.get("conv_stride", 8),
        stem_strides=parse_stem_strides(cfg.get("stem_strides")),
        dropout=0.0, attention=cfg.get("attention", "banded"),
        max_bars=st["bar_pos.weight"].shape[0],
        max_audio_tokens=st["enc_pos.weight"].shape[0],
        max_tokens=st["dec_pos.weight"].shape[0],
        difficulty_in_decoder=cfg.get("difficulty_in_decoder", True),
        head_mode=head_mode,
    )
    load_state(model, st)
    model.eval()
    return model


def main():
    folder = Path("data/vc4k/samples") / SONG
    osu = sorted(folder.glob("*.osu"))[0]
    audio = sorted(f for f in folder.iterdir() if f.suffix.lower() in (".mp3", ".ogg", ".wav", ".flac"))[0]
    bm = load(osu)
    schedule = TimingSchedule.from_beatmap(bm)
    mel, _ = log_mel_for_song(str(audio), schedule)
    ex = whole_song_example(bm, schedule, mel, difficulty=5.0, window="audio")
    model = load_model("data/vc4k/hpc_out/formal2.pt")
    stride = model.conv_stride
    audio_len = len(ex.mel) // stride
    n_bars = ex.n_bars
    captured = []
    for i in range(len(model.dec.layers)):
        attn = model.dec.layers[i].multihead_attn
        original = attn.forward

        def make(layer_index, orig):
            def fwd(*args, **kwargs):
                kwargs["need_weights"] = True
                kwargs["average_attn_weights"] = True
                out, weights = orig(*args, **kwargs)
                captured.append((layer_index, weights.detach()))
                return out, None
            return fwd
        attn.forward = make(i, original)
    heads = torch.tensor(ex.head_ids)[None]
    states = torch.tensor(ex.state_ids)[None]
    with torch.no_grad():
        model(torch.tensor(ex.mel[None]), heads[:, :-1], states[:, :-1], torch.tensor([[5.0]]),
              band=16, enc_band=64, meter=ex.meter, bar_slots=ex.bar_slots)
    slots, bar = [], -1
    for h in ex.head_ids:
        if h == HEAD_BAR:
            bar += 1
            slots.append(None)
        else:
            slots.append(sum(ex.bar_slots[:bar]) + (h - 1))
    print("song", SONG, "rows", len(ex.head_ids), "memory audio", audio_len, "summaries", n_bars)
    pooled_ent, pooled_dist, pooled_near, pooled_corr = [], [], [], []
    for layer_index, weights in sorted(captured, key=lambda item: item[0]):
        w = weights[0].numpy()
        ent, dist, near, att, tgt = [], [], [], [], []
        for t in range(w.shape[0] - 1):
            target = slots[t + 1]
            if target is None:
                continue
            p = w[t] / max(w[t].sum(), 1e-9)
            ent.append(float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p))))
            pa = p[:audio_len] / max(p[:audio_len].sum(), 1e-9)
            attended = float((np.arange(audio_len) * pa).sum() * stride)
            j = min(target // stride, audio_len - 1)
            near.append(float(p[max(0, j - 1):j + 2].sum()))
            att.append(attended)
            tgt.append(target)
            dist.append(abs(attended - target) / 48.0)
        c = float(np.corrcoef(att, tgt)[0, 1]) if np.std(att) > 0 else float("nan")
        print("layer %d  n=%d  norm_entropy=%.3f  |attended-true|=%.2f beats  near_mass=%.3f (chance %.3f)  corr(attended,true)=%+.2f"
              % (layer_index, len(ent), np.mean(ent), np.mean(dist), np.mean(near), 3.0 / audio_len, c))
        pooled_ent += ent
        pooled_dist += dist
        pooled_near += near
        pooled_corr.append((att, tgt))
    att_all = np.concatenate([a for a, _ in pooled_corr])
    tgt_all = np.concatenate([t for _, t in pooled_corr])
    print("POOLED norm_entropy=%.3f  |attended-true|=%.2f beats  near_mass=%.3f  corr=%+.2f"
          % (np.mean(pooled_ent), np.mean(pooled_dist), np.mean(pooled_near),
             float(np.corrcoef(att_all, tgt_all)[0, 1])))


if __name__ == "__main__":
    main()
