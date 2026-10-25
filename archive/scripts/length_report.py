"""Report whole-song length distributions from a cached-mel directory.

Each training example is one whole song, so the encoder memory length is len(mel) // conv_stride.
The default mode reads the .npy shape headers (no data) and reports the quantiles plus how many
songs each candidate max_enc_tokens limit would keep.

--rows also tokenizes a sample of songs (the longest N plus N random ones) and reports the decoder
row count, which is what bounds the other embedding table (max_tokens). Used to size
--max-enc-tokens (docs/WS-D-V2.md).

Run: python scripts/length_report.py --cache data/vc4k/mel
     python scripts/length_report.py --samples data/vc4k/samples --rows 60 --random 300
"""
from __future__ import annotations

import argparse
import glob
import random

import numpy as np


def mel_tokens(cache, conv_stride):
    items = []
    for path in glob.glob(str(cache) + "/*.npy"):
        try:
            items.append((int(np.load(path, mmap_mode="r").shape[0]) // conv_stride,
                          path.rsplit("/", 1)[-1][:-4]))
        except Exception:
            pass
    return sorted(items, reverse=True)


def report_caps(tokens, caps):
    tokens = np.array(sorted(tokens))
    if tokens.size == 0:
        print("no cached mel")
        return
    print("songs {}  encoder tokens: min {}  median {}  p90 {}  p99 {}  p99.9 {}  max {}".format(
        tokens.size, tokens.min(), int(np.median(tokens)), int(np.percentile(tokens, 90)),
        int(np.percentile(tokens, 99)), int(np.percentile(tokens, 99.9)), tokens.max()))
    total = tokens.sum()
    for cap in caps:
        kept = tokens[tokens <= cap]
        print("  cap {:>6d}: keeps {:>5d} songs ({:.2f}%), {:>4d} dropped ({:.3f}%), "
              "{:.2f}% of tokens".format(
                  cap, kept.size, 100.0 * kept.size / tokens.size,
                  tokens.size - kept.size, 100.0 * (tokens.size - kept.size) / tokens.size,
                  100.0 * kept.sum() / total))


def report_rows(items, cache, samples, count, random_count, conv_stride):
    from pathlib import Path

    from vc4k.dataset import crop_tokens, tokens_by_bar
    from vc4k.osu import load
    from vc4k.timing import TimingSchedule
    from vc4k.tokenizer import encode_tokens, first_bar_of, to_ids

    random.seed(0)
    chosen = items[:count]
    if random_count and len(items) > count:
        chosen = chosen + random.sample(items[count:], min(random_count, len(items) - count))
    rows = []
    for tokens, name in chosen:
        folder = Path(samples) / name
        osus = list(folder.glob("*.osu"))
        if not osus:
            continue
        try:
            beatmap = load(osus[0])
            schedule = TimingSchedule.from_beatmap(beatmap)
            length = int(np.load(Path(cache) / (name + ".npy"), mmap_mode="r").shape[0])
            first = first_bar_of(beatmap, schedule)
            by_bar = tokens_by_bar(encode_tokens(beatmap, schedule), first)
            note_last = max(by_bar) if by_bar else first
            audio_last = schedule.bar_and_beat((length - 1) / 48)[0] if length else first
            last = max(note_last, audio_last)
            heads, _ = to_ids(crop_tokens(by_bar, first, last - first + 1))
            rows.append((tokens, len(heads), name))
        except Exception:
            rows.append((tokens, -1, name))
    valid = sorted((row for row in rows if row[1] > 0), reverse=True)
    if not valid:
        print("nothing tokenized")
        return
    print("tokenized {}  max M {}  max L {}  max L/M {:.3f}".format(
        len(valid), max(r[0] for r in valid), max(r[1] for r in valid),
        max(r[1] / max(r[0], 1) for r in valid)))
    for cap in (12288, 16384, 20480):
        print("  L > {}: {}".format(cap, sum(1 for r in valid if r[1] > cap)))
    for m_tokens, n_rows, name in valid[:20]:
        print("  M {:6d}  L {:6d}  ratio {:.2f}  {}".format(
            m_tokens, n_rows, n_rows / max(m_tokens, 1), name))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--samples", default="data/vc4k/samples")
    parser.add_argument("--conv-stride", type=int, default=8)
    parser.add_argument("--caps", default="12288,16384,20480,24576,32768")
    parser.add_argument("--rows", type=int, default=0, help="also tokenize the N longest songs")
    parser.add_argument("--random", type=int, default=0, help="plus N random songs")
    args = parser.parse_args()

    items = mel_tokens(args.cache, args.conv_stride)
    report_caps([tokens for tokens, _ in items], [int(x) for x in args.caps.split(",")])
    if args.rows:
        report_rows(items, args.cache, args.samples, args.rows, args.random, args.conv_stride)


if __name__ == "__main__":
    main()
