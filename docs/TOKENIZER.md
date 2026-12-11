# Tokenizer and grid

`src/vc4k/tokenizer.py`. The grid is the interface between the audio model and the `.osu` writer.

## Grid

- `R = 48` positions per beat. A 4/4 bar has 192 positions; a 7/4 bar has 336.
- `COLUMNS = 4` keys.
- A time is placed at the nearest 1/48-beat slot of its bar; two objects on the same key and slot
  are a collision and the chart is rejected by the corpus filter (`count_collisions`).
- Meter is input conditioning; bars may change length.

## Rows

One decoder step is one row:

- `BAR` (`HEAD_BAR = 0`) - the bar marker; one per bar, no index.
- `POS(p)` (`HEAD_POS_BASE + p`) - a row at in-bar position `p`, `0 <= p < R * meter`.

There is **no EOS token**. The chart is decoded for a known number of bars and ends with a closing
`BAR`; generation stops after the song bar count.

## Key states

Each POS row carries one state per column:

| state | meaning |
| --- | --- |
| `none` | no object on this key at this row |
| `tap` | a tap |
| `hold-head` | the press that starts a hold |
| `hold-body` | the hold is still open at this bar boundary |
| `hold-tail` | the release that ends a hold |

Holds are authoritative at head and tail; `hold-body` is a tokenizer placeholder emitted at each
later bar while the hold is open, not a separate object in the chart. The renderer ignores
`hold-body` and pairs head with tail.

## Decode

`encode_tokens` turns a `.osu` + timing schedule into rows; `decode_notes` turns rows back into
notes (head/tail pairing, micro-hold demotion below 50 ms, abandoned-hold repair). `from_ids` /
`to_ids` are the raw id conversion used by the model and the probes.

## Window plan (v5)

The v5 plan head regresses six chart-derived channels per **non-overlapping 8-bar window**:

1. `log1p(rows/bar) / log1p(32)`;
2. `log1p(cells/row) / log1p(4)`;
3. hold fraction = (hold-head + hold-tail states) / cells;
4. jack rate = share of same-column gaps `<= 12` positions;
5. minimum same-column gap in the window, in beats, clipped to 1;
6. abrupt max = max per-bar jack rate minus the window median jack rate.

Rows are POS rows (a chord is one row); cells are individual column events. The hold channel is a
local texture target and is not the same definition as the evaluation "hold fraction" (which is
hold objects / notes). The seven style dimensions are separate from the plan: style is a global
condition, the plan is a local density/texture condition.
