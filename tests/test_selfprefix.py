import random
from types import SimpleNamespace

import numpy as np

from vc4k.selfprefix import choose_repeat_cut, self_pair_row, token_slots
from vc4k.tokenizer import HEAD_BAR, HEAD_POS_BASE, NONE, TAP


def _stream(columns):
    heads = [HEAD_BAR]
    states = [[NONE] * 4]
    for bar in range(4):
        if bar:
            heads.append(HEAD_BAR)
            states.append([NONE] * 4)
        for position in range(0, 192, 24):
            heads.append(HEAD_POS_BASE + position)
            states.append([TAP if column in columns(position) else NONE for column in range(4)])
    return heads, states


def test_row_cut_aligns_human_continuation_by_slot():
    generated = _stream(lambda position: (0,))
    human = _stream(lambda position: (1,))
    example = SimpleNamespace(
        head_ids=np.asarray(human[0]),
        state_ids=np.asarray(human[1]),
        bar_slots=[192] * 4,
        meter=4,
    )
    gen = {"heads": np.asarray(generated[0]), "states": np.asarray(generated[1]), "bars": 4}
    cut_index = 5  # BAR, POS0, POS24, POS48, POS72, POS96
    combined_h, combined_s, prefix_len = self_pair_row(example, gen, cut_index)
    assert prefix_len == cut_index + 1
    # The first human token strictly after slot 96 is POS120 at token index 6.
    assert combined_h[prefix_len] == human[0][6]
    assert combined_h[0] == HEAD_BAR
    assert combined_s.shape[1] == 4


def test_row_cut_generated_negative_is_the_generated_tail():
    generated = _stream(lambda position: (0,))
    human = _stream(lambda position: (1,))
    example = SimpleNamespace(
        head_ids=np.asarray(human[0]),
        state_ids=np.asarray(human[1]),
        bar_slots=[192] * 4,
        meter=4,
    )
    gen = {"heads": np.asarray(generated[0]), "states": np.asarray(generated[1]), "bars": 4}
    combined_h, _, prefix_len = self_pair_row(
        example, gen, 5, continuation="generated")
    assert prefix_len == 6
    assert np.array_equal(combined_h, np.asarray(generated[0]))


def test_token_slots_use_bar_offsets():
    heads = [HEAD_BAR, HEAD_POS_BASE, HEAD_POS_BASE + 24, HEAD_BAR, HEAD_POS_BASE + 48]
    assert token_slots(heads, [192, 192], 4) == [0, 0, 24, 192, 240]


def test_repeat_cut_redistributes_when_inside_is_empty():
    rng = random.Random(0)
    for _ in range(200):
        cut = choose_repeat_cut(
            rng, {"inside": [], "before": [11], "after": [12]},
            (0.30, 0.45, 0.20, 0.0), [99])
        assert cut in (11, 12)


def test_repeat_cut_falls_back_to_random_pool():
    rng = random.Random(0)
    for _ in range(50):
        cut = choose_repeat_cut(
            rng, {"inside": [], "before": [], "after": []},
            (0.30, 0.45, 0.20, 0.05), [7, 8])
        assert cut in (7, 8)
