import numpy as np
import pytest

from vc4k.audio import R
from vc4k.dataset import (
    bar_slot_spans,
    crop_mel,
    crop_tokens,
    examples_for_chart,
    onset_prior_for_bars,
    tokens_by_bar,
    whole_song_example,
)
from vc4k.osu import parse
from vc4k.timing import TimingSchedule, has_sane_timing
from vc4k.tokenizer import BAR, HEAD_BAR, HEAD_POS_BASE, NONE, POS, TAP, encode_tokens, first_bar_of

OSU = """osu file format v14

[General]
AudioFile: audio.mp3
Mode: 3

[Difficulty]
CircleSize:4

[TimingPoints]
0,500,4,2,0,60,1,0

[HitObjects]
"""


def chart(extra):
    return parse(OSU + extra)


def schedule_of(text):
    return TimingSchedule.from_beatmap(text)


def test_tokens_by_bar_groups_rows():
    text = chart(
        "64,192,0,1,0,0:0:0:0:\n"
        "192,192,500,1,0,0:0:0:0:\n"
        "320,192,2000,1,0,0:0:0:0:\n"
    )
    schedule = schedule_of(text)
    tokens = encode_tokens(text, schedule)
    by_bar = tokens_by_bar(tokens, first_bar_of(text, schedule))
    assert sorted(by_bar) == [0, 1]
    assert [t.kind for t in by_bar[0]] == [BAR, POS, POS]
    assert [t.kind for t in by_bar[1]] == [BAR, POS]


def test_crop_tokens_fills_empty_bars_with_bar_only():
    text = chart("64,192,0,1,0,0:0:0:0:\n")
    schedule = schedule_of(text)
    by_bar = tokens_by_bar(encode_tokens(text, schedule), 0)
    toks = crop_tokens(by_bar, 0, 3)
    assert [t.kind for t in toks] == [BAR, POS, BAR, BAR, BAR]   # 3 content bars + closing BAR
    assert [t.kind for t in toks].count(BAR) == 4


def test_crop_mel_is_slot_aligned():
    schedule = schedule_of(chart(""))
    mel = np.arange(48 * 4 * 4, dtype=np.float32)[:, None]  # 4 bars of 4/4
    crop = crop_mel(mel, schedule, 1, 2)
    assert crop.shape == (48 * 4 * 2, 1)
    assert crop[0, 0] == 48 * 4          # start of bar 1
    assert crop[-1, 0] == 48 * 4 * 3 - 1


def test_crop_mel_pads_negative_bars():
    schedule = schedule_of(chart(""))
    mel = np.ones((4 * 48 * 2, 1), dtype=np.float32)
    crop = crop_mel(mel, schedule, -1, 2)
    assert crop.shape == (4 * 48 * 2, 1)
    assert crop[0, 0] == 0               # padded head
    assert crop[4 * 48, 0] == 1          # bar 0 begins after the padded bar


def test_crop_mel_pads_past_end_of_audio():
    schedule = schedule_of(chart(""))
    mel = np.ones((4 * 48 * 2, 1), dtype=np.float32)  # only the first two bars exist
    crop = crop_mel(mel, schedule, 1, 2)              # bars 1-2 run past the audio
    assert crop.shape == (4 * 48 * 2, 1)
    assert crop[0, 0] == 1                            # bar 1 is real audio
    assert crop[4 * 48, 0] == 0                       # bar 2 is zero-padded


def test_examples_for_chart_skips_sub_beat_crops():
    # A second uninherited point 10 ms after the first makes bar 0 almost zero beats long.
    text = OSU.replace(
        "[HitObjects]", "10,500,4,2,0,60,1,0\n[HitObjects]"
    ) + "64,192,0,1,0,0:0:0:0:\n64,192,2000,1,0,0:0:0:0:\n"
    beatmap = parse(text)
    schedule = schedule_of(beatmap)
    assert not has_sane_timing(schedule)

    mel = np.zeros((4 * 48 * 4, 80), dtype=np.float32)
    examples = examples_for_chart(beatmap, schedule, mel, n_bars=1, difficulty=0.0)
    assert examples
    assert all(e.mel.shape[0] >= R for e in examples)


def test_whole_song_example_covers_every_bar():
    text = chart(
        "64,192,0,1,0,0:0:0:0:\n"
        "192,192,500,1,0,0:0:0:0:\n"
        "320,192,4000,1,0,0:0:0:0:\n"  # bar 2
    )
    schedule = schedule_of(text)
    mel = np.zeros((48 * 4 * 4, 80), dtype=np.float32)

    example = whole_song_example(text, schedule, mel, difficulty=3.5)

    # The example runs to the end of the audio (4 bars here), not just the last bar with a
    # note (bar 2), so trailing empty bars are part of the training distribution.
    assert example.start_bar == 0
    assert example.n_bars == 4
    assert example.bar_slots == [48 * 4, 48 * 4, 48 * 4, 48 * 4]
    assert example.mel.shape == (48 * 4 * 4, 80)
    assert example.head_ids[0] == HEAD_BAR
    assert example.head_ids[-1] == HEAD_BAR                    # the closing BAR
    assert example.head_ids.count(HEAD_BAR) == example.n_bars + 1
    assert example.head_ids[-2:] == [HEAD_BAR, HEAD_BAR]       # bar 3 is empty
    assert example.difficulty == 3.5


def test_whole_song_example_records_per_bar_activity():
    text = chart(
        "64,192,0,1,0,0:0:0:0:\n"          # bar 0: one tap
        "192,192,0,1,0,0:0:0:0:\n"         # bar 0: same row, second key
        "320,192,4000,1,0,0:0:0:0:\n"      # bar 2: one tap (bar 1 is empty)
    )
    schedule = schedule_of(text)
    mel = np.zeros((48 * 4 * 4, 80), dtype=np.float32)
    example = whole_song_example(text, schedule, mel)
    assert example.n_bars == 4
    assert example.bar_activity == [2, 0, 1, 0]


def test_onset_prior_peaks_at_a_flux_jump_and_is_normalised():
    mel = np.zeros((48 * 4, 2), dtype=np.float32)
    mel[8:] = 1.0                                  # exactly one onset, at slot 8
    priors = onset_prior_for_bars(mel, [48 * 4])
    assert len(priors) == 1
    prior = priors[0]
    assert prior.shape == (48 * 4,)
    assert float(prior.sum()) == pytest.approx(1.0, abs=1e-5)
    assert int(np.argmax(prior)) == 8


def test_onset_prior_is_uniform_for_silence_and_tiles_bars():
    mel = np.zeros((48 * 4 * 2, 3), dtype=np.float32)
    priors = onset_prior_for_bars(mel, [48 * 4, 48 * 4])
    assert [len(p) for p in priors] == [48 * 4, 48 * 4]
    for prior in priors:
        assert np.allclose(prior, 1.0 / (48 * 4))


def test_whole_song_example_carries_the_onset_prior():
    text = chart(
        "64,192,0,1,0,0:0:0:0:\n"
        "320,192,4000,1,0,0:0:0:0:\n"
    )
    schedule = schedule_of(text)
    mel = np.random.RandomState(0).rand(48 * 4 * 4, 80).astype(np.float32)
    example = whole_song_example(text, schedule, mel)
    assert example.bar_onset_prior is not None
    assert len(example.bar_onset_prior) == example.n_bars
    assert [len(p) for p in example.bar_onset_prior] == example.bar_slots
    for prior in example.bar_onset_prior:
        assert float(prior.sum()) == pytest.approx(1.0, abs=1e-5)


def test_whole_song_example_window_controls_the_span():
    text = chart("64,192,0,1,0,0:0:0:0:\n")
    schedule = schedule_of(text)
    mel = np.zeros((48 * 4 * 4, 80), dtype=np.float32)   # four bars of audio
    audio = whole_song_example(text, schedule, mel, window="audio")
    notes = whole_song_example(text, schedule, mel, window="notes")
    assert audio.n_bars == 4          # to the end of the audio
    assert notes.n_bars == 1          # to the last bar that holds a note
    assert notes.mel.shape[0] == 48 * 4
    with pytest.raises(ValueError):
        whole_song_example(text, schedule, mel, window="nonsense")


def test_examples_for_chart_shapes_and_roundtrip():
    text = chart(
        "64,192,0,1,0,0:0:0:0:\n"
        "192,192,500,1,0,0:0:0:0:\n"
        "320,192,4000,1,0,0:0:0:0:\n"  # bar 2
    )
    schedule = schedule_of(text)
    mel = np.zeros((48 * 4 * 4, 80), dtype=np.float32)
    examples = examples_for_chart(text, schedule, mel, n_bars=1, difficulty=2.5)

    assert [e.start_bar for e in examples] == [0, 1, 2]
    for e in examples:
        assert e.mel.shape == (48 * 4, 80)
        assert e.head_ids[0] == HEAD_BAR
        assert e.head_ids.count(HEAD_BAR) == e.n_bars + 1      # content bars + closing BAR
        assert len(e.head_ids) == len(e.state_ids)
    assert examples[0].difficulty == 2.5
    assert examples[0].meter == 4

def test_window_profile_counts_rows_cells_and_holds_per_window():
    from vc4k.dataset import window_profile
    from vc4k.tokenizer import HOLD_HEAD, HOLD_TAIL, TAP, Token

    by_bar = {
        0: [Token(BAR), Token(POS, 0, (TAP, NONE, NONE, NONE)),
            Token(POS, 24, (TAP, TAP, NONE, NONE))],
        1: [Token(BAR)],
        2: [Token(POS, 0, (HOLD_HEAD, NONE, NONE, NONE)),
            Token(POS, 24, (HOLD_TAIL, NONE, NONE, NONE))],
        3: [Token(BAR)],
    }
    profile = window_profile(by_bar, 0, 4, 2)

    assert len(profile) == 2
    rows, cells, hold = profile[0]
    assert rows == pytest.approx(np.log1p(1.0) / 3.0)      # 2 rows over 2 bars
    assert cells == pytest.approx(np.log1p(1.5))           # 3 cells over 2 rows
    assert hold == 0.0
    rows, cells, hold = profile[1]
    assert rows == pytest.approx(np.log1p(1.0) / 3.0)
    assert cells == pytest.approx(np.log1p(1.0))           # 2 cells over 2 rows
    assert hold == 1.0                                     # both cells are hold states


def test_window_profile_handles_silent_and_partial_windows():
    from vc4k.dataset import window_profile

    by_bar = {0: [], 1: [], 2: []}
    profile = window_profile(by_bar, 0, 3, 2)
    assert profile == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert window_profile(by_bar, 0, 3, 0) is None


def test_examples_carry_the_plan_profile_only_when_requested():
    text = chart(
        "64,192,0,1,0,0:0:0:0:\n"
        "192,192,500,1,0,0:0:0:0:\n"
        "320,192,2000,1,0,0:0:0:0:\n"
    )
    schedule = schedule_of(text)
    mel = np.zeros((8 * R, 80), dtype=np.float32)
    plain = whole_song_example(text, schedule, mel)
    planned = whole_song_example(text, schedule, mel, plan_window_bars=2)
    assert plain.plan_profile is None
    assert planned.plan_profile is not None
    assert len(planned.plan_profile) == (planned.n_bars + 1) // 2
    assert all(len(row) == 3 for row in planned.plan_profile)


def test_bar_slot_spans_shrink_a_truncated_bar_and_tile_the_crop():
    # A red line at 1500 ms starts bar 1 ("every timing point starts a bar"), so bar 0 is only 3
    # beats long even though its nominal meter is still 4.
    text = parse(
        OSU.replace("[HitObjects]", "1500,400,4,2,0,60,1,0\n[HitObjects]")
        + "64,192,0,1,0,0:0:0:0:\n"
        "320,192,1500,1,0,0:0:0:0:\n"
    )
    schedule = TimingSchedule.from_beatmap(text)

    assert schedule.meter_of_bar(0) == 4
    assert bar_slot_spans(schedule, 0, 1) == [3 * R, 4 * R]
    assert sum(bar_slot_spans(schedule, 0, 1)) == round(schedule.bar_start_beat(2) * R)

    # 7 beats of audio: exactly bars 0-1 (bar 0 is truncated to 3 beats, bar 1 is 4).
    mel = np.zeros((7 * R, 80), dtype=np.float32)
    example = whole_song_example(text, schedule, mel)
    assert example.bar_slots == [3 * R, 4 * R]     # not [4 * R, 4 * R]
    assert example.mel.shape[0] == sum(example.bar_slots)

