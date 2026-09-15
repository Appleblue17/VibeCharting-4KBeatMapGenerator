import importlib
import io
import json
import tarfile

import vc4k.corpus as corpus
from vc4k.corpus import Sample, is_usable, iter_shard, iter_tar, samples_from_json, save_sample

HEADER = """osu file format v14

[General]
AudioFilename: song.mp3
Mode: {mode}

[Difficulty]
CircleSize:{keys}

[TimingPoints]
0,500,4,2,0,60,1,0

[HitObjects]
"""


def chart(notes=4, keys=4, mode=3, duplicate=False):
    lines = [HEADER.format(mode=mode, keys=keys)]
    for i in range(notes):
        x = 64 + (i % keys) * (512 // keys)
        lines.append("{},192,{},1,0,0:0:0:0:".format(x, i * 250))
    if duplicate:
        lines.append("64,192,0,1,0:0:0:0:".replace("1,0:", "1,0,0:0:0:0:"))
    return "\n".join(lines) + "\n"


def beatmap_meta(mode=3, keys=4, content=None, bmid=1):
    return {
        "beatmap_id": bmid,
        "beatmapset_id": 99,
        "mode": mode,
        "diff_size": keys,
        "content": chart(keys=keys, mode=mode) if content is None else content,
        "difficultyrating": 3.2,
    }


def make_tar(entries):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, data in entries:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    buffer.seek(0)
    return buffer


def test_shard_url_uses_hf_endpoint_env(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example/")
    reloaded = importlib.reload(corpus)
    try:
        assert reloaded.shard_url(3) == (
            "https://mirror.example/datasets/project-riz/osu-beatmaps/"
            "resolve/main/compressed/data-000003.tar"
        )
    finally:
        monkeypatch.delenv("HF_ENDPOINT", raising=False)
        importlib.reload(corpus)


def test_iter_tar_reads_regular_files_and_pax():
    long_name = "data-000000/" + "x" * 150 + ".mp3"
    buffer = make_tar([("data-000000/0001.json", b"{}"), (long_name, b"audio")])
    entries = dict(iter_tar(buffer))
    assert entries["data-000000/0001.json"] == b"{}"
    assert entries[long_name] == b"audio"


def test_is_usable_filters_mode_keys_notes_and_collisions():
    assert is_usable(chart(), beatmap_meta(), min_notes=1)
    assert not is_usable(chart(), beatmap_meta(mode=0), min_notes=1)
    assert not is_usable(chart(keys=7), beatmap_meta(keys=7), min_notes=1)
    assert not is_usable(chart(notes=2), beatmap_meta(), min_notes=10)
    assert not is_usable(chart(duplicate=True), beatmap_meta(), min_notes=1)


def test_is_usable_rejects_pathological_timing():
    text = chart(notes=8).replace(
        "0,500,4,2,0,60,1,0", "0,500,4,2,0,60,1,0\n10,500,4,2,0,60,1,0"
    )
    assert not is_usable(text, beatmap_meta(content=text), min_notes=1)


def test_samples_from_json_returns_only_usable_beatmaps():
    payload = json.dumps({"beatmaps": [
        beatmap_meta(bmid=1),
        beatmap_meta(mode=0, bmid=2),
        beatmap_meta(keys=7, bmid=3),
    ]}).encode()
    samples = list(samples_from_json(payload, b"audio", "0001", min_notes=1))
    assert [s.beatmap_id for s in samples] == [1]
    assert samples[0].audio == b"audio"
    assert samples[0].audio_name == "song.mp3"


def test_iter_shard_over_file_url_pairs_json_and_audio(tmp_path):
    payload = json.dumps({"beatmaps": [beatmap_meta(bmid=7)]}).encode()
    shard = tmp_path / "data-000000.tar"
    with tarfile.open(shard, "w") as tar:
        for name, data in [
            ("data-000000/0007.json", payload),
            ("data-000000/0007.mp3", b"audio-bytes"),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    samples = list(iter_shard(shard.as_uri(), min_notes=1))
    assert len(samples) == 1
    assert samples[0].beatmap_id == 7
    assert samples[0].audio == b"audio-bytes"


def test_save_sample_writes_expected_layout(tmp_path):
    sample = Sample("0001", chart(), b"audio", "song.mp3", beatmap_meta(bmid=42))
    folder = save_sample(sample, tmp_path)
    assert folder == tmp_path / "99_42"
    assert (folder / "song.mp3").read_bytes() == b"audio"
    assert (folder / "42.osu").exists()
    assert json.loads((folder / "meta.json").read_text())["beatmap_id"] == 42
