import zipfile

from vc4k.osz import (
    audio_filename,
    looks_like_mp3,
    package_osz,
    set_audio_filename,
)
from vc4k.osu_writer import strip_online_ids


def test_strip_online_ids():
    text = "osu file format v14\n[Metadata]\nBeatmapID:123\nBeatmapSetID:456\nTitle:X\n"
    out = strip_online_ids(text)
    assert "BeatmapID" not in out
    assert "BeatmapSetID" not in out
    assert "Title:X" in out


def test_audio_filename_roundtrip():
    text = "osu file format v14\n[General]\nAudioFilename: song.mp3\nMode: 3\n"
    assert audio_filename(text) == "song.mp3"
    updated = set_audio_filename(text, "song.ogg")
    assert audio_filename(updated) == "song.ogg"
    assert "Mode: 3" in updated


def test_looks_like_mp3(tmp_path):
    id3 = tmp_path / "id3.mp3"
    id3.write_bytes(b"ID3\x04\x00\x00")
    frame = tmp_path / "frame.mp3"
    frame.write_bytes(b"\xff\xfb\x90\x00")
    ogg = tmp_path / "opus.mp3"
    ogg.write_bytes(b"OggS\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00OpusHead")

    assert looks_like_mp3(id3) is True
    assert looks_like_mp3(frame) is True
    assert looks_like_mp3(ogg) is False


def test_package_osz_contains_chart_and_audio(tmp_path):
    # a real MP3 header, so no transcoding is needed
    (tmp_path / "audio.mp3").write_bytes(b"\xff\xfb\x90\x00" + b"\x00" * 64)
    chart = tmp_path / "chart.osu"
    chart.write_text(
        "osu file format v14\n[General]\nAudioFilename: audio.mp3\nMode: 3\n",
        encoding="utf-8",
    )

    out = tmp_path / "out.osz"
    package_osz(chart, tmp_path, out)

    with zipfile.ZipFile(out) as archive:
        assert sorted(archive.namelist()) == ["audio.mp3", "chart.osu"]
        assert archive.testzip() is None
