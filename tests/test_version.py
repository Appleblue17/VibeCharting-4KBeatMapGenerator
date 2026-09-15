from vc4k.goct.data import goct_compatible_copy
from vc4k.osu import parse, set_format_version

V128 = (
    chr(0xFEFF)
    + "osu file format v128\n\n[General]\nAudioFilename: audio.mp3\nMode: 3\n"
    + "\n[Metadata]\nTitle:T\nArtist:A\n\n[Difficulty]\nCircleSize:4\n"
    + "\n[TimingPoints]\n0,500,4,2,0,60,1,0\n\n[HitObjects]\n"
)


def test_parse_tolerates_bom_and_v128():
    beatmap = parse(V128)
    assert beatmap.format_version == 128
    assert beatmap.is_mania
    assert len(beatmap.timing_points) == 1


def test_set_format_version_roundtrip():
    out = set_format_version(V128, 14)
    assert out.splitlines()[0] == "osu file format v14"
    assert parse(out).format_version == 14
    assert chr(0xFEFF) not in out


def test_goct_compatible_copy_rewrites_v128(tmp_path):
    source = tmp_path / "chart.osu"
    source.write_text(V128, encoding="utf-8")

    path, is_temporary = goct_compatible_copy(source, 128)

    assert is_temporary is True
    assert path != source
    assert path.read_text(encoding="utf-8").splitlines()[0] == "osu file format v14"


def test_goct_compatible_copy_is_noop_for_v14(tmp_path):
    source = tmp_path / "chart.osu"
    source.write_text("osu file format v14\n", encoding="utf-8")

    path, is_temporary = goct_compatible_copy(source, 14)

    assert is_temporary is False
    assert path == source
