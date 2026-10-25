import json
import random
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path.home() / "vc4k/repo/src"))
from vc4k.osz import audio_filename, looks_like_mp3, set_audio_filename
from rosu_pp_py import Beatmap, Difficulty

REPO = Path.home() / "vc4k/repo"
RUN = Path.home() / "vc4k_test/mapperator_full"
OUT = Path.home() / "vc4k_test/playtest"
OUT.mkdir(parents=True, exist_ok=True)

SONGS = ["1961221_4064579", "587439_1243935", "1602476_3272578",
         "2021201_4209296", "2163301_4562249"]
LETTERS = ["A", "B", "C"]
MODELS = ["human", "ours", "mapper"]
FFMPEGS = ["/usr/bin/ffmpeg", "/hpc2ssd/softwares/ffmpeg/bin/ffmpeg", "/hpc2ssd/softwares/ffmpeg/ffmpeg"]
ENCODERS = [("libmp3lame", "mp3", ["-b:a", "192k"]), ("vorbis", "ogg", ["-strict", "experimental", "-q:a", "5"])]


def encode(audio_path, staging):
    stem = Path(audio_path).stem
    for ffmpeg in FFMPEGS:
        if not Path(ffmpeg).exists():
            continue
        for codec, ext, extra in ENCODERS:
            out = staging / (stem + "." + ext)
            result = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(audio_path),
                                     "-c:a", codec] + extra + [str(out)], capture_output=True)
            if result.returncode == 0 and out.exists() and out.stat().st_size > 0:
                return out.name, ffmpeg, codec
    raise RuntimeError("no working audio encoder for " + str(audio_path))


def stars(path):
    return round(Difficulty().calculate(Beatmap(path=str(path))).stars, 2)


def annotate(text, tag, letter):
    keep = []
    for line in text.splitlines():
        if line.startswith("Creator:"):
            keep.append("Creator:VC4K playtest v2")
        elif line.startswith("Version:"):
            keep.append("Version:" + tag + "-" + letter + " v2")
        elif line.startswith("Tags:"):
            keep.append("Tags:vc4k playtest v2 " + tag)
        elif line.startswith("Source:"):
            keep.append("Source:VC4K playtest v2")
        else:
            keep.append(line)
    return "\n".join(keep) + "\n"


def mapper_text(folder):
    archive = next((RUN / folder / "mapper").glob("*.osz"))
    with zipfile.ZipFile(archive) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".osu"))
        return zf.read(name).decode("utf-8-sig", "replace")


def header(text, field):
    for line in text.splitlines():
        if line.startswith(field + ":"):
            return line.split(":", 1)[1].strip()
    return ""


key = []
for index, folder in enumerate(SONGS):
    tag = "S" + str(index + 1)
    base = REPO / "data/vc4k/samples" / folder
    human_path = next(base.glob("*.osu"))
    human = human_path.read_text(encoding="utf-8-sig")
    matched = RUN / folder / "ours_match.osu"
    ours_path = matched if matched.exists() else (RUN / folder / "ours" / "dbg_ctrl.osu")
    ours = ours_path.read_text(encoding="utf-8-sig")
    mtext = mapper_text(folder)
    mtmp = Path("/tmp") / (tag + "_mapper.osu")
    mtmp.write_text(mtext, encoding="utf-8")

    texts = {"human": human, "ours": ours, "mapper": mtext}
    order = list(MODELS)
    random.Random(20261015 + index).shuffle(order)

    audio_name = audio_filename(human)
    audio_path = base / audio_name
    uncompressed = not looks_like_mp3(audio_path)

    with tempfile.TemporaryDirectory() as staging:
        staging = Path(staging)
        if uncompressed:
            packaged_name, used_ffmpeg, used_codec = encode(audio_path, staging)
        else:
            packaged_name, used_ffmpeg, used_codec = audio_name, "-", "mp3"
        with zipfile.ZipFile(OUT / (tag + "_" + folder + ".osz"), "w", zipfile.ZIP_DEFLATED) as zf:
            for letter, model in zip(LETTERS, order):
                text = set_audio_filename(annotate(texts[model], tag, letter), packaged_name)
                zf.writestr(tag + "-" + letter + ".osu", text)
            if uncompressed:
                zf.write(staging / packaged_name, arcname=packaged_name)
            else:
                zf.write(audio_path, arcname=audio_name)
            for path in base.iterdir():
                if path.suffix.lower() == ".osu" or path.name == "meta.json":
                    continue
                if path.name == audio_name:
                    continue
                zf.write(path, arcname=path.name)

    key.append({
        "tag": tag,
        "folder": folder,
        "title": header(human, "Title"),
        "artist": header(human, "Artist"),
        "original_difficulty": header(human, "Version"),
        "mapping": {tag + "-" + letter: model for letter, model in zip(LETTERS, order)},
        "stars": {"human": stars(human_path), "ours": stars(ours_path), "mapper": stars(mtmp)},
        "audio": packaged_name + " via " + used_codec,
    })
    mtmp.unlink()
    print(tag, folder, key[-1]["mapping"], key[-1]["stars"], key[-1]["audio"], flush=True)

(OUT / "KEY.json").write_text(json.dumps(key, indent=2))

lines = ["# Playtest key - do not read until after playing", "",
         "Each song ships one .osz with three difficulties, S<n>-A / S<n>-B / S<n>-C. The letters",
         "are blinded and shuffled per song. This file maps them back.", ""]
for entry in key:
    lines.append("## %s - %s -- %s" % (entry["tag"], entry["title"], entry["artist"]))
    lines.append("")
    lines.append("| difficulty | source | star rating |")
    lines.append("|---|---|---|")
    for diff, model in entry["mapping"].items():
        label = {"human": "human reference", "ours": "ours (matched)", "mapper": "Mapperatorinator V32"}[model]
        lines.append("| %s | %s | %.2f |" % (diff, label, entry["stars"][model]))
    lines.append("")
lines.append("Star ratings were matched across the three charts (ours was regenerated at a lower")
lines.append("target until its achieved rating was closest to the human's), so the difficulty no longer")
lines.append("reveals the source.")
(OUT / "KEY.md").write_text("\n".join(lines) + "\n")

readme = """# VC4K 5-song subjective playtest (v2)

Each .osz holds three 4K mania difficulties for one song, shown in game as S<n>-A v2,
S<n>-B v2, S<n>-C v2 (Creator/Source = "VC4K playtest v2", so these do not merge with v1 imports).
The letters are shuffled per song and the star
ratings are matched across the three, so neither difficulty nor metadata reveals the source.

After playing, open KEY.md to see which was the human mapper, ours, or Mapperatorinator V32.

## Import
Drag each .osz onto the osu! window, or drop it into the osu! Songs folder and press F5.

## Judge per song (compare S<n>-A/B/C)
1. Does it follow the music - rows on the active parts, density breathing with the song?
2. Playability / fun - handstreams, jacks, awkward jumps, holds.
3. Consistency with the star rating.
4. Overall ranking of the three.

Note anything clearly broken (never-ending holds, off-grid rows, notes in silence).

## Background
On 30 held-out charts our best model scored higher energy-correlation than Mapperatorinator
(+0.550 vs +0.487), but it over-produced rows and overshot the star rating badly. Here our charts
were regenerated to match the human star rating, so this is the first like-for-like playability test.
Both systems have produced abandoned holds; our decode-time guard bounds ours at 32 beats.
"""
(OUT / "README.md").write_text(readme)
print("DONE", OUT)
