import argparse, json, random, re, sys, tempfile, zipfile
from pathlib import Path

REPO = Path.home() / "vc4k/repo"
OUT = Path.home() / "vc4k_test/blind"
RUN = Path.home() / "vc4k_test/mapperator_ft1500"
sys.path.insert(0, str(REPO / "src"))
from vc4k.samples import find_audio
from vc4k.osz import looks_like_mp3, transcode_to_mp3

SONGS = [
    ("928232_1938851", "Somewhere_I_Belong"),
    ("1128596_2422800", "NULCTRL_EX"),
    ("1677199_4399292", "Shoujo_A"),
    ("2170099_4579796", "2DF2"),
]
LABELS = ["A", "B", "C"]

def sanitize(text, label, title, artist):
    text = re.sub(r"(?m)^Version:.*$", "Version:" + label, text)
    text = re.sub(r"(?m)^Creator:.*$", "Creator:-", text)
    text = re.sub(r"(?m)^Tags:.*$", "Tags:", text)
    text = re.sub(r"(?m)^(BeatmapID|BeatmapSetID):.*\n?", "", text)
    text = re.sub(r"(?m)^(TitleUnicode|ArtistUnicode):.*\n?", "", text)
    text = re.sub(r"(?m)^Title:.*$", "Title:" + title, text)
    text = re.sub(r"(?m)^Artist:.*$", "Artist:" + artist, text)
    text = re.sub(r"(?m)^AudioFilename:.*$", "AudioFilename:audio.mp3", text)
    return text

def field(text, key):
    m = re.search(r"(?m)^" + key + r":(.*)$", text)
    return m.group(1).strip() if m else ""

def main():
    parser = argparse.ArgumentParser(description="Bundle ours/mapper/human as randomized A/B/C .osz")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--run", default=str(RUN), help="mapperator outputs root")
    parser.add_argument("--ours-root", default=None, help="defaults to --run")
    parser.add_argument("--ours-subdir", default="ours")
    parser.add_argument("--ours-name", default="ft1500.osu")
    parser.add_argument("--song", action="append", default=[], metavar="FOLDER:NAME",
                        help="override the built-in song list; may be repeated")
    parser.add_argument("--salt", default="",
                        help="extra string in the label-shuffle seed, so a later round gets a new "
                             "A/B/C assignment (default: the round-2 assignment)")
    args = parser.parse_args()
    out = Path(args.out)
    run = Path(args.run)
    ours_root = Path(args.ours_root) if args.ours_root else run
    songs = [tuple(item.split(":", 1)) for item in args.song] or SONGS

    out.mkdir(parents=True, exist_ok=True)
    mapping = {}
    for folder, name in songs:
        sample = REPO / "data/vc4k/samples" / folder
        human = sorted(sample.glob("*.osu"))[0]
        ours = ours_root / folder / args.ours_subdir / args.ours_name
        mapper_files = sorted((run / folder / "mapper").glob("*.osz"))
        if not ours.exists() or not mapper_files:
            print("skip", folder, "ours", ours.exists(), "mapper", len(mapper_files))
            continue
        mapper_osz = mapper_files[0]
        human_text = human.read_text(encoding="utf-8-sig")
        title, artist = field(human_text, "Title"), field(human_text, "Artist")
        audio = find_audio(sample)
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(mapper_osz) as z:
                osu_name = [n for n in z.namelist() if n.endswith(".osu")][0]
                z.extract(osu_name, tmp)
                mapper = Path(tmp) / osu_name
                sources = {"ours": ours, "mapper": mapper, "human": human}
                labels = LABELS[:]
                random.Random(folder + "-blind" + args.salt).shuffle(labels)
                assignment = {key: labels[i] for i, key in enumerate(sources)}
                mapping[name] = dict(assignment)
                if not looks_like_mp3(audio):
                    mp3 = Path(tmp) / "audio.mp3"
                    transcode_to_mp3(audio, mp3)
                    audio = mp3
                with zipfile.ZipFile(out / (name + ".osz"), "w", zipfile.ZIP_DEFLATED) as z:
                    z.write(audio, arcname="audio.mp3")
                    for key, src in sources.items():
                        label = assignment[key]
                        text = sanitize(Path(src).read_text(encoding="utf-8-sig"), label, title, artist)
                        z.writestr(label + ".osu", text)
                print(name, "->", assignment, "|", title, "|", artist)
    (out / "blind_map.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print("wrote blind_map.json")

if __name__ == "__main__":
    main()
