import subprocess
import zipfile
from pathlib import Path

from rosu_pp_py import Beatmap, Difficulty

REPO = Path.home() / "vc4k/repo"
RUN = Path.home() / "vc4k_test/mapperator_full"
SONGS = ["1961221_4064579", "587439_1243935", "1602476_3272578",
         "2021201_4209296", "415886_901049"]


def stars(path):
    return Difficulty().calculate(Beatmap(path=str(path))).stars


def codec(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                          "-show_entries", "stream=codec_name", "-of", "default=nk=1:nw=1", str(path)],
                         capture_output=True, text=True)
    return out.stdout.strip() or "?"


print("%-18s %-8s %8s %8s %8s" % ("song", "audio", "human", "ours", "mapper"))
for folder in SONGS:
    base = REPO / "data/vc4k/samples" / folder
    human_path = next(base.glob("*.osu"))
    human = human_path.read_text(encoding="utf-8-sig")
    name = next(line.split(":", 1)[1].strip() for line in human.splitlines()
                if line.startswith("AudioFilename:"))
    ours = RUN / folder / "ours" / "dbg_ctrl.osu"
    with zipfile.ZipFile(next((RUN / folder / "mapper").glob("*.osz"))) as zf:
        mname = next(n for n in zf.namelist() if n.lower().endswith(".osu"))
        mtext = zf.read(mname).decode("utf-8-sig", "replace")
    tmp = Path("/tmp") / ("pt_" + folder + ".osu")
    tmp.write_text(mtext, encoding="utf-8")
    print("%-18s %-8s %8.2f %8.2f %8.2f" % (
        folder, codec(base / name), stars(human_path), stars(ours), stars(tmp)), flush=True)
    tmp.unlink()
