"""Star rating of every A/B/C chart inside the blind bundles."""
import tempfile
import zipfile
from pathlib import Path

from rosu_pp_py import Beatmap, Difficulty

root = Path.home() / "vc4k_test/blind_v3"
for osz in sorted(root.glob("*.osz")):
    with zipfile.ZipFile(osz) as archive:
        for name in sorted(n for n in archive.namelist() if n.endswith(".osu")):
            with tempfile.NamedTemporaryFile(suffix=".osu", delete=False) as handle:
                handle.write(archive.read(name))
                path = handle.name
            result = Difficulty().calculate(Beatmap(path=path))
            print("%-16s %-6s stars %.2f" % (osz.stem, name, float(result.stars)))
