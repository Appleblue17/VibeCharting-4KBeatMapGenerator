import re, sys, tempfile, zipfile
from pathlib import Path
sys.path.insert(0, str(Path.home() / "vc4k/repo/src"))
from vc4k.samples import find_audio
from vc4k.osz import looks_like_mp3, transcode_to_mp3

sample, out = Path(sys.argv[1]), Path(sys.argv[2])
pairs = [arg.split("=", 1) for arg in sys.argv[3:]]
audio = find_audio(sample)
with tempfile.TemporaryDirectory() as tmp:
    if not looks_like_mp3(audio):
        mp3 = Path(tmp) / "audio.mp3"
        transcode_to_mp3(audio, mp3)
        audio = mp3
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(audio, arcname="audio.mp3")
        for label, path in pairs:
            text = Path(path).read_text(encoding="utf-8-sig")
            text = re.sub(r"(?m)^Version:.*$", "Version:" + label, text)
            text = re.sub(r"(?m)^(BeatmapID|BeatmapSetID):.*\n?", "", text)
            text = re.sub(r"(?m)^AudioFilename:.*$", "AudioFilename:audio.mp3", text)
            z.writestr(label + ".osu", text)
print("wrote", out)
