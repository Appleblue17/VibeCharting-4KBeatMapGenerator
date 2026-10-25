from pathlib import Path
p = Path.home() / "mapperatorinator/osuT5/osuT5/dataset/data_utils.py"
text = p.read_text()
old = """    file = Path(file)
    audio = AudioSegment.from_file(file)
    audio.frame_rate = int(audio.frame_rate * speed)
    audio = audio.set_frame_rate(sample_rate)
    audio = audio.set_channels(1)
    samples = np.array(audio.get_array_of_samples()).astype(np.float32)
    return normalize_audio_samples(samples) if normalize else samples"""
new = """    file = Path(file)
    # Decode with ffmpeg directly: pydub shells out to ffprobe, which failed on the cluster's
    # GPU nodes while the ffmpeg binary works. This path handles mp3/ogg/wav/flac + mono/resample.
    import shutil
    import subprocess
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None and speed == 1.0:
        result = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(file), "-f", "f32le", "-ac", "1",
             "-ar", str(int(sample_rate)), "-"],
            capture_output=True,
        )
        if result.returncode == 0 and result.stdout:
            samples = np.frombuffer(result.stdout, dtype="<f4").astype(np.float32)
            return normalize_audio_samples(samples) if normalize else samples
    audio = AudioSegment.from_file(file)
    audio.frame_rate = int(audio.frame_rate * speed)
    audio = audio.set_frame_rate(sample_rate)
    audio = audio.set_channels(1)
    samples = np.array(audio.get_array_of_samples()).astype(np.float32)
    return normalize_audio_samples(samples) if normalize else samples"""
assert old in text, "target block not found"
p.write_text(text.replace(old, new, 1))
print("patched", p)
