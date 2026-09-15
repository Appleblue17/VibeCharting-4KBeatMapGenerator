"""Beat-aligned log-Mel audio front-end.

One mel frame per 1/48-beat slot, so frames line up 1:1 with the tokenizer's POS grid
(R = 48 in tokenizer.py). Follows GOCT's pipeline
(external/goct_ismir2023/2_generate_dataset/h5pyize_dataset.py): take a fixed window at
each slot's sample offset, power spectrum, mel filterbank, then log.

We keep GOCT's settings (80 mel bins, 512-sample FFT window, log10) so the Stage 0
baseline and our model see comparable input; the departure is the multi-rate conv stem
that runs on top of this (ARCHITECTURE.md section 5).
"""
from __future__ import annotations

import numpy as np

from .timing import TimingSchedule

R = 48              # grid slots per beat (must match tokenizer.R)
SAMPLE_RATE = 44100
N_MELS = 80
FFT_SIZE = 512
LOG_EPS = 1e-10


def _load_ffmpeg(path, sr: int) -> np.ndarray:
    """Decode with ffmpeg to mono float32 at sr (fallback when libsndfile chokes)."""
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("could not decode {} and ffmpeg is not available".format(path))
    command = [
        ffmpeg, "-v", "error", "-i", str(path),
        "-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1",
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError("ffmpeg failed on {}: {}".format(
            path, result.stderr.decode("utf-8", "replace")[-300:]))
    return np.frombuffer(result.stdout, dtype="<f4").astype(np.float32, copy=True)


def load_mono(path, sr: int = SAMPLE_RATE):
    """Load an audio file as mono float32 at sr.

    libsndfile reports some valid long Ogg Opus files as malformed part-way through; when
    soundfile fails we fall back to ffmpeg (if installed) so a corpus fetch does not need
    per-file validation.
    """
    import librosa
    import soundfile as sf

    try:
        y, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if file_sr != sr:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    except Exception:
        y = _load_ffmpeg(path, sr)
    return np.ascontiguousarray(y, dtype=np.float32), sr


def slot_times_ms(schedule: TimingSchedule, n_slots: int) -> np.ndarray:
    """Absolute millisecond time of each 1/48-beat slot (slot 0 = musical beat 0)."""
    return np.array([schedule.time_at(k / R) for k in range(n_slots)], dtype=np.float64)


def log_mel(
    y: np.ndarray,
    sr: int,
    times_ms,
    *,
    n_mels: int = N_MELS,
    fft_size: int = FFT_SIZE,
    log: bool = True,
) -> np.ndarray:
    """Log-Mel frames at the given times: one frame per time, shape (T, n_mels).

    The window starts at each time's sample offset and is zero-padded at the audio
    edges, so slots before the audio (negative times) still produce finite frames.
    """
    import librosa

    starts = np.round(np.asarray(times_ms, dtype=np.float64) * sr / 1000.0).astype(np.int64)
    frames = np.zeros((len(starts), fft_size), dtype=np.float32)
    if len(y):
        offsets = np.arange(fft_size)
        for begin in range(0, len(starts), 8192):
            chunk = starts[begin : begin + 8192]
            indices = chunk[:, None] + offsets[None, :]
            valid = (indices >= 0) & (indices < len(y))
            gathered = y[np.clip(indices, 0, len(y) - 1)]
            frames[begin : begin + len(chunk)] = np.where(valid, gathered, 0.0)

    power = np.abs(np.fft.rfft(frames, n=fft_size, axis=1)) ** 2
    mel_basis = librosa.filters.mel(sr=sr, n_fft=fft_size, n_mels=n_mels)
    mel = power @ mel_basis.T
    if log:
        mel = np.log10(mel + LOG_EPS)
    return mel.astype(np.float32)


def log_mel_for_song(
    audio_path,
    schedule: TimingSchedule,
    *,
    sr: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    fft_size: int = FFT_SIZE,
    n_slots: int | None = None,
    log: bool = True,
):
    """Whole-song beat-aligned log-Mel.

    Returns (mel, times_ms) with mel of shape (n_slots, n_mels); n_slots defaults to the
    number of slots needed to cover the audio.
    """
    y, sr = load_mono(audio_path, sr=sr)
    duration_ms = len(y) * 1000.0 / sr
    if n_slots is None:
        n_slots = max(1, int(np.ceil(schedule.beat_at(duration_ms) * R)))
    times = slot_times_ms(schedule, n_slots)
    return log_mel(y, sr, times, n_mels=n_mels, fft_size=fft_size, log=log), times
