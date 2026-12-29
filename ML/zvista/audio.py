"""Reading and resampling of recordings, pitch tracks of the ZYGOTE TUNE analyser. Files are data: nothing in them is executed."""
import csv, os, subprocess, tempfile
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
DEV = ROOT.parent
TRACKER = DEV / "ZYGOTE-TUNE/Research/Tools/zygote_tune_render.exe"
SPEECH = DEV / "ZYGOTE-REPAIR/ML/data"
SINGING = DEV / "ZYGOTE-TUNE/Research/Datasets/VocalSet/extracted/FULL"


def load(path, fs=44100, start=0.0, seconds=None):
    """Mono float32 at fs, through ffmpeg (soxr is not in every build, so its own resampler with a long filter)."""
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start)] + (["-t", str(seconds)] if seconds else []) + [
        "-i", str(path), "-ac", "1", "-af", f"aresample={fs}:filter_size=64:cutoff=0.97", "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def track(x, fs=44100, lo=60, hi=1100, lag=16):
    """times (s), f0 (Hz), voiced (0/1), table of the other columns."""
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.wav"), os.path.join(d, "a.csv")
        sf.write(a, np.clip(x, -1, 1), fs, subtype="FLOAT")
        subprocess.run([str(TRACKER), "--analyze", a, b, "--min", str(lo), "--max", str(hi), "--lag", str(lag)], check=True, capture_output=True)
        with open(b) as f:
            head = next(csv.reader(f))
            data = np.loadtxt(f, delimiter=",", ndmin=2)
    col = {h: data[:, i] for i, h in enumerate(head)}
    return col["time_s"], col["f0_hz"], col["voiced"], col


def hum_free(x, fs=44100, cut=45.0):
    """Studio rumble is no voice: a zero-phase high-pass."""
    n = len(x)
    size = 1
    while size < n + fs:
        size *= 2
    f = np.fft.rfftfreq(size, 1 / fs)
    g = 1 / (1 + (cut / np.maximum(f, 1e-3)) ** 6)
    return np.fft.irfft(np.fft.rfft(x, size) * g, size)[:n].astype(np.float32)
