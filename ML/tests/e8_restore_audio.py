"""Identity restoration on finished sound, with a known truth: recordings of a voice are bent (a smooth equaliser of up to 9 dB, throat 4 % longer or
shorter), and the plug-in gives them back to the same voice with the preset "Consistent Takes" or "My Own Voice".
   python -m tests.e8_restore_audio <folder of .zvn>   (inside ML/)"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import soundfile as sf

from zvista import data, hear
from zvista.measure import log_mel, to16k
from pesq import pesq

ROOT = data.audio.ROOT


def bend(x, rng, fs=data.FS):
    """Equaliser with six knots and a stretch of the envelope by resampling the spectrum of 23 ms frames (phase kept): a colour, no noise."""
    n, h = 1024, 256
    w = np.sin(np.pi * (np.arange(n) + 0.5) / n)
    f = np.fft.rfftfreq(n, 1 / fs)
    knots = rng.uniform(-9, 9, 6)
    gain = 10 ** (np.interp(np.log(np.maximum(f, 60)), np.linspace(np.log(60), np.log(20000), 6), knots) / 20)
    y = np.zeros(len(x) + n)
    p = np.pad(x, (0, n))
    for a in range(0, len(x), h):
        y[a: a + n] += np.fft.irfft(np.fft.rfft(p[a: a + n] * w) * gain) * w * 0.5
    y = y[: len(x)]
    return y * np.sqrt(np.sum(x ** 2) / np.sum(y ** 2))


def main(models):
    rng = np.random.default_rng(8)
    presets = {p["name"]: p["parameters"] for p in json.loads((ROOT / "Presets/factory.json").read_text(encoding="utf-8"))["presets"]}
    folder = hear.OUT / "restore"; folder.mkdir(parents=True, exist_ok=True)
    C = [c for c in hear.cases(30)]
    jobs, rows = [], []
    for i, (n, kind, _, ref, target) in enumerate(C[::3]):
        x = sf.read(target)[0]
        sf.write(folder / f"{i}.bent.wav", bend(x, rng).astype(np.float32), data.FS, subtype="FLOAT")
        for name in ("Consistent Takes", "My Own Voice", "Two Sessions Matched"):
            s = []
            for k, v in presets[name].items():
                labels = dict(pitchMode=["Match Voice", "Match Octave", "As Performed"], material=["Auto", "Speech", "Singing"])
                s.append(f"{k}={labels[k].index(v) if k in labels else (int(v) if isinstance(v, bool) else v)}")
            out = folder / f"{i}.{name.replace(' ', '_')}.wav"
            jobs.append(f"{folder / f'{i}.bent.wav'}|{out}|{ref}|60|{600 if kind == 'speech' else 1100}|quality=2;{';'.join(s)}")
            rows.append((name, x, out, folder / f"{i}.bent.wav"))
    (folder / "jobs.txt").write_text("\n".join(jobs), encoding="utf-8")
    print(subprocess.run([str(data.LAB), "perform", models, str(folder / "jobs.txt"), "6"], capture_output=True, text=True).stdout.strip())
    def far(a, b):
        A, B = log_mel(a), log_mel(b)
        loud = A.max(1) > A.max() - 45
        d = (A - B)[loud]; d -= d.mean()
        return float(np.sqrt(np.mean(np.square(d[:, :110]).clip(max=900))))
    for name in dict.fromkeys(r[0] for r in rows):
        R = [(far(x, sf.read(b)[0]), far(x, sf.read(o)[0])) for n, x, o, b in rows if n == name]
        print(f"{name:24s} distance to the untouched recording: {np.mean([r[0] for r in R]):.2f} dB as it came, {np.mean([r[1] for r in R]):.2f} dB after; better in {sum(r[1] < r[0] for r in R)} of {len(R)}")


if __name__ == "__main__":
    main(str(Path(sys.argv[1]).resolve()))
