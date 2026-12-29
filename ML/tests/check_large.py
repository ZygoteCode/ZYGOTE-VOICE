"""The big networks as the plug-in runs them (ONNX Runtime, C++, in pieces) against the laboratory (PyTorch, as a whole).
   python -m tests.check_large [card or -1] [seconds]   (inside ML/)"""
import subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from zvista import data, hubert, rmvpe, vocoder

DEV = "cpu"


@torch.inference_mode()
def main(card="-1", seconds="26"):
    torch.set_num_threads(4)
    rs = [r for r in data.recordings(("vctk",)) if data.split_of(r["corpus"], r["speaker"]) == "valid"]
    x = np.concatenate([data.load_clean(rs[i]["path"])[0] for i in range(0, 200, 9)])[: int(float(seconds) * data.FS)]
    x = x[: len(x) // 512 * 512]
    with tempfile.TemporaryDirectory() as d:
        sf.write(f"{d}/x.wav", x, data.FS, subtype="FLOAT")
        t = time.time()
        r = subprocess.run([str(data.LAB), "large", str(data.audio.ROOT / "ML/data/large"), f"{d}/x.wav", f"{d}/y", card], capture_output=True, text=True)
        print(r.stdout.strip(), r.stderr.strip(), f"{time.time() - t:.0f} s with loading")
        c = np.fromfile(f"{d}/y.content", np.float32).reshape(-1, 256); p = np.fromfile(f"{d}/y.pitch", np.float32).reshape(-1, 2); m = np.fromfile(f"{d}/y.mel", np.float32).reshape(-1, 128); y = sf.read(f"{d}/y.wav", dtype="float32")[0]
    # the same 16 kHz for the laboratory, by a transform of the whole
    size = 441 * 1024
    while size < len(x) + data.FS: size *= 2
    X = np.fft.rfft(x, size); small = size // 441 * 160
    x16 = (np.fft.irfft(X[: small // 2 + 1], small) * small / size)[: len(x) * 160 // 441].astype(np.float32)
    b = data.basis()
    h = (hubert.load("hubert_base", DEV)(torch.from_numpy(x16)[None])[0][0].numpy() - b["mean"]) @ b["axes"]
    w = data.at_frames(h, len(c))
    print(f"content: difference {np.sqrt(np.mean((c - w) ** 2) / np.mean(w ** 2)) * 100:.1f} % (the laboratory hears the recording as a whole, the plug-in in pieces of 20 s)")
    f, sure = rmvpe.track(rmvpe.load(DEV), x16)
    n = min(len(f), len(p)); f, q = f[:n], p[:n, 0]; both = (f > 0) & (q > 0)
    print(f"pitch: median difference {np.median(1200 * np.abs(np.log2(f[both] / q[both]))):.2f} cents, voicing the same {np.mean((f > 0) == (q > 0)) * 100:.1f} %")
    M = vocoder.Mel()(torch.from_numpy(x)[None])[0].T.numpy()
    print(f"spectrogram: largest difference {np.abs(M[: len(m)] - m).max():.4f}")
    k = slice(100 * 512, 300 * 512)
    v = vocoder.load("bigvgan", DEV)(torch.from_numpy(m[None, 60:340].transpose(0, 2, 1).copy()))[0].numpy()[40 * 512: 240 * 512]
    print(f"sound: difference {10 * np.log10(np.mean((v - y[k]) ** 2) / np.mean(v ** 2)):.1f} dB under the voice")


if __name__ == "__main__":
    main(*sys.argv[1:])
