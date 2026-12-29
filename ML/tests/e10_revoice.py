"""Does a new waveform take the source out? The same conversions (a) as they are, (b) through BigVGAN, (c) taken down to pitch and envelopes,
made anew with other noise and minimum phase, and through BigVGAN: nothing of the source's own waveform is left in (c).
   python -m tests.e10_revoice <folder of conversions>   (inside ML/)"""
import subprocess, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch

from zvista import data, hear, synth, vocoder


def main(folder):
    folder = Path(folder)
    C = [c for c in hear.cases(30.0) if c[1] == "speech"]
    out = {k: hear.OUT / f"revoice_{k}" for k in ("vocoder", "anew")}
    for f in out.values():
        f.mkdir(parents=True, exist_ok=True)
    jobs = out["anew"] / "list.txt"
    jobs.write_text("\n".join(f"{folder / (c[0] + '.wav')}|{out['anew'] / (c[0] + '.npy')}|60|600" for c in C), encoding="utf-8")
    subprocess.run([str(data.LAB), "analyse", str(jobs), "6"], check=True, capture_output=True)
    net, mel = vocoder.load("bigvgan"), vocoder.Mel().cuda()
    t0, seconds = time.time(), 0.0
    for c in C:
        x = sf.read(folder / (c[0] + ".wav"), dtype="float32")[0]
        t = np.load(out["anew"] / (c[0] + ".npy"))
        y = synth.render(t[:, 5:85], t[:, 85:165], t[:, 0], len(t) * data.HOP, seed=3)
        for k, z in (("vocoder", x), ("anew", np.asarray(y, np.float32))):
            with torch.inference_mode(), torch.autocast("cuda", torch.float16):
                w = net(mel(torch.from_numpy(z[: len(z) // data.HOP * data.HOP].copy())[None].cuda()))
            w = w.float().cpu().numpy().ravel()
            seconds += len(w) / data.FS
            sf.write(out[k] / (c[0] + ".wav"), w, data.FS, subtype="FLOAT")
    print(f"BigVGAN: {seconds / (time.time() - t0):.1f} times real time with everything around it", flush=True)
    for k, f in (("as it is", folder), ("BigVGAN", out["vocoder"]), ("made anew + BigVGAN", out["anew"])):
        hear.show(k, hear.score(C, f))


if __name__ == "__main__":
    main(sys.argv[1])
