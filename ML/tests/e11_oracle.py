"""Where is the limit: in the way a voice is described, or in what the network answers? Real sentences of the target go the same way as the
conversions: (a) as recorded, (b) through BigVGAN, (c) down to pitch and envelopes and made anew, through BigVGAN, (d) as (c) with envelopes
smoothed over 60 ms (a network that answers with means), (e) as (c) with the melody of another speaker's sentence.
   python -m tests.e11_oracle   (inside ML/)"""
import subprocess
import numpy as np
import soundfile as sf
import torch

from zvista import data, ears, hear, synth, vocoder
from zvista.measure import to16k


def main():
    C = [c for c in hear.cases(30.0) if c[1] == "speech"]
    C = list({c[0].split("_to_")[1]: c for c in C}.values()) + C[:6]
    d = hear.OUT / "oracle"; d.mkdir(parents=True, exist_ok=True)
    (d / "list.txt").write_text("\n".join(f"{c[k]}|{d / (c[0] + f'.{k}.npy')}|60|600" for c in C for k in (2, 4)), encoding="utf-8")
    subprocess.run([str(data.LAB), "analyse", str(d / "list.txt"), "6"], check=True, capture_output=True)
    net, mel = vocoder.load("bigvgan"), vocoder.Mel().cuda()
    E = ears.Ears(); E.background(hear.common("speech"))
    rd = lambda f: sf.read(f, dtype="float32")[0]
    low = lambda x: to16k(x, data.FS).astype(np.float32)

    def speak(x):
        x = np.asarray(x, np.float32)
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            return net(mel(torch.from_numpy(x[: len(x) // data.HOP * data.HOP].copy())[None].cuda())).float().cpu().numpy().ravel()

    rows = {}
    for c in C:
        ref = E.heard(low(rd(c[3])))
        t, s = np.load(d / (c[0] + ".4.npy")), np.load(d / (c[0] + ".2.npy"))
        H, N, f0 = t[:, 5:85].copy(), t[:, 85:165].copy(), t[:, 0].copy()
        make = lambda H, N, f0: speak(synth.render(H, N, f0, len(f0) * data.HOP, seed=3))
        k = np.exp(-0.5 * (np.arange(-6, 7) / 2.6) ** 2); k /= k.sum()
        smooth = lambda a: np.stack([np.convolve(np.pad(a[:, b], 6, mode="edge"), k, "valid") for b in range(a.shape[1])], 1)
        v = f0 > 0
        other = s[:, 0][s[:, 0] > 0]
        m = f0.copy()  # the source's melody, moved to the target's pitch, laid over the voiced frames one after the other
        m[v] = np.resize(other, v.sum()) * np.exp(np.median(np.log(f0[v])) - np.median(np.log(other)))
        x = rd(c[4])
        for name, y in (("as recorded", x), ("BigVGAN", speak(x)), ("made anew", make(H, N, f0)), ("made anew, smoothed 60 ms", make(smooth(H), smooth(N), f0)), ("made anew, other melody", make(H, N, m))):
            rows.setdefault(name, []).append(E.alike(E.heard(low(y)), ref))
    for name, r in rows.items():
        print(f"{name:28s} like the target " + " / ".join(f"{v:.3f}" for v in np.mean(r, 0)), flush=True)


if __name__ == "__main__":
    main()
