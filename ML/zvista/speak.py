"""Whole recordings through the Maker: a voice from its reference, and a sentence of somebody else in it. For the laboratory.

    python -m zvista.speak <run> <source.wav> <reference.wav> <out.wav>        (inside ML/)"""
import subprocess, sys, tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import data, hubert, maker, vocoder
from .measure import to16k
from .sounds import BASIS, LAYER


def tracks(files, lo=60, hi=600, lab=None):
    """Pitch, loudness and envelopes of recordings, by the analyser of the plug-in."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d).as_posix()
        Path(d + "/l.txt").write_text("\n".join(f"{f}|{d}/{i}.npy|{lo}|{hi}" for i, f in enumerate(files)), encoding="utf-8")
        subprocess.run([str(lab or data.LAB), "analyse", d + "/l.txt", "6"], check=True, capture_output=True)
        return [np.load(f"{d}/{i}.npy")[:, :165] for i in range(len(files))]


class Speaker:
    def __init__(self, run, kind="bigvgan"):
        s = torch.load(maker.RUNS / run / "maker.pt", map_location="cpu", weights_only=True)
        self.net = maker.Maker(**s["shape"]).cuda(); self.net.load_state_dict(s["net"]); self.net.eval().requires_grad_(False)
        self.ear, self.mel, self.sing = hubert.load("hubert_base"), vocoder.Mel().cuda(), vocoder.load(kind)
        b = data.basis(); self.mean, self.axes = (torch.from_numpy(np.asarray(b[k])).float().cuda() for k in ("mean", "axes")); z = np.load(BASIS); self.tone = [torch.from_numpy(np.asarray(v, np.float32)).cuda() for v in (z["mean"], z["axes"] / z["scale"])]

    @torch.inference_mode()
    def hear(self, file, track):
        """What is said, how it sounds, how it looks; pitch and loudness."""
        x = file if isinstance(file, np.ndarray) else sf.read(file, dtype="float32")[0]
        n = min(len(x) // data.HOP, len(track)); x = x[: n * data.HOP]; x16 = to16k(x, data.FS).astype(np.float32)
        with torch.autocast("cuda", torch.float16): s, c = self.ear(torch.from_numpy(x16).cuda()[None], (LAYER, 12))
        c = (c.float() - self.mean) @ self.axes
        t = torch.from_numpy(track[:n]).float().cuda()[None]; m = c.shape[1]; at = (((torch.arange(n, device="cuda") + 0.5) * maker.FRAME - 0.0125) / 0.02).clamp(0, m - 1); i = at.floor().long().clamp(max=m - 2); u = (at - i)[None, :, None]
        c = c - c.mean(1, keepdim=True); shape = t[..., 5:165] - t[..., 4:5]
        return dict(said=c[:, i] * (1 - u) + c[:, i + 1] * u, sound=(s.float() - self.tone[0]) @ self.tone[1], at50=at.round().long()[None], look=self.mel(torch.from_numpy(x).cuda()[None]).transpose(1, 2), f0=t[..., 0], loudness=t[..., 4],
                    loud=t[..., 4] - torch.quantile(t[..., 4], 0.95), shape=torch.cat([shape[..., :80].clamp(min=-75), shape[..., 80:].clamp(min=-100)], -1), n=n)

    @torch.inference_mode()
    def voice(self, heard):
        """heard: one or more recordings of a person"""
        v = {k: torch.cat([h[k] for h in heard], 1) for k in ("said", "sound", "look", "f0", "loudness", "loud", "shape")}
        n = np.cumsum([0] + [h["sound"].shape[1] for h in heard]); v["at50"] = torch.cat([h["at50"] + int(k) for h, k in zip(heard, n)], 1); one = lambda x: torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        v["person"], v["middle"] = maker.Maker.person(v["sound"], v["look"], v["f0"] > 0, torch.log2(v["f0"].clamp(min=40)), one(v["sound"]), one(v["look"])); v["top"] = torch.quantile(v["loudness"], 0.95); return v

    @torch.inference_mode()
    def make(self, source, voice, octaves=None, sketch=False, steps=8, chance=1.0, push=0.0):
        """The sentence of the source in the voice; octaves: None = to the usual pitch of the voice. Returns the spectrogram."""
        f = source["f0"]
        got = maker.borrow(dict(query=source["said"], voiced=f > 0, loud=source["loud"], keys=voice["said"], voiced_k=voice["f0"] > 0, loud_k=voice["loud"], shape=voice["shape"], sound=voice["sound"], at50=voice["at50"]))
        if octaves is None: octaves = float(voice["middle"]) - float(torch.log2(f[f > 0]).mean())
        normal, spread = maker.usual(maker.style(source["shape"], f), (f > 0) & (source["loud"] > -25)); manner = ((maker.style(source["shape"], f) - normal[:, None]) / spread[:, None]).clamp(-3, 3) / 2
        with torch.autocast("cuda", torch.float16):
            a = (got, torch.where(f > 0, f * 2 ** octaves, f), source["loud"] + voice["top"], manner, voice["person"], voice["middle"]); c = self.net.told(*a)
            return c["sketch"].float() * 2 - 5 if sketch else self.net.walk(c, steps, chance, plain=self.net.told(*a, drop=torch.ones(1, dtype=torch.bool, device=f.device)) if push else None, push=push)

    @torch.inference_mode()
    def sound(self, look):
        with torch.autocast("cuda", torch.float16): return self.sing(look.transpose(1, 2)).float().cpu().numpy().reshape(-1)


def main(run, source, reference, out):
    s = Speaker(run); a, b = tracks([source, reference]); y = s.sound(s.make(s.hear(source, a), s.voice([s.hear(reference, b)])))
    sf.write(out, y, data.FS, subtype="FLOAT"); print(out, round(len(y) / data.FS, 1), "s")


if __name__ == "__main__":
    main(*sys.argv[1:])
