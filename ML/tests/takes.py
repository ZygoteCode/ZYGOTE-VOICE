"""Recordings as the plug-in hears them: its own analysis, a trained Listener, and everything that the core wants to know."""
import subprocess
from pathlib import Path
import numpy as np
import torch

from zvista import batches, data, hear, judge
from zvista.net import BANDS, FLOORS, Listener

D = hear.OUT / "takes"


def takes(wavs, low=60, high=600):
    """Analysis of the plug-in for a list of files, all at once."""
    D.mkdir(parents=True, exist_ok=True)
    names = {w: D / (Path(w).stem + ".npy") for w in wavs}
    (D / "list.txt").write_text("\n".join(f"{w}|{n}|{low}|{high}" for w, n in names.items()), encoding="utf-8")
    subprocess.run([str(data.LAB), "analyse", str(D / "list.txt"), "6"], check=True, capture_output=True)
    return {w: np.load(n) for w, n in names.items()}


class Voice:
    """Everything the core wants to know of a recording."""
    def __init__(self, t, ear, normal=None):
        self.perf, self.env = t[:, :5], t[:, 5:165]
        s = batches.style(self.perf, self.env)
        self.normal = normal or batches.Speaker(self.perf, *s)
        self.style, self.loud = s, t[:, 4]
        T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float().cuda()[None]
        with torch.inference_mode(), torch.autocast("cuda", torch.float16):
            self.content = ear(Listener.see(T(t[:, 5:]), T(self.perf), torch.full((1, 1, 1), self.normal.top, device="cuda")))
        self.y = np.maximum(self.env - self.loud[:, None], FLOORS)

    def dict(self, out_lf=None):
        p = batches.performance(self.perf, *self.style, self.normal, out_lf)
        d = judge.tensors((self.content[0].float().cpu().numpy(), p, self.y, self.loud), self.normal, np.ones(2 * BANDS, np.float32), "cuda")
        return d
