"""What the Maker learns from (maker.py): for every recording of a pool, how it sounds to an early layer of HuBERT, and the spectrogram that BigVGAN reads.
What is said (content.npy), the performance (perf.npy) and the envelopes (env.npy) are there already (prepare.py).

    python -m zvista.sounds <pool>[:minutes of every voice] ..        (inside ML/)      about 200 times faster than real time"""
import sys, time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from . import data, hubert, vocoder

LAYER, TONE = 6, 256  # of twelve: early enough to hear who speaks, late enough to know what is said; its main axes, evened out
BASIS = data.audio.ROOT / "ML/exports/sound_basis.npz"


def _load(r):
    x = data.load_clean(r["path"], (r["n"] + 1) * data.HOP / data.FS if r.get("start") else None, r.get("start", 0.0))
    return (x[0][: r["n"] * data.HOP], x[1]) if x is not None else None


class Hearing:
    """Both views of a sound, from the samples."""
    def __init__(self, axes=True):
        self.net, self.mel = hubert.load("hubert_base"), vocoder.Mel().cuda()
        self.axes = [torch.from_numpy(np.asarray(v, np.float32)).cuda() for v in (lambda z: (z["mean"], z["axes"] / z["scale"]))(np.load(BASIS))] if axes else None

    def tone(self, h):
        return (h.float() - self.axes[0]) @ self.axes[1]

    @torch.inference_mode()
    def __call__(self, x44, x16):
        with torch.autocast("cuda", torch.float16):
            h = self.net(torch.from_numpy(np.ascontiguousarray(x16, np.float32)).cuda()[None], (LAYER,))[0][0]
        m = self.mel(torch.from_numpy(np.ascontiguousarray(x44, np.float32)).cuda()[None])[0].T
        return (self.tone(h) if self.axes else h.float()), m


def basis(pools, each=60, seed=1):
    """Main axes of the layer over all kinds of voices, read and acted, spoken and sung."""
    ear, rng, H = Hearing(False), np.random.default_rng(seed), []
    with ProcessPoolExecutor(6) as ex:
        for name in pools:
            p = data.Pool(name); pick = [p.items[int(i)] for i in rng.choice(len(p.items), min(each, len(p.items)), replace=False)]
            H.append(torch.cat([ear(*x)[0][::3] for x in ex.map(_load, pick) if x is not None])[:6000]); print(f"  {name}: {len(H[-1])}", flush=True)
    h = torch.cat(H).double(); m = h.mean(0); v, u = torch.linalg.eigh(torch.cov(h.T)); v, u = v.flip(0), u.flip(1)
    np.savez(BASIS, mean=m.cpu().numpy(), axes=u[:, :TONE].cpu().numpy(), scale=v[:TONE].sqrt().cpu().numpy()); print(f"{TONE} axes keep {100 * float(v[:TONE].sum() / v.sum()):.1f} %", flush=True)


def main(*pools):
    pools = [(p.split(":")[0], float(p.split(":")[1]) if ":" in p else 1e9) for p in pools]
    if not BASIS.exists(): basis([p for p, _ in pools])
    ear = Hearing()
    for name, minutes in pools:
        p, t0 = data.Pool(name), time.time()
        if (p.dir / "tone.npy").exists():
            print(name, "is ready"); continue
        n50 = max(r["at50"] + r["n50"] for r in p.items); n = max(r["at"] + r["n"] for r in p.items)
        S = np.lib.format.open_memmap(p.dir / "tone.new.npy", "w+", np.float16, (n50, TONE))
        if hasattr(p, "sound"):  # heard before: only turned
            for a in range(0, n50, 100000): S[a: a + 100000] = ear.tone(torch.from_numpy(np.array(p.sound[a: a + 100000])).cuda()).half().cpu().numpy()
            S.flush(); del S; (p.dir / "tone.new.npy").replace(p.dir / "tone.npy"); print(f"{name}: turned in {time.time() - t0:.0f} s", flush=True); continue
        M = np.lib.format.open_memmap(p.dir / "look.new.npy", "w+", np.float16, (n, 128)); had, todo = {}, []
        rng = np.random.default_rng(5)
        for i in rng.permutation(len(p.items)):
            r = p.items[int(i)]
            if had.get(r["speaker"], 0) < minutes * 60 * data.FS / data.HOP: had[r["speaker"]] = had.get(r["speaker"], 0) + r["n"]; todo.append(int(i))
        todo.sort(); frames, done, ok = sum(p.items[i]["n"] for i in todo), 0, np.zeros((len(p.items), 1), bool)
        with ProcessPoolExecutor(6) as ex:
            for k_, (i, x) in enumerate(zip(todo, ex.map(_load, [p.items[i] for i in todo], chunksize=8))):
                r = p.items[i]
                if x is None: continue
                h, m = ear(*x); k = min(len(h), r["n50"]); S[r["at50"]: r["at50"] + k] = h[:k].half().cpu().numpy(); S[r["at50"] + k: r["at50"] + r["n50"]] = S[r["at50"] + k - 1]
                k = min(len(m), r["n"]); M[r["at"]: r["at"] + k] = m[:k].half().cpu().numpy(); M[r["at"] + k: r["at"] + r["n"]] = M[r["at"] + k - 1]; done += r["n"]; ok[i] = True
                if k_ % 1000 == 999:
                    s = time.time() - t0; print(f"  {name}: {k_ + 1} of {len(todo)}, {s:.0f} s, {s * (frames / done - 1):.0f} s left", flush=True)
        S.flush(); M.flush(); del S, M; np.save(p.dir / "heard.npy", ok)
        for k in ("tone", "look"): (p.dir / f"{k}.new.npy").replace(p.dir / f"{k}.npy")
        print(f"{name}: {done * data.HOP / data.FS / 3600:.1f} hours in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
