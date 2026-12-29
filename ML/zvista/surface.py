"""What a spectrogram of a voice shows beyond the sound made from its pitch and envelopes: 128 numbers a frame, for the engine for files. The part that
all voices share is one matrix behind the features of a core, a ridge regression over many voices; the part of a single voice is solved from its
reference, with the prior of the breath (docs/architecture/large_engine.md). The plug-in measures it with its own code, and so does this file.

    python -m zvista.surface <run> <ear>        (inside ML/; adds it to the Finish of a trained core)"""
import subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import batches, data, judge
from .train import POOLS, RUNS

BANDS = 128


def measure(items, threads=5):
    """[(frames, 128)] for items of pools, by the engine of the plug-in."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d).as_posix()
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(lambda k: sf.write(f"{d}/{k}.wav", data.sound_of(items[k]), data.FS, subtype="FLOAT"), range(len(items))))
        lines = [f"{d}/{k}.wav|{d}/{k}.f32|" + ("55|1100" if r["kind"] == "singing" else "60|600") for k, r in enumerate(items)]
        Path(d + "/jobs.txt").write_text("\n".join(lines), encoding="utf-8")
        subprocess.run([str(data.LAB), "surface", d + "/jobs.txt", str(threads)], check=True)
        out = []
        for k, r in enumerate(items):
            s = np.fromfile(f"{d}/{k}.f32", np.float32).reshape(-1, BANDS)
            out.append(np.pad(s, ((0, max(0, r["n"] - len(s))), (0, 0)))[: r["n"]])
        return out


@torch.inference_mode()
def common(m, corpus, voices=200, seconds=12.0, ridge=30.0, seed=3):
    """(features + 1, 128): the matrix that all voices share. Half of the voices sing, as in the training."""
    rng = np.random.default_rng(seed)
    kinds = {n: corpus.items[corpus.speakers[n][0]]["corpus"] in ("vocalset", "gtsinger") for n in corpus.names}
    short = lambda n: [int(i) for i in rng.permutation(corpus.speakers[n]) if 60 <= corpus.items[i]["n"] <= 1300]  # chapters would have to be analysed as a whole
    sing, say = ([n for n in rng.permutation(corpus.names) if kinds[n] == s and short(n)] for s in (True, False))
    names = [*sing[: voices // 2], *say[: voices - len(sing[: voices // 2])]]
    cuts, by = [], {}
    for n in names:
        left = int(seconds * 86.13)
        for i in short(n):
            if left < 60: break
            cuts.append(i); by.setdefault(n, []).append(len(cuts) - 1); left -= corpus.items[i]["n"]
    R = measure([corpus.pools[corpus.items[i]["pool"]].items[corpus.items[i]["index"]] for i in cuts])
    dev, n = next(m.parameters()).device, m.features.out_features + 1
    S, B, power, w_all = torch.zeros(n, n, dtype=torch.float64, device=dev), torch.zeros(n, BANDS, dtype=torch.float64, device=dev), 0.0, 0.0
    for name, ks in by.items():
        raw = [corpus.cut(cuts[k], 0, corpus.items[cuts[k]]["n"]) for k in ks]
        q = judge.tensors([np.concatenate([r[j] for r in raw]) for j in range(4)], corpus.normal[name], corpus.items[cuts[ks[0]]]["seen"], dev)
        with torch.autocast("cuda", torch.float16):
            phi = m.phi(q["content"], q["perf"], m.identity(q["y"], q["perf"], q["content"], torch.ones_like(q["wn"])))
        x, w = m.extend(phi)[0].double(), q["wn"][0].double() / len(q["wn"][0])  # every voice counts the same
        r = torch.from_numpy(np.concatenate([R[k] for k in ks])).to(dev).double()
        S += (x * w[:, None]).T @ x * 1000; B += (x * w[:, None]).T @ r * 1000
        power += float((r.square().mean(1) * w).sum() * 1000); w_all += float(w.sum() * 1000)
    W = torch.linalg.solve(S + ridge * torch.eye(n, device=dev), B)
    left = (power * BANDS - 2 * float((W * B).sum()) + float((W * (S @ W)).sum())) / (w_all * BANDS)
    print(f"surface of {len(by)} voices: {8.686 * (power / w_all) ** 0.5:.2f} dB beyond the envelopes, {8.686 * max(left, 0) ** 0.5:.2f} dB with the part that all share", flush=True)
    return W.float()


if __name__ == "__main__":
    from .net import CORE_REACH, Core
    run, ear = sys.argv[1], sys.argv[2]
    t0 = time.time()
    p = RUNS / run / "net.pt"
    s = torch.load(p, map_location="cuda", weights_only=True)
    m = Core(d=s["shape"]["d"], features=s["shape"]["features"], ahead=CORE_REACH[s["shape"]["reach"]]).cuda().eval()
    m.load_state_dict(s["net"])
    s["finish"]["surface"] = common(m, batches.Corpus(POOLS, "train", ear=ear)).cpu()
    torch.save(s, p)
    print(f"{time.time() - t0:.0f} s")
