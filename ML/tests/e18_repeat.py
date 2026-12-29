"""How far apart are two takes of the same phrase by the same singer? Nothing can predict a take better than that by its words alone; what is
nearer than another take is a mean, and what is left has to be drawn, not told. GTSinger holds the same phrases several times.
   python -m tests.e18_repeat <ear> [pairs]   (inside ML/)"""
import json, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
import torch

from zvista import batches, data, judge
from zvista.train_listener import load as load_ear
from .takes import D, Voice, takes

R = data.audio.ROOT / "ML/data/gtsinger"


@torch.inference_mode()
def main(ear="pilot-ear-studio", count=60):
    ear = load_ear(ear)
    by = defaultdict(list)
    for f in json.loads((R / "index.json").read_text(encoding="utf-8")):
        if f["group"] == "Control_Group":
            by[f["singer"], f["song"], f["n"]].append(f)
    rng = np.random.default_rng(1)
    todo = [v for v in by.values() if len(v) > 1]
    print(len(todo), "phrases that the same singer has recorded more than once", flush=True)
    J = [tuple(rng.permutation(len(todo[k]))[:2]) + (k,) for k in rng.permutation(len(todo))[: int(count)]]
    folder = D / "repeat"; folder.mkdir(parents=True, exist_ok=True)

    def ready(f):
        to = folder / f"{f['singer']}_{f['technique']}_{f['sha256'][:10]}.wav"
        if not to.exists():
            sf.write(to, data.load_clean(R / f["file"])[0], data.FS, subtype="FLOAT")
        return str(to)
    pairs = [(todo[k][a], todo[k][b]) for a, b, k in J]
    same = sum(a["sha256"] == b["sha256"] for a, b in pairs)
    print(same, "of them are the very same file", flush=True)
    pairs = [(a, b) for a, b in pairs if a["sha256"] != b["sha256"]]
    with ThreadPoolExecutor(6) as ex:
        W = list(ex.map(ready, [f for p in pairs for f in p]))
    A = takes(W)
    rows = []
    for i, (a, b) in enumerate(pairs):
        va, vb = Voice(A[W[2 * i]], ear), Voice(A[W[2 * i + 1]], ear)
        if min(len(va.y), len(vb.y)) < 90 or max(len(va.y), len(vb.y)) > 1600:
            continue
        ca, cb = va.content[0].float().cpu().numpy(), vb.content[0].float().cpu().numpy()
        path, cost = batches.warp(ca - ca.mean(0), cb - cb.mean(0))
        w = torch.from_numpy(path.astype(int)).cuda()
        qa, qb = va.dict(), vb.dict()
        both = (qa["perf"][..., 0] == qb["perf"][:, w, 0]).float()
        f0 = judge.pitch_of(qa["perf"])
        y = judge.level(qb["y"][:, w], f0)
        e = judge.Exam.error(y, qa["y"], qa["wh"] * both * qb["wh"][:, w], qa["wn"] * both * qb["wn"][:, w], qa["r"], qa["seen"])
        # against a stranger to the words: the same take shifted by half its length
        z = judge.level(qa["y"].roll(len(va.y) // 2, 1), f0)
        s = judge.Exam.error(z, qa["y"], qa["wh"] * qa["wh"].roll(len(va.y) // 2, 1), qa["wn"], qa["r"], qa["seen"])
        lf = lambda v: np.median(np.log2(v.perf[v.perf[:, 0] > 0, 0])) if (v.perf[:, 0] > 0).any() else 0
        rows.append((a["singer"], cost, e, s, abs(lf(va) - lf(vb))))
    cost = np.array([r[1] for r in rows])
    print("cost of the alignment", np.round(np.quantile(cost, (0.1, 0.25, 0.5, 0.75, 0.9)), 3), flush=True)
    good = [r for r in rows if r[1] < np.quantile(cost, 0.6) and r[4] < 0.1]  # the numbers of the phrases do not always mean the same words
    print(f"{len(good)} pairs that say the same: another take of the same singer is {judge.Exam.mean([r[2] for r in good], 0):.2f} / {judge.Exam.mean([r[2] for r in good], 1):.2f} dB away; other words of the same take {judge.Exam.mean([r[3] for r in good], 0):.2f} / {judge.Exam.mean([r[3] for r in good], 1):.2f}")
    by = defaultdict(list)
    for r in good:
        by[r[0]].append(r[2])
    print({k: (len(v), round(judge.Exam.mean(v, 0), 2), round(judge.Exam.mean(v, 1), 2)) for k, v in sorted(by.items())})


if __name__ == "__main__":
    main(*sys.argv[1:])
