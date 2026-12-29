"""Which settings of the performance map bring real conversions nearest to what the target really said? Articulation (quick movement of the
source), and a larger movement of the answer itself.   python -m tests.e7_map <run> <ear>   (inside ML/)"""
import sys
import numpy as np
import torch

from zvista import batches, judge, train
from zvista.losses import level
from zvista.judge import pitch_of, slow, tensors
from .e6_after import load

@torch.inference_mode()
def main(name, ear):
    m = load(name)
    valid = batches.Corpus(train.POOLS, "valid", ear=ear)
    exam = judge.Exam(valid, train.pairs_of(valid, "valid", 1500))
    convert = judge.of_network(m)
    trials = [(a, g) for a in (0.0, 0.15, 0.3, 0.5, 0.8) for g in (1.0,)] + [(0.0, 1.15), (0.0, 1.3), (0.3, 1.15), (0.3, 1.3)]
    rows, var = {t: [] for t in trials}, {t: [] for t in trials}
    for a, b, path in exam.conv[:70]:
        ia, ib = valid.items[a], valid.items[b]
        sa, sb = valid.normal[ia["speaker"]], valid.normal[ib["speaker"]]
        q, t = tensors(valid.cut(a, 0, ia["n"]), sa, ib["seen"], "cuda"), tensors(valid.cut(b, 0, ib["n"]), sb, ib["seen"], "cuda")
        j = torch.from_numpy(path).cuda()
        both = q["perf"][..., 0] * t["perf"][:, j, 0]
        p = q["perf"].clone(); p[..., 2] = torch.where(both > 0, t["perf"][:, j, 2], p[..., 2] + p[..., 0] * (sb.mu - sa.mu)); q["perf"] = p
        own = q["y"][0]
        y = level(convert(exam.reference(ib["speaker"], 30, b), q).float(), pitch_of(p))[0]
        v = q["perf"][0, :, 0].cpu().numpy() > 0.5
        parts = [(own[:, s], y[:, s], slow(own[:, s].cpu(), v, h).cuda(), slow(y[:, s].cpu(), v, h).cuda()) for s, h in ((slice(0, 80), True), (slice(80, 160), False))]
        same = (q["perf"][..., 0] == t["perf"][:, j, 0]).float()
        wh, wn = q["wh"] * t["wh"][:, j] * same, q["wn"] * t["wn"][:, j] * same
        for a_, g in trials:
            z = torch.cat([sy + g * (yy - sy) + a_ * ((o - so) - (yy - sy)) for o, yy, so, sy in parts], -1)[None]
            z = level(z, pitch_of(p))
            rows[a_, g].append(exam.error(z, t["y"][:, j], wh, wn, t["r"][:, j], q["seen"])); var[a_, g].append(exam.movement(z, t["y"][:, j], wh, q["seen"]))
    for k in trials:
        w = [x for x in var[k] if x is not None]
        print(f"articulation {100 * k[0]:3.0f} %, movement x {k[1]:.2f}: to B {exam.mean(rows[k], 0):.2f} / {exam.mean(rows[k], 1):.2f} dB, spread {np.mean(w):.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
