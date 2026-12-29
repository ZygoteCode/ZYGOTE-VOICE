"""Questions to a trained core that the table of the trainer does not answer.   python -m tests.e6_after <run> [ear]   (inside ML/)"""
import sys, time
import numpy as np
import torch

from zvista import batches, judge, train
from zvista.export import small
from zvista.net import CORE_REACH, FINENESS, Core


def load(name):
    s = torch.load(train.RUNS / name / "net.pt", map_location="cuda", weights_only=True)
    m = Core(d=s["shape"]["d"], features=s["shape"]["features"], ahead=CORE_REACH[s["shape"]["reach"]]).cuda().eval().requires_grad_(False)
    n = {k: v for k, v in s["net"].items() if not k.startswith("share")}  # pilots of 25 December had two tables more
    if n["hold"].ndim == 2:  # and one trust for all finenesses
        n["hold"] = n["hold"][:, None].repeat(1, len(FINENESS), 1)
    m.load_state_dict(n)
    return m


def main(name, ear=None):
    m = load(name)
    valid = batches.Corpus(train.POOLS, "valid", ear=ear)
    exam = judge.Exam(valid, train.pairs_of(valid, "valid", 1500))
    for sec in (3, 10, 30, 90):
        print(judge.show(f"{name} {sec} s", exam.run(judge.of_network(m), sec, limit=150)), flush=True)
    print(judge.show("in steps of one byte", exam.run(judge.of_network(small(m.cpu()).cuda()), 30, limit=150)), flush=True)
    m = m.cuda()
    for depth in (3.0, 6.0, 9.0):
        r = judge.restore(exam, judge.of_network(m), depth=depth)
        print(f"colour bent by up to {depth:.0f} dB: " + ", ".join(f"{k} {v[0]:.2f} / {v[1]:.2f} dB" for k, v in r.items()), flush=True)
    # How sure the operator thinks it is against how wrong it is
    rows = []
    with torch.inference_mode():
        for who, i, a, n in exam.own[:60]:
            it = valid.items[i]
            ref, q = exam.reference(who, 10), judge.tensors(valid.cut(i, a, n), valid.normal[who], it["seen"], "cuda")
            g = m.identity(torch.where(ref["seen"][:, None] > 0, ref["y"], -45.0), ref["perf"], ref["content"], torch.ones_like(ref["wn"]))
            pr, pq = m.phi(ref["content"], ref["perf"], g), m.phi(q["content"], q["perf"], g)
            x, lam = m.extend(pr)[0], m.hold[0].exp()
            P = torch.linalg.inv(((x * ref["wh"][0][:, None]).T @ x + torch.diag(lam)).double())
            z = m.extend(pq)[0].double()
            sure = 1 - ((z @ P) * z).sum(1) / (z.square() / lam.double()).sum(1)
            y = judge.level(m.answer(pq, m.adapt(pr, ref["y"], ref["wh"], ref["wn"], ref["seen"])), judge.pitch_of(q["perf"]))
            e = (((y - q["y"])[0, :, :80].square() * q["r"][0, :, :80]).sum(1) / q["r"][0, :, :80].sum(1)).sqrt()
            k = q["wh"][0] > 0.5
            rows.append(torch.stack([sure[k].float(), e[k]], 1).cpu().numpy())
    R = np.concatenate(rows)
    o = np.argsort(R[:, 0]); parts = np.array_split(o, 4)
    print("certainty against error, four quarters of the frames: " + ", ".join(f"{R[p, 0].mean():.2f}: {R[p, 1].mean():.2f} dB" for p in parts))


if __name__ == "__main__":
    main(*sys.argv[1:])
