"""What a core is worth when everything in closed form stands behind it (zvista/voice.py): ECAPA on the bed, and the error in decibels.
   python -m tests.score <ear or "teacher"> <core> [<core> ...] [--kind singing] [--words] [--seconds 30] [--own]   (inside ML/)
--own: with the Finish that is stored in the core; otherwise one that is measured on the couples themselves, the same way for everybody."""
import argparse, time
import torch

from zvista import train, transport, voice
from .bed import Bed


@torch.inference_mode()
def chain(bed, f=None):
    """{name: [answers for every job]}"""
    blank = voice.Finish(None, None)
    V = [voice.Voice(bed.m, f or blank, j["r"]) for j in bed.jobs]
    told, lent = ([v.raw(j["q"], a) for v, j in zip(V, bed.jobs)] for a in (0.0, voice.ACCENT))
    alone = [voice.tell(bed.m, bed.m.phi(j["q"]["content"], j["q"]["perf"], v.g), j["q"]["content"], v.op) for v, j in zip(V, bed.jobs)]
    mids, heard, refs = [v.middle for v in V], [(j["q"]["wh"][0], j["q"]["wn"][0]) for j in bed.jobs], [j["r"] for j in bed.jobs]
    g = f or voice.match(told, heard, refs, mids)
    over = lambda ys, T: [c + torch.cat([(y - c)[:, s] @ T[i] for i, (s, _) in enumerate(transport.PARTS)], -1) for y, c in zip(ys, mids)]
    return {"mean of the operator": alone, "operator, transport": over(alone, g.bands if f else voice.match(alone, heard, refs, mids).bands), "+ memory": over(told, g.bands), "+ movement": [voice.finish(y, c, g) for y, c in zip(told, mids)],
            "+ accent": [voice.finish(y, c, f or voice.match(lent, heard, refs, mids)) for y, c in zip(lent, mids)]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ear"); p.add_argument("cores", nargs="+"); p.add_argument("--kind", default="speech"); p.add_argument("--words", action="store_true"); p.add_argument("--seconds", type=float, default=30.0); p.add_argument("--own", action="store_true")
    a = p.parse_args()
    ear = None if a.ear == "teacher" else a.ear
    for n in a.cores:
        t = time.time()
        bed = Bed(n, ear, 24 if a.kind == "speech" else 16, a.seconds, kind=a.kind)
        f = voice.Finish.of(torch.load(train.RUNS / n / "net.pt", map_location="cpu", weights_only=True)["finish"]) if a.own else None
        C, k = chain(bed, f), iter(range(len(bed.jobs)))
        print(f"=== {n}, {a.kind}, reference {a.seconds:g} s, heard by {a.ear}", flush=True)
        bed.run(lambda j: (lambda i: {b: v[i][None] for b, v in C.items()})(next(k)), ends=n == a.cores[0], quick=not a.words and a.kind == "speech")
        del bed, C
        torch.cuda.empty_cache()
        print(f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
