"""What is still missing behind operator, memory and transport? The question is asked with the target's own words and ways instead of the performer's,
and parts of the truth are put into the answer.   python -m tests.e56_left <core with a Finish> <ear> [seconds]   (inside ML/)"""
import sys
import torch
import torch.nn.functional as F_

from zvista import judge, train, voice
from .bed import Bed

B = 80


def slow(y, n, w):
    """Running mean over n frames (odd), only frames that are heard count."""
    k = torch.ones(1, 1, n, device=y.device)
    f = lambda x: F_.conv1d(x.transpose(1, 2).reshape(-1, 1, x.shape[1]), k, padding=n // 2).reshape(x.shape[0], x.shape[2], -1).transpose(1, 2)
    return f(y * w) / f(w).clamp(min=1e-3)


@torch.inference_mode()
def main(core, ear, seconds=30):
    bed = Bed(core, ear, 24, float(seconds))
    F = voice.Finish.of(torch.load(train.RUNS / core / "net.pt", map_location="cpu", weights_only=True)["finish"])

    def trial(j):
        v, q, w = voice.Voice(bed.m, F, j["r"]), j["q"], j["path"]
        tc, tp = j["tgt"]["content"][:, w], j["tgt"]["perf"][:, w]
        both = q["perf"][..., 0] * tp[..., 0]
        his = tp.clone(); his[..., 0] = q["perf"][..., 0]; his[..., 2] = torch.where(both > 0, q["perf"][..., 2], q["perf"][..., 2])
        ask = lambda c, p: judge.level(v(dict(content=c, perf=p)), j["f0"])
        a = ask(q["content"], q["perf"])
        t = judge.level(j["tgt"]["y"][:, w].float(), j["f0"])
        wh = ((j["src"]["wh"] > 0.5) & (j["tgt"]["wh"][:, w] > 0.5))[..., None].float().expand(-1, -1, B)
        wn = ((j["src"]["wn"] > 0.5) & (j["tgt"]["wn"][:, w] > 0.5))[..., None].float().expand(-1, -1, B)
        d, u = t - a, torch.cat([wh, wn], -1)
        out = {"truth": t, "ours": a, "asked with B's words": ask(tc, q["perf"]), "asked with B's ways": ask(q["content"], his), "asked with both": ask(tc, his),
               "ours, partials of the truth": torch.cat([t[..., :B], a[..., B:]], -1), "ours, breath of the truth": torch.cat([a[..., :B], t[..., B:]], -1),
               "ours, slow truth (58 ms)": a + slow(d, 5, u), "ours, slow truth (290 ms)": a + slow(d, 25, u), "half of the way": a + 0.5 * d}
        # B's own sentence told by his operator, in his own time and then laid into A's
        o = j["tgt"]
        out["B's own sentence told, laid into A's time"] = judge.level(v(dict(content=o["content"], perf=o["perf"]))[:, w], j["f0"])
        return out
    bed.run(trial, ends=False, quick=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
