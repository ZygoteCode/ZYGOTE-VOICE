"""Does a restoration keep the words? What the Listener hears in the restored envelopes against the good ones (mean square of its 256 numbers, whose own
variance is about one), for the damaged recording as it came and for trained restorers.   python -m tests.e63_words <ear> <run> [<run> ...]   (inside ML/)"""
import sys

import torch

from zvista import damage, restore, train
from zvista.batches import Corpus


@torch.inference_mode()
def main(ear, *runs):
    pools = tuple(p for p in ("vctk_same", "vctk", "librivox", "aishell3", "tsp", "vocalset", "gtsinger") if (restore.data.CACHE / p / "bad_env.npy").exists())
    v = restore.Pairs(Corpus(pools, "valid"), 40, 360, 5, 1)
    fixed = [v.next() for _ in range(10)]; v.stop = True
    words = restore.Words(ear)
    nets = {"as it came": None}
    for r in runs:
        z = torch.load(train.RUNS / r / "net.pt", map_location="cuda", weights_only=True)
        nets[r] = restore.Mender(z["shape"]["d"], restore.REACH[z["shape"]["reach"]]).cuda().eval(); nets[r].load_state_dict(z["net"])
    g = torch.Generator("cuda")
    rows = {}
    for name, m in nets.items():
        g.manual_seed(7)
        for b in fixed:
            for colour in (False, True):
                env, perf, good, gperf, seen, kind = b
                env, perf, good, gperf = restore.worsen(env, perf, good, gperf, g, colour)
                u, slow, came, q = restore.question(env, perf, good, gperf, seen)
                with torch.autocast("cuda", torch.float16):
                    d = words(came + (0 if m is None else m(u, slow)[0]), q, good, gperf)
                for i, k in enumerate(kind.tolist()):
                    for n in ([damage.KINDS[j] for j in range(len(damage.KINDS)) if k >> j & 1] or ["nothing"]) if not colour else ["colour and edges"]:
                        rows.setdefault(n, {}).setdefault(name, []).append(float(d[i]))
    print(f"{'':18s}" + "".join(f"{n:>14s}" for n in nets))
    for n, r in sorted(rows.items()):
        print(f"{n:18s}" + "".join(f"{sum(x) / len(x):14.4f}" for x in r.values()))


if __name__ == "__main__":
    main(*sys.argv[1:])
