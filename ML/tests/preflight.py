"""Before any training: does every part of it do what it should, and what does a step cost? Trains a few hundred steps on ONE batch,
which teaches nothing that is kept.   python -m tests.preflight [steps on one batch]   (inside ML/)"""
import sys, time
import numpy as np
import torch

from zvista import batches, data, train
from zvista.losses import envelope_loss
from zvista.net import weights

good = True


def check(name, ok, info=""):
    global good
    good &= bool(ok)
    print(("ok    " if ok else "WRONG ") + name + (f"  {info}" if info != "" else ""), flush=True)


def main(steps=170, extra=()):
    a = train.arguments(["--name", "preflight", "--minutes", "1", "--memory", "0.85", *extra])
    t0 = time.time()
    c = batches.Corpus(("vctk_same", "tsp", "vocalset"), "train", ear=a.ear)
    print(f"corpus: {len(c.items)} recordings, {len(c.names)} voices, {time.time() - t0:.0f} s")
    f = data.CACHE / "pairs_preflight.npz"
    pairs = dict(np.load(f)) if f.exists() else batches.make_pairs(c, 1500, file=f)
    t = train.Trainer(a, c, pairs)
    # the loader against the card
    [t.s.next() for _ in range(6)]
    t0 = time.time(); B = [{k: {n: v.cpu() for n, v in d.items()} for k, d in t.s.next().items()} for _ in range(16)]; load = (time.time() - t0) / 16
    B = [{k: {n: v.cuda() for n, v in d.items()} for k, d in b.items()} for b in sorted(B, key=lambda b: -b["ref"]["mask"].shape[1])[::2]] * 2
    sizes = [int(b["ref"]["mask"].shape[1]) for b in B]
    torch.cuda.reset_peak_memory_stats()
    for b in B[:8]:
        t.one(0.5, b)
    torch.cuda.synchronize(); t0 = time.time()
    for k in range(24):
        p = t.one(0.5, B[k % 16])
    torch.cuda.synchronize(); step = (time.time() - t0) / 24
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    frames = np.mean([a.voices * (s + a.each * a.query) for s in sizes])
    print(f"a batch {load * 1000:.0f} ms, a step {step * 1000:.0f} ms, peak {peak:.2f} GB, {frames / step / 86.13:.0f} s of voice per second, references {sorted(sizes)}")
    check("the loader keeps up", load < 0.7 * step, f"{load * 1000:.0f} against {step * 1000:.0f} ms")
    check("memory", peak < 4.8, f"{peak:.2f} GB")
    check("numbers", all(torch.isfinite(v).all() for v in p.values()), {k: round(float(v), 2) for k, v in p.items()})
    # half against full precision
    t.m.eval()
    b = B[0]
    def loss(dtype):
        r, q = dict(b["ref"]), b["query"]
        r["wh"], r["wn"], _ = weights(r["loud"], r["top"], r["perf"][..., 0], r["y"])
        with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=dtype):
            g = t.m.identity(r["y"], r["perf"], r["content"], r["mask"])
            y = t.m.answer(t.m.phi(q["content"], q["perf"], g.repeat_interleave(a.each, 0)), t.m.adapt(t.m.phi(r["content"], r["perf"], g), r["y"], r["wh"] * r["mask"], r["wn"] * r["mask"], r["seen"]).repeat_interleave(a.each, 0))
        return float(envelope_loss(y, q)[0].mean())
    h, w = loss(True), loss(False)
    check("half precision gives the loss of full precision", abs(h / w - 1) < 0.01, f"{h:.4f} against {w:.4f}")
    # silence, nothing, too loud
    bad = {k: {n: v.clone() for n, v in d.items()} for k, d in B[1].items()}
    bad["query"]["loud"][0] = -120; bad["query"]["y"][1] = -75; bad["ref"]["mask"][2] = 0; bad["ref"]["loud"][3] = -120; bad["query"]["fit"][4] = 0; bad["query"]["y"][5] = 40; bad["ref"]["y"][4] = -75
    t.m.train()
    p = t.one(0.9, bad)
    check("silence, empty references and overload give numbers", all(torch.isfinite(v).all() for v in p.values()), {k: round(float(v), 2) for k, v in p.items()})
    # slopes of the parts
    r, q = B[2]["ref"], B[2]["query"]
    # stop and go on
    t.save()
    s1 = {k: v.clone() for k, v in t.m.state_dict().items()}
    u = train.Trainer(train.arguments(["--name", "preflight", "--minutes", "1", "--memory", "0.85", "--resume", *extra]), c, pairs)
    same = all(torch.equal(v, u.m.state_dict()[k]) for k, v in s1.items())
    torch.backends.cudnn.deterministic = True
    p1, p2 = t.one(0.9, B[3]), u.one(0.9, B[3])
    d = abs(float(p1["loss"]) / float(p2["loss"]) - 1)
    d2 = max(float((x - y).abs().max()) for x, y in zip(t.m.state_dict().values(), u.m.state_dict().values()))
    check("a training that was stopped goes on as if it had not been", same and d < 1e-3 and d2 < 1e-4, f"{d:.1e}, weights {d2:.1e}")
    u.s.close(); del u
    torch.backends.cudnn.deterministic = False
    # one batch by heart: the network must be able to say what it has seen
    t.s.close()
    t = train.Trainer(train.arguments(["--name", "preflight", "--minutes", "1", "--memory", "0.85", *extra]), c, pairs)
    b = [x for x in B if x["ref"]["mask"].shape[1] <= 516][0]
    for n in range(1, steps + 1):  # by steps: other programs on the machine must not change the answer
        p = t.one(0.3 if n < 0.7 * steps else 0.9, b)
        if n == 5: first = float(p["own"]), float(p["pair"])
    last = float(p["own"]), float(p["pair"])
    check("one batch by heart", last[0] < 0.35 * first[0] and last[1] < 0.5 * first[1], f"own voice {first[0]:.2f} -> {last[0]:.2f} dB, pairs {first[1]:.2f} -> {last[1]:.2f} dB after {n} steps; scale {t.scale.get_scale():.0f}")
    t.s.close()
    print("READY" if good else "NOT READY")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 170, sys.argv[2:])
