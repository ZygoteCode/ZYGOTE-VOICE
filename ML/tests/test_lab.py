"""Checks with known answers of everything that feeds a training. Runs in about a minute, trains nothing."""
import sys, time
sys.path.insert(0, "ML")
import numpy as np, torch
from zvista import batches, data, judge, losses, net

def check(name, ok, info=""):
    print(("ok    " if ok else "WRONG ") + name + ("  " + str(info) if info != "" else ""), flush=True)
    return ok

def main(pools=("vctk_same", "tsp", "vocalset")):
    good = True
    t0 = time.time()
    c = batches.Corpus(pools, "train")
    print(f"corpus of {len(c.items)} recordings, {len(c.names)} voices in {time.time() - t0:.0f} s")
    # loudness of the lab = loudness of the plug-in
    P = c.pools[0]
    f0, env, l = np.asarray(P.perf[:20000, 0]), np.asarray(P.env[:20000, :160], np.float32), np.asarray(P.perf[:20000, 4])
    d = losses.loudness(torch.from_numpy(env), torch.from_numpy(f0)).numpy() - l
    m = l > -90
    good &= check("loudness equals the plug-in's", np.abs(d[m]).max() < 0.1, f"largest difference {np.abs(d[m]).max():.3f} dB")
    # smoothing
    rng = np.random.default_rng(0)
    x, v = rng.normal(size=500).astype(np.float32), rng.random(500) < 0.6
    s, on, ref = 0.0, False, []
    for t in range(500):
        if v[t]:
            s = x[t] if not on else s + batches.SMOOTH * (x[t] - s); on = True
        ref.append(s)
    good &= check("smoothing equals the simple loop", np.abs(np.array(ref) - batches.held_mean(x, v)).max() < 1e-5)
    # alignment
    a = np.cumsum(rng.normal(size=(200, 256)), 0).astype(np.float32); a -= a.mean(0)
    p, cost = batches.warp(a, a)
    good &= check("alignment of a sentence with itself", np.array_equal(p, np.arange(200)) and cost < 1e-5)
    b = a[np.repeat(np.arange(200), 1 + (np.arange(200) % 3 == 0))]
    p, _ = batches.warp(a, b)
    truth = np.arange(200) + np.cumsum(np.arange(200) % 3 == 0) - (np.arange(200) % 3 == 0)
    good &= check("alignment with a slower one", np.abs(p.astype(int) - truth).max() <= 2, int(np.abs(p.astype(int) - truth).max()))
    # content on the frame clock: a ramp stays a ramp
    it = c.items[0]
    full = P.on_frames(it["index"])
    if it["speaker"] in c.moves:
        full = full * c.moves[it["speaker"]][0] + c.moves[it["speaker"]][1]
    cut = c.cut(0, 37, 60)
    good &= check("cut equals the whole", np.abs(cut[0] - full[37:97]).max() < 1e-5)
    good &= check("frames relative to the loudness", np.abs(losses.loudness(torch.from_numpy(cut[2]), torch.from_numpy(np.asarray(P.slice("perf", 0)[37:97, 0]))).numpy()[cut[3] > -90]).max() < 0.6)
    # episodes
    pairs = batches.make_pairs(c, 400)
    s = batches.Sampler(c, pairs, voices=8, each=2, threads=1, parallel=0.5)
    t0 = time.time(); B = [s.next() for _ in range(6)]; dt = (time.time() - t0) / 6
    q, r = {k: torch.cat([x["query"][k] for x in B]) for k in B[0]["query"]}, {k: [x["ref"][k] for x in B] for k in B[0]["ref"]}
    good &= check("episodes are finite", all(torch.isfinite(v).all() for v in q.values()) and all(torch.isfinite(u).all() for v in r.values() for u in v), f"{dt * 1000:.0f} ms for 16")
    full = [float(m.mean()) for m in r["mask"]]
    good &= check("references are full", min(full) > 0.9, [(m.shape[1], round(f, 2)) for m, f in zip(r["mask"], full)])
    # no frame of a sentence may lie in its own reference
    leak = 0
    for x in B:
        for v in range(8):
            ref = x["ref"]["y"][v][x["ref"]["mask"][v] > 0]
            for b in (2 * v, 2 * v + 1):
                y = x["query"]["y"][b][::40]
                loud = x["query"]["loud"][b][::40] > x["query"]["top"][b] - 30
                if loud.any() and len(ref):
                    leak += int((torch.cdist(y[loud], ref).min(1).values < 0.5).sum())
    good &= check("no sentence is in its own reference", leak == 0, leak)
    good &= check("content is on scale", 0.5 < float(q["content"][q["fit"] > 0].std()) < 1.6, round(float(q["content"][q["fit"] > 0].std()), 2))
    good &= check("performance is on scale", float(q["perf"].abs().max()) < 8, [round(float(v), 2) for v in q["perf"][q["fit"] > 0].std(0)])
    real = q["real"] > 0
    good &= check("real pairs occur and fit", 0.3 < float(real.float().mean()) < 0.7 and float((q["fit"][real] > 0).float().mean()) > 0.3, (round(float(real.float().mean()), 2), round(float(q["same"][real][q["fit"][real] > 0].mean()), 2)))
    pr = losses.pitch_of(q["perf"]); lv = losses.loudness(q["y"], pr)
    ok = (q["fit"] > 0) & (q["same"] > 0) & (q["loud"] > q["top"] - 30)
    good &= check("targets sit at 0 dB for the pitch they are given", float(lv[ok].abs().quantile(0.98)) < 1.0, f"98 %: {float(lv[ok].abs().quantile(0.98)):.2f} dB")
    s.close()
    # the network in training and in the judge
    torch.manual_seed(0)
    m = net.Core().cuda().eval()
    e = judge.Exam(c, pairs, sentences=1, conversions=6)
    name, i, a0, n = e.own[0]
    qq = judge.tensors(c.cut(i, a0, n), c.normal[name], c.items[i]["seen"], "cuda"); rr = e.reference(name, 10)
    y1 = judge.of_network(m)(rr, qq)
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        pad = lambda x, k: torch.nn.functional.pad(x, (0, 0, 0, k) if x.ndim == 3 else (0, k))
        k = 300
        g = m.identity(pad(rr["y"], k), pad(rr["perf"], k), pad(rr["content"], k), pad(torch.ones_like(rr["wn"]), k))
        op = m.adapt(m.phi(pad(rr["content"], k), pad(rr["perf"], k), g), pad(rr["y"], k), pad(rr["wh"], k), pad(rr["wn"], k), rr["seen"])
        y2 = m.answer(m.phi(qq["content"], qq["perf"], g), op)
    good &= check("padding of the reference hardly matters", float((y1 - y2).abs().max()) < 0.25, f"{float((y1 - y2).abs().max()):.3f} dB")
    # the judge itself: the truth has no error, the source is as far as it says, noise is seen
    truth = {id(None): None}
    r1 = e.run(lambda r_, q_: q_["y"], limit=6)
    good &= check("the judge gives the truth no error", r1["own_h"] < 0.6 and abs(r1["spread"] - 1) < 0.05, (round(r1["own_h"], 2), round(r1["spread"], 2)))
    r2 = e.run(lambda r_, q_: q_["y"] + 6 * torch.randn_like(q_["y"]), limit=6)
    good &= check("the judge hears 6 dB of noise", 4.0 < r2["own_h"] < 7.5, round(r2["own_h"], 2))
    good &= check("the source stays the source", abs(r1["conv_h"] - r1["before_h"]) < 0.3 and r1["source_h"] < 0.8, (round(r1["conv_h"], 2), round(r1["before_h"], 2), round(r1["source_h"], 2)))
    print(judge.show("shift of the means", e.run(judge.shift_of_means)))
    print("ALL GOOD" if good else "SOMETHING IS WRONG")

if __name__ == "__main__":
    main()
