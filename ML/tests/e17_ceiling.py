"""How near can a conversion come at all, and what holds the network back: the words as A says them, or the way A moves? The same two sentences
by A and by B, laid over each other in time; everything made anew by the same means (envelopes, BigVGAN), nobody's waveform left.
   python -m tests.e17_ceiling <core> <ear> [couples]   (inside ML/)"""
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

from zvista import batches, data, ears, hear, judge, synth, vocoder
from zvista.measure import to16k
from zvista.net import BANDS
from .e6_after import load


def couples(corpus, count, seed=7):
    """(A, B, their two common sentences) among readers of VCTK."""
    rng = np.random.default_rng(seed)
    said = {}
    for i, it in enumerate(corpus.items):
        k = batches.sentence_of(it)
        if k and k.startswith("vctk"):
            said.setdefault(it["speaker"], {}).setdefault(k, i)
    names = sorted(said)
    todo = [(a, b) for a in names for b in names if a != b]
    out = []
    for j in rng.permutation(len(todo)):
        a, b = todo[j]
        both = sorted(set(said[a]) & set(said[b]))
        if len(both) >= 2:
            out.append((a, b, [(said[a][k], said[b][k]) for k in rng.choice(both, 2, replace=False)]))
        if len(out) == count:
            break
    return out


@torch.inference_mode()
def main(core, ear, count=16):
    m = load(core)
    corpus = batches.Corpus(("vctk_same", "vctk"), "valid", ear=ear)
    exam = judge.Exam(corpus, None)
    J = couples(corpus, int(count))
    assert J, "no common sentences"
    net, mel = vocoder.load("bigvgan"), vocoder.Mel().cuda()
    E = ears.Ears(); E.background(hear.common("speech"))

    def speak(y, f0):
        x = np.asarray(synth.render(y[:, :BANDS], y[:, BANDS:], f0, len(f0) * data.HOP, seed=3), np.float32)
        with torch.autocast("cuda", torch.float16):
            return to16k(net(mel(torch.from_numpy(x)[None].cuda())).float().cpu().numpy().ravel(), data.FS).astype(np.float32)

    def lay(job):
        ia, ib = job
        ca, cb = (corpus.cut(i, 0, corpus.items[i]["n"], False)[0] - corpus.shape[corpus.items[i]["speaker"], False][0] for i in (ia, ib))
        return batches.warp(ca, cb)[0].astype(int)

    with ThreadPoolExecutor(4) as ex:
        paths = list(ex.map(lay, [s for _, _, S in J for s in S]))
    paths = iter(paths)
    rows, dist = {}, {}
    for a, b, S in J:
        sa, sb = corpus.normal[a], corpus.normal[b]
        r = exam.reference(b, 30)
        g = None
        with torch.autocast("cuda", torch.float16):
            g = m.identity(r["y"], r["perf"], r["content"], torch.ones_like(r["wn"]))
            op = m.adapt(m.phi(r["content"], r["perf"], g), r["y"], r["wh"], r["wn"], r["seen"])
        sound = {}
        for ia, ib in S:
            path = next(paths)
            A, B = (corpus.cut(i, 0, corpus.items[i]["n"]) for i in (ia, ib))
            qa, qb = (judge.tensors(c, s, corpus.items[ib]["seen"], "cuda") for c, s in ((A, sa), (B, sb)))
            pa = qa["perf"].clone(); pa[..., 2] += pa[..., 0] * (sb.mu - sa.mu)
            w = torch.from_numpy(path).cuda()
            f0a, f0b = judge.pitch_of(pa), judge.pitch_of(qb["perf"])

            def answer(c, p, f):
                with torch.autocast("cuda", torch.float16):
                    return judge.level(m.answer(m.phi(c, p, g), op), f)[0].cpu().numpy()
            warped = qb["perf"][:, w].clone()
            trials = {"B's own sentence": (B[2], B[3], f0b), "B's sounds, in A's time and melody": (judge.level(qb["y"][:, w], f0a)[0].cpu().numpy(), A[3], f0a),
                      "network, B's words, B's way": (answer(qb["content"], qb["perf"], f0b), B[3], f0b), "network, B's words in A's time, A's way": (answer(qb["content"][:, w], pa, f0a), A[3], f0a),
                      "network, A's words, B's way in A's time": (answer(qa["content"], torch.cat([warped[..., :2], pa[..., 2:3], warped[..., 3:]], -1), f0a), A[3], f0a), "network, A's words, A's way": (answer(qa["content"], pa, f0a), A[3], f0a),
                      "A's own sentence at B's pitch": (judge.level(qa["y"], f0a)[0].cpu().numpy(), A[3], f0a)}
            t = trials["B's sounds, in A's time and melody"][0]
            for k, (y, l, f) in trials.items():
                sound.setdefault(k, []).append(speak(y + l[:, None], f[0].cpu().numpy()))
                if len(y) == len(t):
                    k2 = qa["wh"][0].cpu().numpy() * qb["wh"][0][w].cpu().numpy()
                    dist.setdefault(k, []).append(np.sqrt((((y - t)[:, :72] ** 2).clip(max=900).mean(1) * k2).sum() / k2.sum()))
        low = lambda ids: np.concatenate([data.load_clean(corpus.items[i]["path"])[1] for i in ids]).astype(np.float32)
        rb = E.heard(low([i for i, _, _ in exam.ref[b]][:8])[: 30 * 16000]); xa = E.heard(low([i for i, _ in S]))
        for k, x in sound.items():
            h = E.heard(np.concatenate(x))
            rows.setdefault(k, []).append([*E.alike(h, rb), *E.alike(h, xa)])
        if len(next(iter(rows.values()))) % 4 == 0:
            report(rows, dist)


def report(rows, dist):
    print(f"--- {len(next(iter(rows.values())))} couples", flush=True)
    for k, v in rows.items():
        q = np.mean(v, 0)
        print(f"{k:42s} like B {q[0]:.2f} / {q[1]:.2f} / {q[2]:.3f}, like A {q[3]:.2f} / {q[4]:.2f} / {q[5]:.3f}" + (f", from B's sounds {np.mean(dist[k]):.2f} dB" if k in dist else ""), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
