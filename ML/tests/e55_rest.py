"""The engine for files: can operator, memory and transport also tell what the envelopes leave out? R = mel spectrogram of the recording minus that
of the sound made from its envelopes (128 numbers a frame). The common part from training voices by ridge regression on the features of the
core as it is, the voice's own part from the reference; all through BigVGAN.   python -m tests.e55_rest <core> <ear> [couples]   (inside ML/)"""
import sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch

from zvista import batches, data, judge, synth, train, vocoder, voice
from zvista.measure import to16k
from zvista.net import BANDS
from zvista.transport import gauss, monge
from .bed import Bed
from .e17_ceiling import couples

M = 128


def service(jobs):
    """[(envelopes (T, 160) in dB, f0)] -> mel spectrograms of the sounds made from them, on the card."""
    mel = vocoder.Mel().cuda()
    x = synth.render_many([(y[:, :BANDS], y[:, BANDS:], f) for y, f in jobs])
    return [mel(torch.from_numpy(np.asarray(v, np.float32))[None].cuda())[0].T for v in x]


@torch.inference_mode()
def main(core, ear, count=24):
    t0 = time.time()
    bed = Bed(core, ear, int(count), 30, sounder="bigvgan")
    m = bed.m
    F = voice.Finish.of(torch.load(train.RUNS / core / "net.pt", map_location="cpu", weights_only=True)["finish"])
    valid = batches.Corpus(("vctk_same", "vctk"), "valid", ear=ear)
    exam, J = judge.Exam(valid, None), couples(valid, int(count))
    teach = batches.Corpus(("vctk", "librivox"), "train", ear=ear)
    rng = np.random.default_rng(3)

    def pieces(c, cuts, pool):
        """Tensors of the pieces (recording, first frame, frames), their R, frame by frame."""
        full = list(pool.map(data._mel, [c.pools[c.items[i]["pool"]].items[c.items[i]["index"]] for i, _, _ in cuts]))
        raw = [c.cut(i, a, n) for i, a, n in cuts]
        s = service([(r[2] + r[3][:, None], np.where(r[1][:, 0] > 0.5, 200.0 * np.exp2(r[1][:, 2]), 0.0)) for r in raw])
        return raw, [torch.from_numpy(f[a: a + n].astype(np.float32)).cuda() - v[:n] for f, (_, a, n), v in zip(full, cuts, s)]

    with ProcessPoolExecutor(5) as pool:
        # the common part: 160 voices, 12 s each
        names = [teach.names[k] for k in rng.permutation(len(teach.names))[:160]]
        cuts = []
        for n in names:
            got = 0
            for i in rng.permutation(teach.speakers[n]):
                k = min(teach.items[i]["n"], 1040 - got)
                if k < 60: break
                a = int(rng.integers(0, teach.items[i]["n"] - k + 1))
                cuts.append((int(i), a, k)); got += k
        raw, R = pieces(teach, cuts, pool)
        S, B = torch.zeros(161, 161, dtype=torch.float64, device="cuda"), torch.zeros(161, M, dtype=torch.float64, device="cuda")
        by = {}
        for (i, _, _), r, e in zip(cuts, raw, R):
            by.setdefault(teach.items[i]["speaker"], []).append((i, r, e))
        for n, rs in by.items():
            q = judge.tensors([np.concatenate([r[k] for _, r, _ in rs]) for k in range(4)], teach.normal[n], teach.items[rs[0][0]]["seen"], "cuda")
            with torch.autocast("cuda", torch.float16):
                g = m.identity(q["y"], q["perf"], q["content"], torch.ones_like(q["wn"])); phi = m.phi(q["content"], q["perf"], g)
            x, w = m.extend(phi)[0].double(), q["wn"][0].double()
            S += (x * w[:, None]).T @ x; B += (x * w[:, None]).T @ torch.cat([e for _, _, e in rs]).double()
        common = torch.linalg.solve(S + 30 * torch.eye(161, device="cuda"), B).float()
        print(f"common part from {len(by)} voices, {time.time() - t0:.0f} s", flush=True)
        # references and truths of the couples
        voices = {}
        for _, b, _ in J:
            if b not in voices:
                left, cut = int(30 * 86.13), []
                for i, a, n in exam.ref[b]:
                    if left <= 0: break
                    n = min(n, left); left -= n; cut.append((i, a, n))
                voices[b] = torch.cat(pieces(valid, cut, pool)[1])
        truth = {i: e for i, e in zip([ib for _, _, S_ in J for _, ib in S_], pieces(valid, [(ib, 0, valid.items[ib]["n"]) for _, _, S_ in J for _, ib in S_], pool)[1])}
    ids = iter([ib for _, _, S_ in J for _, ib in S_])
    # what the voices answer about R: operator with a prior of its own, memory
    told = []
    for j in bed.jobs:
        r, v = j["r"], voice.Voice(m, F, j["r"])
        with torch.autocast("cuda", torch.float16):
            pr, pq = m.phi(r["content"], r["perf"], v.g), m.phi(j["q"]["content"], j["q"]["perf"], v.g)
        x, w, e = m.extend(pr)[0], r["wn"][0], voices[j["b"]]
        base = lambda p: m.extend(p)[0] @ common
        out = {"common": base(pq)}
        op = torch.linalg.solve((x * w[:, None]).T @ x + torch.diag(m.hold[1, 1].exp()), (x * w[:, None]).T @ (e - base(pr)))
        out["operator"] = base(pq) + m.extend(pq)[0] @ op
        keep = w > 0.05
        k = voice.steps(r["content"][0][keep]); u = w[keep].sqrt()
        a = u[:, None] * torch.linalg.solve(voice.near(k, k, 2.0, 9.0) * u[:, None] * u + torch.eye(len(k), device="cuda"), u[:, None] * (e - base(pr) - x @ op)[keep])
        out["memory"] = out["operator"] + voice.near(voice.steps(j["q"]["content"][0]), k, 2.0, 9.0) @ a
        told.append((v, out, gauss(e, w)[0]))
    A = torch.stack([gauss(t[1]["memory"], j["q"]["wn"][0])[1] for t, j in zip(told, bed.jobs)]).mean(0)
    C = torch.stack([gauss(voices[b], next(j for j in bed.jobs if j["b"] == b)["r"]["wn"][0])[1] for b in voices]).mean(0)
    T = monge(A, C)
    err = lambda a, b, w: float(((a - b).square().mean(1) * w).sum().div(w.sum()).sqrt()) * 8.686
    print("R: root mean square", round(float(np.mean([err(voices[j["b"]], 0 * voices[j["b"]], j["r"]["wn"][0]) for j in bed.jobs])), 2), "dB")
    # the sounds
    kinds, sounds, spent = [], [], []
    for (v, out, mid), j in zip(told, bed.jobs):
        ib, path, l, f0 = next(ids), j["path"], j["src"]["loud"][0], j["f0"]
        y = judge.level(v(j["q"]), f0)[0] + l[:, None]
        t = judge.level(j["tgt"]["y"][:, path].float(), f0)[0] + l[:, None]
        w = j["src"]["wn"][0] * j["tgt"]["wn"][0][path]
        Rt = truth[ib][path]
        spent.append([err(out[k], Rt, w) for k in ("common", "operator", "memory")] + [err(mid + (out["memory"] - mid) @ T, Rt, w)])
        sy, st = service([(y.cpu().numpy(), f0[0].cpu().numpy()), (t.cpu().numpy(), f0[0].cpu().numpy())])
        L = {"true envelopes, true rest": st + Rt[: len(st)], "true envelopes": st, "our envelopes": sy, "our envelopes, common rest": sy + out["common"], "our envelopes, rest by operator": sy + out["operator"], "our envelopes, rest by memory": sy + out["memory"],
             "our envelopes, rest transported": sy + mid + (out["memory"] - mid) @ T, "our envelopes, true rest": sy + Rt[: len(sy)]}
        kinds = list(L)
        sounds.append(list(L.values()))
    print("error of R in dB: common, operator, memory, transported", np.round(np.mean(spent, 0), 2), flush=True)
    rows = {k: [] for k in kinds}
    speak = lambda M_: bed.net(M_.T[None])[0].float().cpu().numpy()
    for c, (rb, xa, *_) in enumerate(bed.judges):
        for i, k in enumerate(kinds):
            with torch.autocast("cuda", torch.float16):
                y = np.concatenate([to16k(speak(sounds[2 * c + s][i]), data.FS) for s in (0, 1)]).astype(np.float32)
            h = bed.E.stranger.heard(y)
            rows[k].append((h @ rb[2], h @ xa[2]))
    for k, v in rows.items():
        print(f"{k:36s} like B {np.mean(v, 0)[0]:.3f}, like A {np.mean(v, 0)[1]:.3f}", flush=True)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:])
