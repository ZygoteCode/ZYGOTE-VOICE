"""How far can the light engine come at all? It keeps the partials and the breath of the performer and only recolours them. The same couples as on
the bed, with the target's own envelopes in the source's time, through the synthesis of the plug-in and through the direct one.
   python -m tests.e46_engine_ceiling <ear> [couples]   (inside ML/)"""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import soundfile as sf
import torch

from zvista import batches, data, ecapa, hear, judge, synth
from zvista.measure import to16k
from zvista.net import BANDS
from .e17_ceiling import couples


def main(ear, count=24):
    c = batches.Corpus(("vctk_same", "vctk"), "valid", ear=ear)
    exam, J = judge.Exam(c, None), couples(c, int(count))
    D = hear.OUT / "engine_ceiling"; D.mkdir(parents=True, exist_ok=True)
    jobs, todo = [], []
    for k, (a, b, S) in enumerate(J):
        sa, sb = c.normal[a], c.normal[b]
        for s, (ia, ib) in enumerate(S):
            ca, cb = (c.cut(i, 0, c.items[i]["n"], False)[0] - c.shape[c.items[i]["speaker"], False][0] for i in (ia, ib))
            m = batches.warp(ca, cb)[0].astype(int)
            A, B = c.cut(ia, 0, c.items[ia]["n"]), c.cut(ib, 0, c.items[ib]["n"])
            shift = sb.mu - sa.mu
            p = torch.from_numpy(A[1].copy())[None]; p[..., 2] += p[..., 0] * shift
            f0 = judge.pitch_of(p)
            y = judge.level(torch.from_numpy(B[2][m].copy())[None].float(), f0)[0].numpy() + A[3][:, None]
            own = judge.level(torch.from_numpy(A[2].copy())[None].float(), f0)[0].numpy() + A[3][:, None]
            stem = D / f"{k:02d}_{s}"
            sf.write(f"{stem}.src.wav", data.load_clean(c.items[ia]["path"])[0], data.FS, subtype="FLOAT")
            np.concatenate([np.full((len(y), 1), 2.0 ** shift), y], 1).astype(np.float32).tofile(f"{stem}.f32")
            for name, texture in (("engine, texture 85", "0.85"), ("engine, texture 0", "0.0")):
                jobs.append([str(data.LAB), "convert", f"{stem}.src.wav", f"{stem}.{texture}.wav", "--targets", f"{stem}.f32", "--texture", texture, "--low", "60", "--high", "600"])
            todo.append((k, s, y, own, f0[0].numpy()))
    with ThreadPoolExecutor(5) as ex:
        for r in ex.map(lambda j: subprocess.run(j, capture_output=True, text=True), jobs):
            assert r.returncode == 0, r.stderr
    E = ecapa.Judge()
    low = lambda ids: np.concatenate([data.load_clean(c.items[i]["path"])[1] for i in ids]).astype(np.float32)
    rd = lambda f: to16k(sf.read(f, dtype="float32")[0], data.FS).astype(np.float32)
    direct = synth.render_many([(y[:, :BANDS], y[:, BANDS:], f) for _, _, y, _, f in todo])
    rows = {}
    for k, (a, b, S) in enumerate(J):
        R = E.heard(low([i for i, _, _ in exam.ref[b]][:8])[: 30 * 16000]); X = E.heard(low([i for i, _ in S]))
        sound = {"direct synthesis": np.concatenate([to16k(direct[2 * k + s], data.FS) for s in (0, 1)]).astype(np.float32), "the target's own sentences": low([i for _, i in S]), "the performer, untouched": low([i for i, _ in S])}
        for name, t in (("engine, texture 85", "0.85"), ("engine, texture 0", "0.0")):
            sound[name] = np.concatenate([rd(D / f"{k:02d}_{s}.{t}.wav") for s in (0, 1)])
        for n, x in sound.items():
            h = E.heard(x); rows.setdefault(n, []).append((h @ R, h @ X))
    for n, r in rows.items():
        print(f"{n:30s} like the target {np.mean(r, 0)[0]:.3f}, like the performer {np.mean(r, 0)[1]:.3f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
