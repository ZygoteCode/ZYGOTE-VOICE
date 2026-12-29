"""Does it help to make a restoration again when its words are not heard well? The scribe (Whisper large) knows what has to be said and listens to what has come out.

    python tools/pick.py hurt "<run>;<the same run with another chance>;.." <heard|right>        (inside ML/; 4 GB on the card)

Of the versions of every recording it takes the one in which the scribe is surest of the text that the restoration was told (heard: what it has written down itself from the ruined recording; right: as corrected).
"again": only where the first version is worse than the recording itself was by so many hundredths. The judges are two others: Whisper turbo's wrong letters, and the sounds (tools/words.py)."""
import json, sys, time; sys.path.insert(0, "."); sys.path.insert(0, "tools"); import numpy as np
from zvista import exam, scribe, seedvc, told
from zvista.measure import to16k


def main():
    kind, runs, text = sys.argv[1], [r for r in sys.argv[2].split(";") if r], sys.argv[3]; C = [c for c in exam.subjects([kind])[kind] if exam.tongue(c)]; S, t0 = scribe.Scribe(), time.time(); q = {}
    def sure(xs, languages, ids): H = S.hear(xs); return [float(np.log(np.maximum(p, 1e-6)).mean()) for p, _ in S.check(H, languages, ids)]
    for c in C:
        x = to16k(seedvc.even(exam.read(c[2])), exam.data.FS).astype(np.float32); W, _ = told.said(x, text); ids = [p for w in W for p in w.pieces][:200]
        if not ids: continue
        q[c[0]] = sure([exam.low(exam.read(c[2]))] + [exam.low(exam.read(exam.OUT / r / f"{c[0]}.wav")) for r in runs], [exam.tongue(c)] * (len(runs) + 1), [ids] * (len(runs) + 1))
    print(f"{len(q)} recordings, {time.time() - t0:.0f} s; how sure of the text, times 100: as it was {100 * np.mean([v[0] for v in q.values()]):.1f}, " + ", ".join(f"{100 * np.mean([v[i + 1] for v in q.values()]):.1f}" for i in range(len(runs))))
    J = {f.name: json.loads(f.read_text(encoding="utf-8")) for f in [exam.OUT / "words" / f"{kind}.marks.json"]}[f"{kind}.marks.json"]; get = lambda r, n: J[r][n]
    ways = {"the first": lambda v: 0, "the surest": lambda v: int(np.argmax(v[1:]))} | {f"again under {d}": (lambda v, d=d: 0 if v[1] >= v[0] - d / 100 else int(np.argmax(v[1:]))) for d in (5, 10, 20)}; base = None
    for name, way in ways.items():
        k = {n: way(v) for n, v in q.items()}; M = np.array([[get(runs[i], n)[m] for m in ("wrong", "sure", "sounds")] for n, i in k.items()], float); base = M if base is None else base; d = M - base; print(f"  {name:16s} others taken {100 * np.mean([i > 0 for i in k.values()]):3.0f} %   " + "   ".join(f"{m} {np.nanmean(M[:, j]):6.2f} ({np.nanmean(d[:, j]) / (np.nanstd(d[:, j], ddof=1) / len(M) ** 0.5 + 1e-9):+.1f})" for j, m in enumerate(("wrong", "sure", "sounds"))))


if __name__ == "__main__": main()
