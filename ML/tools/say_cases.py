"""Writes down what is said in the bad recordings of the exams, once, for the restoration that is told the text (seedvc.SeedVC.told).

    python tools/say_cases.py hurt broken devices phones        (inside ML/; 4 GB on the card, about a second a recording)

  heard   what Whisper large writes down from the ruined recording itself: what the plug-in does
  right   the text of the good recording (or the one that is known), laid over the ruined one: what the plug-in does when somebody has corrected the words"""
import json, sys, time; sys.path.insert(0, "."); sys.path.insert(0, "tools"); import numpy as np
from zvista import data, exam, scribe, seedvc, told
from zvista.measure import to16k
import real


def main():
    kinds = sys.argv[1:]; told.SAID.mkdir(parents=True, exist_ok=True); slow = lambda x: to16k(x, data.FS).astype(np.float32); jobs = []
    for k in kinds:
        for c in (real.devices() if k == "devices" else real.phones() if k == "phones" else exam.subjects([k])[k]):
            src, ref, true, text = (c[1], c[2], c[3], c[4]) if k in ("devices", "phones") else (c[2], c[3], c[4], None); tongue = {"devices": "en", "phones": "it"}.get(k) or exam.tongue(c)
            for f, good, words in ((src, true, text), (ref, None, None)):
                x = seedvc.even(exam.read(f)); x = x[: seedvc.KEPT * data.FS] if f is ref else x; x = slow(x)
                if not (told.SAID / f"{told.mark(x)}.json").exists(): jobs.append((c[0], x, tongue, None if good is None else slow(seedvc.even(exam.read(good))), words))
    if not jobs: print("all is written down"); return
    S, t0 = scribe.Scribe(), time.time(); L = [j[2] for j in jobs]; row = lambda W: [[w.text, w.start, w.end, w.sure, list(w.pieces)] for w in W]
    for i in [i for i, l in enumerate(L) if l is None]: L[i] = list(S.tongues)[int(S.tongue(S.hear([jobs[i][1]])).argmax())]
    heard = S.many([j[1] for j in jobs], L); G = [i for i, j in enumerate(jobs) if j[3] is not None]; good = dict(zip(G, S.many([jobs[i][3] for i in G], [L[i] for i in G])))
    for i, (n, x, _, _, text) in enumerate(jobs):
        d = dict(case=n, language=L[i], heard=row(heard[i][1])); ids = S.spell(" " + text) if text else [p for w in good[i][1] for p in w.pieces] if i in good and good[i][2] > -0.6 else None
        if ids: d["right"] = row(S.words(ids, *S.check(S.hear([x]), [L[i]], [ids])[0], len(x) / 16000))
        (told.SAID / f"{told.mark(x)}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    print(f"{len(jobs)} recordings, {time.time() - t0:.0f} s")


if __name__ == "__main__": main()
