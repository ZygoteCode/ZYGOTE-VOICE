"""Which network writes down best what is said in ruined recordings, and with which rules.

    python tools/scribes.py large turbo [large-plain ..]        (inside ML/; 4 GB on the card)

  hurt      bad recordings of our own making, of people nobody has learnt from (exam.hurt): Italian and English read, Italian sung
  devices   the same reading in a studio and through a tablet or a telephone in real rooms (real.devices)
  phones    Italians who recorded themselves; what they said is known
What is right is what both networks write down from the good recording, where they agree to three letters of a hundred. "-plain": without marks of time."""
import json, sys, time; sys.path.insert(0, "."); sys.path.insert(0, "tools"); import numpy as np, torch
from zvista import exam, scribe, whisper
import real


def main():
    names = [a for a in sys.argv[1:] if a != "--each"] or ["large", "turbo"]; C = [(k, c) for k, v in (("hurt", exam.hurt()), ("devices", real.devices()), ("phones", real.phones())) for c in v]; tongue = lambda k, c: exam.tongue(c) if k == "hurt" else "en" if k == "devices" else "it"; L = [tongue(k, c) for k, c in C]
    good = [i for i, (k, c) in enumerate(C) if k != "phones"]; bad = [exam.low(exam.read(c[1] if k != "hurt" else c[2])) for k, c in C]; fine = {i: exam.low(exam.read(C[i][1][3 if C[i][0] == "devices" else 4])) for i in good}; keep = exam.OUT / "scribes.json"; M = json.loads(keep.read_text(encoding="utf-8")) if keep.exists() else {}
    for n in dict.fromkeys([*names, "large", "turbo"]):
        z, plain, S = {"large": scribe.LARGE, "turbo": whisper.TURBO}[n.split("-")[0]], "-plain" in n, None
        for what, I in (("bad", range(len(C))), ("good", good)):
            if n in M and what in M[n] or what == "good" and n not in ("large", "turbo"): continue
            S = S or scribe.Scribe(z); t = time.time(); S.stamps = not plain; got = S.many([(bad if what == "bad" else fine)[i] for i in I], [L[i] for i in I]); M.setdefault(n, {})[what] = {str(i): (" ".join(w.text for w in g[1]), [w.sure for w in g[1]], g[2]) for i, g in zip(I, got)}; keep.write_text(json.dumps(M, ensure_ascii=False), encoding="utf-8"); print(f"{n} {what}: {time.time() - t:.0f} s for {len(I)}", flush=True)
        del S; torch.cuda.empty_cache()
    truth = {}
    for i, (k, c) in enumerate(C):
        if k == "phones": truth[i] = c[4]; continue
        a, b = M["large"]["good"][str(i)], M["turbo"]["good"][str(i)]
        if whisper.errors(a[0], b[0]) <= 0.03 and len(whisper.plain(a[0]).split()) >= 5: truth[i] = a[0]
    print(f"{len(truth)} of {len(C)} with certain words")
    for g, on in (("all", lambda k, c: True), ("Italian read", lambda k, c: k == "hurt" and "librivox" in c[0]), ("English read", lambda k, c: k == "hurt" and exam.tongue(c) == "en"), ("Italian sung", lambda k, c: k == "hurt" and "songs" in c[0]), ("devices", lambda k, c: k == "devices"), ("phones", lambda k, c: k == "phones")):
        I = [i for i in truth if on(*C[i])]
        if not I: continue
        e = {n: np.array([100 * whisper.errors(M[n]["bad"][str(i)][0], truth[i]) for i in I]) for n in names}; f = e[names[0]]; print(f"  {g:14s}{len(I):4d}   " + "   ".join(f"{n} {v.mean():5.2f}" + ("" if v is f else f" ({(v - f).mean():+.2f}, {(v - f).mean() / ((v - f).std(ddof=1) / len(I) ** 0.5 + 1e-9):+.1f})") for n, v in e.items()))
    if "--each" in sys.argv: [print(f"{C[i][1][0][:30]:31s}" + " | ".join(M[n]["bad"][str(i)][0] for n in names) + " || " + truth[i]) for i in truth if any(whisper.errors(M[n]["bad"][str(i)][0], truth[i]) > 0.02 for n in names)]


if __name__ == "__main__": main()
