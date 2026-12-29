"""Does it help to believe the text more than the ear has learnt to? What it hears with the text, and beyond: told + g (told - untold). How far from the good recording (as the twin that mends sees it), on
people that nobody has learnt from, over all rows and over those where the ear without a text is worst; and how well the right words are read.

    python tools/told_more.py tell-1        (inside ML/; 3 GB on the card, a minute)"""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "tools")
import numpy as np, torch
from zvista import seedvc, told, tune, whisper
import heal_words, tell_words


@torch.no_grad()
def main():
    N, B, T, L = told.load(sys.argv[1]), whisper.ear(tune.RUNS / seedvc.EAR), whisper.load(), tell_words.Lessons("held"); far = heal_words.Far(T, *(torch.from_numpy(np.array(v)) for v in (L.good[:24].astype(np.float32) / 32768, L.much[:24]))); read = tell_words.Reader(); out = {}
    for i in L.sure[:48]:
        x, g, m, _, p, l = tell_words.cached((i, "none")); X = torch.from_numpy(x)[None].cuda(); on = torch.from_numpy(m).cuda() > 0.5
        with torch.autocast("cuda", torch.float16): good, old, none = T(torch.from_numpy(g)[None].cuda()).float(), B(X).float(), N(X, *told.pack([told.letters([], x)])).float()
        base = far(old, good)[0][0]; bad = on & (base > base[on].quantile(0.9))
        def note(k, h): d = far(h, good)[0][0]; out.setdefault(k, []).append((float(d[on].mean()), float(d[bad].mean()), float(read(h.half(), [p], [l])[0])))
        note("the healed ear", old); note("no text", none)
        for kind in ("heard", "right"):
            t = tell_words.cached((i, kind))[3]
            with torch.autocast("cuda", torch.float16): h = N(X, *told.pack([t])).float()
            for s in (0.0, 0.5, 1.0, 2.0): note(f"{kind}, {s:.1f} beyond", h + s * (h - none))
            note(f"{kind}, on the healed ear", old + h - none); note(f"{kind}, half healed", 0.5 * (old + h)); note(f"{kind}, 1.5 on the healed", old + 1.5 * (h - none))
    a = {k: np.array(v) for k, v in out.items()}; b = a["the healed ear"]
    for k, v in a.items(): d = v - b; z = d.mean(0) / (d.std(0) / len(d) ** 0.5 + 1e-9); print(f"{k:26s} far {v[:, 0].mean():.3f} ({z[0]:+.1f})   where it was worst {v[:, 1].mean():.3f} ({z[1]:+.1f})   read {v[:, 2].mean():.3f} ({z[2]:+.1f})")


if __name__ == "__main__": main()
