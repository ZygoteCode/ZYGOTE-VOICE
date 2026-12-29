"""Between the healed ear and the one that has learnt to read: weights a part of the way from the one to the other (Wortsman et al. 2022), and what the letters say made softer. How far from the good recordings,
and how well the right words are read, on people that nobody has learnt from.

    python tools/told_between.py tell-1        (inside ML/; 3 GB on the card, two minutes)"""
import sys; sys.path.insert(0, "."); sys.path.insert(0, "tools")
import numpy as np, torch
from zvista import seedvc, told, tune, whisper
import heal_words, tell_words


@torch.no_grad()
def main():
    run = sys.argv[1]; N, old, T, L = told.load(run), {k: v.float() for k, v in whisper.ear(tune.RUNS / seedvc.EAR).state_dict().items()}, whisper.load(), tell_words.Lessons("held"); new = {k: v.clone() for k, v in N.ear.state_dict().items()}; out = [k.o.weight.clone() for k in N.looks], [k.o.bias.clone() for k in N.looks]
    far = heal_words.Far(T, *(torch.from_numpy(np.array(v)) for v in (L.good[:24].astype(np.float32) / 32768, L.much[:24]))); read = tell_words.Reader(); W = [(i, *tell_words.cached((i, "none"))) for i in L.sure[:48]]; base = {}
    with torch.autocast("cuda", torch.float16): good = [T(torch.from_numpy(w[2])[None].cuda()).float()[0].cpu() for w in W]
    for a, b in ((0.0, 0.0), (0.25, 1.0), (0.5, 1.0), (0.75, 1.0), (1.0, 1.0), (0.5, 0.75), (0.5, 0.5), (0.75, 0.75)):
        N.ear.load_state_dict({k: old[k] + a * (new[k] - old[k]) for k in new}); [k.o.weight.copy_(b * w) for k, w in zip(N.looks, out[0])]; [k.o.bias.copy_(b * w) for k, w in zip(N.looks, out[1])]; say = []
        for kind in ("none", "heard", "right"):
            E = []
            for (i, x, g, m, _, p, l), y in zip(W, good):
                t = tell_words.cached((i, kind))[3]; y = y.cuda()
                with torch.autocast("cuda", torch.float16): h = N(torch.from_numpy(x)[None].cuda(), *told.pack([t], short=True)).float()
                d = far(h[0], y)[0][torch.from_numpy(m).cuda() > 0.5]; E.append((float(d.mean()), float(d.sort().values[-len(d) // 10:].mean()), float(read(h.half(), [p], [l])[0])))
            E = np.array(E); base.setdefault(kind, E); d = E - base[kind]; z = d.mean(0) / (d.std(0) / len(d) ** 0.5 + 1e-9); say.append(f"{kind}: far {E[:, 0].mean():.3f} ({z[0]:+.1f}) worst tenth {E[:, 1].mean():.3f} ({z[1]:+.1f}) read {E[:, 2].mean():.3f} ({z[2]:+.1f})")
        print(f"ear {a:.2f}, letters {b:.2f} | " + " | ".join(say), flush=True)


if __name__ == "__main__": main()
