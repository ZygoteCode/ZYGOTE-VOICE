"""Every kind of lesson with every kind of window, through teacher, loss and anchor, with a gradient: before anything is trained. On the card, 5 GB, half a minute.
python tools/check_lessons.py [run that learns the voice] [run of the twin that mends]"""
import sys, time

sys.path.insert(0, ".")
import numpy as np
import torch

from zvista import mouth, seedvc, tune

VOICE, TWIN = (sys.argv[1:] + ["half8", "mend-1"][len(sys.argv) - 1:])[:2]; t0 = time.time(); bad = 0
torch.cuda.set_per_process_memory_fraction(0.84); old = [n.half() for n in seedvc.load()]
for name, seen, start, mend in (("the voice", mouth.VIEW, VOICE, False), ("a ruined recording", seedvc.MELS, TWIN, True)):
    W, G = seedvc.load(seen=seen); seedvc.towards(W, G, start); [p.requires_grad_(True) for p in [*W.parameters(), *G.parameters()]]; tune.lighter(W); T = tune.Teacher(moods=0.5, seen=seen, blind=0.0); F = tune.Feeder("train", ahead=0, cross=0.2, pairs=0.2, spoil=1.0 if mend else 0.0, mend=mend); rng = np.random.default_rng(2)
    for kind, draw in ((("spoilt", lambda: F.spoil(rng)),) if mend else (("of himself", lambda: F.draw(rng, "vctk")), ("telephone", lambda: F.draw(rng, "emozionalmente")), ("Italian songs", lambda: F.draw(rng, "italian_songs")), ("true pairs", lambda: F.pair(rng)), ("between two people", lambda: F.cross(rng)))):
        m = T(draw()); assert m["seen"].shape[2] == seen, (kind, m["seen"].shape)
        with torch.autocast("cuda", torch.float16): e = tune.anchor(W, G, old, m, 0.35) if "cross" in m else tune.loss(W, G, m, alike=(T.voice, 0.25))
        e.backward(); g = sum(float(p.grad.float().norm() ** 2) for p in W.parameters() if p.grad is not None) ** 0.5; w = float(W.window.a.weight.grad.float().norm()); [setattr(p, "grad", None) for p in [*W.parameters(), *G.parameters()]]; fine = np.isfinite(g) and np.isfinite(float(e)); bad += not fine
        print(f"{name:18s} {kind:20s} loss {float(e):.3f}  gradient {g:.2f}, of the window {w:.4f}  {'fine' if fine else 'NOT FINITE'}  {time.time() - t0:.0f} s", flush=True)
    del W, G, T, F, m, e; torch.cuda.empty_cache()
print(f"{'all fine' if not bad else f'{bad} not fine'}, most memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB"); sys.exit(bool(bad))
