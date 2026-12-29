"""How wrong several networks, and means of their weights, are about people that nobody has learnt from: the same pieces with the same chance for all, a quarter of a minute each.
python tools/mixes.py [--mend] [--keep <new run>] <mix> <mix> ..      a mix: "pilot-8" or "pilot-8:0.67+soup-56:0.33"; the first is the measure. "pilot-9/end": what the run had learnt at its end,
not the best of its four means (tune.py). --mend: the twin that mends, and a place counts as much as the Doctor finds it ruined. --keep: the best of all is written there, so never a worse one than the first
For every shelf the error and how sure the difference from the first is (pieces paired, in standard errors). What only some of them have (a window) is the mean of those."""
import os, sys, time; sys.path.insert(0, "."); import numpy as np, torch; from zvista import mouth, seedvc, tune
MEND, A = "--mend" in sys.argv, [a for a in sys.argv[1:] if a != "--mend"]; KEEP = A.pop(A.index("--keep") + 1) if "--keep" in A else None; MIX = [a for a in A if a != "--keep"]; SEEN = seedvc.MELS if MEND else mouth.VIEW; COUNT = int(os.environ.get("COUNT", 12)); kept = {}
torch.cuda.set_per_process_memory_fraction(0.7); W, G = seedvc.load(seen=SEEN); T = tune.Teacher(moods=0.0, seen=SEEN, blind=0.0, where=MEND); P = tune.Probe(T, count=COUNT, mend=MEND); del T; torch.cuda.empty_cache(); NAMES = dict(walker=dict(W.named_parameters()), guide=dict(G.named_parameters())); PUBLISHED = {k: {n: v.detach().cpu().float() for n, v in d.items()} for k, d in NAMES.items()}
def of(run):
    if run not in kept: kept[run] = torch.load(seedvc.kept(run) if not run.endswith("/end") else tune.RUNS / run[:-4] / "seedvc_end.pt", map_location="cpu", weights_only=True) if run != "published" else PUBLISHED
    return kept[run]
@torch.no_grad()
def wrong(mix):
    parts = [(p.split(":")[0], float(p.split(":")[1]) if ":" in p else 1.0) for p in mix.split("+")]
    for k, d in NAMES.items():
        for n, v in d.items(): got = [(of(r)[k][n].float(), w) for r, w in parts if n in of(r)[k]]; v.copy_((sum(x * w for x, w in got) / sum(w for _, w in got)).to(v) if got else PUBLISHED[k][n].to(v))
    out = {}
    for k, s in P.sets.items():
        e = []
        for j, m in enumerate(s):
            m = tune.moved(m, "cuda"); g = torch.Generator("cuda").manual_seed(j)
            with torch.autocast("cuda", torch.float16): e.append([float(tune.loss(W, G, m, torch.full((len(m["look"]),), t, device="cuda"), torch.randn(m["look"].shape, device="cuda", generator=g))) for t in (0.0, 0.05, 0.12, 0.35, 0.65)])
        out[k] = np.array(e)
    return out
t0 = time.time(); first, best = None, None
for mix in MIX:
    r = wrong(mix); first = first or r; line = ""
    for k in r: d = (r[k] - first[k]).mean(1); line += f"  {k[:9]} {r[k].mean():.4f} ({100 * (r[k].mean() / first[k].mean() - 1):+.1f} %, {d.mean() / max(1e-9, d.std(ddof=1) / len(d) ** 0.5) if r is not first else 0:+.1f})"
    q = np.mean([r[k].mean() / first[k].mean() for k in r]); better = best is None or q < best[0]; best = (q, mix) if better else best
    if better and KEEP: d = tune.RUNS / KEEP; d.mkdir(parents=True, exist_ok=True); torch.save({k: {n: v.detach().cpu().half() for n, v in e.items()} for k, e in NAMES.items()}, d / "seedvc.pt")
    at = np.mean([r[k].mean(0) / first[k].mean(0) for k in r], 0); print(f"{mix[:64]:65s} {100 * (q - 1):+.2f} %  along the way {' '.join(f'{100 * (v - 1):+.1f}' for v in at)} |{line}  {time.time() - t0:.0f} s", flush=True)
if KEEP: tune.terms(KEEP, *(p.split(":")[0].removesuffix("/end") for p in best[1].split("+"))); print(f"kept as {KEEP}: {best[1]}, {100 * (best[0] - 1):+.2f} %")
