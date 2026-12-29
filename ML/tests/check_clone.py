"""The whole chain of the plug-in (analysis, performance, voice vector, operator, answers) against the laboratory, on real recordings
and a network with random weights and a random transport: what sounds is what was trained."""
import subprocess, sys, tempfile
sys.path.insert(0, "ML")
from pathlib import Path
import numpy as np, soundfile as sf, torch
from zvista import batches, data, export, losses, net, voice

LAB = data.audio.ROOT / sys.argv[1] if len(sys.argv) > 1 else data.LAB
torch.manual_seed(3)
m = net.Core(d=64, features=40)
with torch.no_grad():
    for b in m.blocks:
        b.steer.weight.normal_(0, 0.05); b.steer.bias.normal_(0, 0.05)
    m.hold.uniform_(1, 4)  # another trust for every fineness
m = m.eval()
torch.manual_seed(5)
Q = [torch.linalg.qr(torch.randn(80, 80))[0] for _ in range(2)]
life = torch.stack([q @ torch.diag(torch.linspace(0.9, 2.4, 80)) @ q.T for q in Q])  # a transport as large as a real one
life = voice.Finish(life, voice.taps_of(torch.exp(0.05 * torch.arange(16.0) + 0.3 * torch.randn(2, 80, 1))), 2.0, 9.0)
P = data.Pool("vctk_same")
a, b = [P.speakers[s] for s in ("p226", "p229")]
refs, src = b[:3], a[4]

def rows(i):
    r = P.items[i]
    s = slice(r["at"], r["at"] + r["n"])
    return np.array(P.perf[s]), np.array(P.env[s, :160], np.float32), P.on_frames(i), np.array(P.env[s, 160:240], np.float32)

R = [rows(i) for i in refs]
st = [batches.style(p, e) for p, e, _, _ in R]
sp = batches.Speaker(np.concatenate([r[0] for r in R]), np.concatenate([s[0] for s in st]), np.concatenate([s[1] for s in st]))
seen = np.minimum.reduce([batches.bandwidth(P, i) for i in refs])
T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float()[None]
def heard(p, e, c, s, normal, lf=None):
    y = np.maximum(e - p[:, 4:5], net.FLOORS)
    return T(c), T(batches.performance(p, s[0], s[1], normal, lf)), T(np.where(seen > 0, y, -45.0)), T(p[:, 4])
with torch.no_grad():
    H = [heard(p, e, c, s, sp) for (p, e, c, _), s in zip(R, st)]
    g = m.identity(torch.cat([h[2] for h in H], 1), torch.cat([h[1] for h in H], 1), torch.cat([h[0] for h in H], 1), torch.ones(1, sum(h[0].shape[1] for h in H)))
    loud, perf, y = (torch.cat([h[k] for h in H], 1) for k in (3, 1, 2))
    wh, wn, _ = net.weights(loud, torch.tensor([[sp.top]]), perf[..., 0], y)
    p, e, c, _ = rows(src)
    s = batches.style(p, e)
    own = batches.Speaker(p, *s)
    ratio = 2 ** (sp.mu - own.mu)
    lf = np.log2(np.maximum(p[:, 0] * ratio, 1.0))
    q = T(c), T(batches.performance(p, s[0], s[1], own, lf))
    v = voice.Voice(m, life, dict(content=torch.cat([h[0] for h in H], 1), perf=perf, y=y, wh=wh, wn=wn, seen=T(seen)), [h[0].shape[1] for h in H])
    raw = v.raw(dict(content=q[0], perf=q[1]))
    alone = m.answer(m.phi(*q, g), v.op)[0]
    print(f"the memory adds {float((raw - alone).square().mean().sqrt()):.2f} dB to answers that spread over {float(alone.std()):.1f} dB; {len(v.memory[0])} sounds")
    ans = v(dict(content=q[0], perf=q[1]))
    ans = losses.level(ans, losses.pitch_of(q[1]))[0].numpy()

with tempfile.TemporaryDirectory() as d:
    d = Path(d).as_posix()
    print(export.core(m, d + "/m.zvn", compact=False, finish=life), "bytes")
    def files(i, name):
        sf.write(f"{d}/{name}.wav", data.load_clean(P.items[i]["path"])[0], 44100, subtype="FLOAT")
        P.on_frames(i).astype(np.float32).tofile(f"{d}/{name}.content")
        return f"{d}/{name}.wav", f"{d}/{name}.content"
    A = files(src, "src"); B = [files(i, f"r{k}") for k, i in enumerate(refs)]
    Path(d + "/jobs.txt").write_text("|".join([*A, d + "/out.wav", "match", ";".join(x for f in B for x in f), "60", "600", d + "/ans.f32", d + "/said.f32"]) + "\n")
    print(subprocess.run([str(LAB), "clone", d + "/m.zvn", d + "/jobs.txt"], capture_output=True, text=True))
    got = np.fromfile(d + "/ans.f32", np.float32).reshape(-1, 161)
    said = np.fromfile(d + "/said.f32", np.float32).reshape(-1, 256)
    mine = voice.lean(q[0][0], q[1][0, :, 0], v.memory).numpy()
    off = np.abs(said[: len(mine)] - mine[: len(said)]).max(1)
    print(f"the way the voice says it: largest difference {off.max():.4f}, frames beyond 0.01: {np.flatnonzero(off > 0.01)[:30]}")
    n = min(len(got), len(ans))
    diff = np.abs(got[:n, :160] - ans[:n])
    voiced = p[:n, 0] > 0
    print(f"answers: median difference {np.median(diff):.4f} dB, 99.9 % {np.quantile(diff, 0.999):.4f}, worst {diff.max():.3f} (levels spread over {ans.std():.1f} dB); confidence {got[:, 160].min():.2f}..{got[:, 160].max():.2f}")
    x, y = sf.read(A[0])[0], sf.read(d + "/out.wav")[0]
    print("output", len(y) == len(x), "level", round(20 * np.log10(np.std(y) / np.std(x)), 2), "dB, peak", round(float(np.abs(y).max()), 3))
    if diff.max() > 0.1:
        t, b = np.unravel_index(diff.argmax(), diff.shape)
        bad = np.flatnonzero(diff.max(1) > 0.1)
        print(f"worst in frame {t} of {n}, band {b}; frames beyond 0.1 dB: {bad[:40]}")
