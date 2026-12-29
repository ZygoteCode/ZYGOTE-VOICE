"""The Listener of the plug-in against PyTorch, on a real recording and random weights."""
import subprocess, sys, tempfile
sys.path.insert(0, "ML")
from pathlib import Path
import numpy as np, soundfile as sf, torch
from zvista import data, export, net
LAB = data.audio.ROOT / sys.argv[1] if len(sys.argv) > 1 else data.LAB
torch.manual_seed(5)
m = net.Listener(96, (2, 1, 1, 0, 3)).eval()
P = data.Pool("vctk_same"); i = P.speakers["p226"][2]; r = P.items[i]
s = slice(r["at"], r["at"] + r["n"]); T = lambda x: torch.from_numpy(np.array(x)).float()[None]
perf, env = T(P.perf[s]), T(P.env[s])
top = torch.quantile(perf[..., 4], 0.95, dim=1).view(1, 1, 1)
with torch.no_grad():
    want = m(net.Listener.see(env, perf, top))[0].numpy()
with tempfile.TemporaryDirectory() as d:
    d = Path(d).as_posix()
    export.listener(m, d + "/l.zvn", compact=False)
    sf.write(d + "/a.wav", data.load_clean(r["path"])[0], 44100, subtype="FLOAT")
    print(subprocess.run([str(LAB), "listen", d + "/l.zvn", d + "/a.wav", d + "/c.f32", "60", "600"], capture_output=True, text=True))
    got = np.fromfile(d + "/c.f32", np.float32).reshape(-1, 256)
    n = min(len(got), len(want)); e = np.abs(got[:n] - want[:n])
    print(f"content: worst difference {e.max():.4f} on a scale of {want.std():.2f}, {n} frames")
