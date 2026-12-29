"""The restoration of the plug-in (network, picture of the damage, rules) against the laboratory, on one damaged recording.
   python -B -W ignore tests/check_mend.py [run]      (inside ML/)"""
import subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch

from zvista import data, damage, export
from zvista.disguise import plain_of
from zvista.net import BANDS, FLOORS
from zvista.restore import REACH, Mender

run = Path("runs") / sys.argv[1] / "net.pt" if len(sys.argv) > 1 else None
torch.manual_seed(3)
if run:
    s = torch.load(run, map_location="cpu", weights_only=True)
    m = Mender(s["shape"]["d"], REACH[s["shape"]["reach"]]); m.load_state_dict(s["net"])
else:
    m = Mender(64)
    torch.nn.init.normal_(m.leave.weight, std=0.05)
P = data.Pool("vctk_same")
i = next(k for k, r in enumerate(P.items) if data.split_of(r["corpus"], r["speaker"]) == "valid")
LAB = data.audio.ROOT / "build/release-dsp/Tools/zvoice_lab.exe"
with tempfile.TemporaryDirectory() as d:
    print(export.mender(m, d + "/m.zvn", compact=False), "bytes")
    x = data.audio.read(P.items[i]["path"], data.FS) if hasattr(data.audio, "read") else None
    import soundfile as sf
    from zvista.measure import to16k
    x, fs = sf.read(P.items[i]["path"], dtype="float32")
    from scipy.signal import butter, sosfilt
    x = sosfilt(butter(6, 5000, fs=fs, output="sos"), x).astype(np.float32)
    sf.write(d + "/in.wav", x, fs, subtype="FLOAT")
    Path(d + "/list.txt").write_text(f"{d}/in.wav|{d}/out.npy|60|600\n")
    subprocess.run([str(LAB), "analyse", d + "/list.txt", "1"], check=True, capture_output=True)
    a = torch.from_numpy(np.load(d + "/out.npy").astype(np.float32))
    p = subprocess.run([str(LAB), "mend", d + "/m.zvn", d + "/in.wav", d + "/said.f32", "60", "600"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    got = torch.from_numpy(np.fromfile(d + "/said.f32", np.float32).reshape(-1, 480))
env, perf = a[None, :, 5:], a[None, :, :5]
top = torch.quantile(perf[0, :, 4], 0.95)[None, None, None]
u, came, base = Mender.see(env, perf, top)
slow = Mender.remember(u, torch.ones(u.shape[:2]))
with torch.no_grad():
    more, doubt = m.eval()(u, slow)
off = lambda x, y: f"largest difference {float((x - y).abs().max()):.4f}, median {float((x - y).abs().median()):.6f}"
print("correction, dB:", off(got[:, :160], more[0]), " range", float(more.min()), float(more.max()))
print("doubt:", off(got[:, 160:320].clamp(-2, 7), doubt[0]))
# half way of the knob: the network is believed; loud frames stay as loud as they were (a slow shift of all bands)
want = came[0] + base[0, :, None] + more[0]
v = perf[0, :, 0] > 0
d = got[:, 320:] - want
d[~v, :80] = 0
shift = d[:, 80:].median(1).values
print("restored envelopes: without the common shift", f"{float((d[v] - shift[v, None]).abs().median()):.5f} dB median, {float((d[v] - shift[v, None]).abs().quantile(0.99) if v.sum() * 160 < 1.6e7 else 0):.3f} dB in 99 %, shift {float(shift.min()):.2f} .. {float(shift.max()):.2f}")
