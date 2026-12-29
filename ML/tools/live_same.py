"""Is the live engine of the plug-in the one of the laboratory? The same network, the same noise, the same nine seconds of the voice, one performance: live.Stream here, `zvoice_lab stream` there, and how far
the two are apart in the spectrogram, dB, beside how far two runs of the laboratory with other noise are.

    python tools/live_same.py <run> <folder with its graphs> 24 12 [--mend] [--quick quick-1]        (inside ML/; on the card, one minute; --quick: the folder has the graphs of this ear too)"""
import subprocess, sys
from pathlib import Path

import numpy as np, soundfile, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zvista import data, live, seedvc, tune, whisper  # noqa: E402

LAB = Path(__file__).resolve().parents[2] / "build/release-dsp/Tools/zvoice_lab.exe"


def main():
    run, folder, C, A = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); mend = "--mend" in sys.argv; quick = sys.argv[sys.argv.index("--quick") + 1] if "--quick" in sys.argv else None; n = 775 * data.HOP; out = Path("runs/live_same"); out.mkdir(exist_ok=True)
    first = sorted(Path("runs/heard/cases_acted").glob("*.source.wav"))[0]; read = lambda p: (lambda x, f: seedvc.resampled(x, f) if hasattr(seedvc, "resampled") else x)(*soundfile.read(p, dtype="float32")); x, r = read(first), read(str(first).replace("source", "reference"))
    x, r = (v.mean(1) if v.ndim > 1 else v for v in (x, r)); r = np.tile(r, -(-n // len(r)))[:n].astype(np.float32); x = x.astype(np.float32)
    for name, v in (("x", x), ("r", r)): soundfile.write(out / f"{name}.wav", v, data.FS, subtype="FLOAT")
    np.random.default_rng(0).standard_normal((6000, seedvc.MELS)).astype(np.float32).tofile(out / "noise.f32")
    p = subprocess.run([str(LAB), "stream", str(out / "x.wav"), str(out / "r.wav"), str(out / f"cpp_{C}.wav"), folder, "0", str(C), str(A), "0", "1" if mend else "0", str(out / "noise.f32")], capture_output=True, text=True); print(p.stdout + p.stderr)
    S = seedvc.SeedVC(run); S.through, S.live, S.strict, S.road = "1hw" if mend else "12", (C, A), False, None; e = seedvc.even(r)
    with torch.inference_mode(): who = S.voice(S.hear(e)["x16"]); who = seedvc.healed(who) if mend else who
    E = whisper.ear(tune.RUNS / quick) if quick else None; made = [live.Stream(S, e, who, 0.0, C, A, ear=S.healer() if mend else None, seed=k, quick=E, colour=0.0 if mend else 0.8).all(x)[: len(x)] for k in (0, 1)]; made.append(soundfile.read(out / f"cpp_{C}.wav", dtype="float32")[0][: len(x)])
    for k in (0, 1): soundfile.write(out / f"lab_{C}_{k}.wav", made[k], data.FS, subtype="FLOAT")
    look = [S.mel(torch.from_numpy(np.ascontiguousarray(v)).cuda()[None])[0].cpu().numpy() for v in made]; loud = look[0].mean(0); there = loud > np.quantile(loud, 0.95) - 4; far = lambda a, b: 8.686 * np.abs(a - b)[:, there].mean()
    snr = lambda a, b: 10 * np.log10(np.square(a).sum() / np.square(a - b).sum()); print(f"plug-in against laboratory {far(look[0], look[2]):.2f} dB apart, wave {snr(made[0], made[2]):.1f} dB; laboratory with other noise {far(look[0], look[1]):.2f} dB, wave {snr(made[0], made[1]):.1f} dB")


if __name__ == "__main__":
    main()
