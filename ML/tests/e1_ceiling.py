"""How good can direct synthesis from the representation sound at best? Closed-form analysis and synthesis of real voices, no network."""
import sys
sys.path.insert(0, "ML")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from zvista import audio, rep, synth, measure

def cases():
    s, v = audio.SPEECH, audio.SINGING
    out = [("speech", sorted((s / f"vctk/{p}").glob("*.flac"))[10], 0) for p in ("p225", "p226", "p229", "p231", "p245", "p246", "p251", "p257")]
    out += [("italian", f, 40) for f in sorted((s / "librivox/Italian").glob("*.mp3"))[::6][:6]]
    for g in ("female1", "female2", "male1", "male2"):
        for tech in ("straight", "vibrato"):
            out.append(("singing", sorted((v / g / "excerpts" / tech).glob("*.wav"))[0], 1))
    return out

def one(c):
    kind, path, start = c
    x = audio.hum_free(audio.load(path, start=start, seconds=6))
    x = x / max(1e-6, np.abs(x).max()) * 0.5
    t, f, v, _ = audio.track(x)
    centres = rep.centres_of(rep.frames_of(len(x)))
    f0, sl = rep.f0_at(t, f, v, centres)
    H, N = rep.analyse(x, f0, sl)
    res = [kind, str(path.stem)[:28]]
    for mode in (dict(phase_mode="min"), dict(phase_mode="zero"), dict(phase_mode="min", noise_mod=0.6)):
        y = synth.render(H, N, f0, len(x), **mode)
        p, e = measure.pesq_estoi(x, y)
        res += [p, e, measure.mel_distance(x, y)]
    return res

if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(one, cases()))
    print("kind     file                          min phase: PESQ ESTOI mel dB | zero phase | min + modulated noise")
    for r in R:
        print(f"{r[0]:8s} {r[1]:28s} " + " | ".join(f"{r[i]:.2f} {r[i+1]:.3f} {r[i+2]:.2f}" for i in (2, 5, 8)))
    for k in ("speech", "italian", "singing"):
        a = np.mean([r[2:] for r in R if r[0] == k], axis=0)
        print(f"MEAN {k:30s}   " + " | ".join(f"{a[i]:.2f} {a[i+1]:.3f} {a[i+2]:.2f}" for i in (0, 3, 6)))
