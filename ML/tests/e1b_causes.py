"""Which part of the representation costs quality? One change at a time, on real voices, without any network."""
import sys
sys.path.insert(0, "ML")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from zvista import audio, rep, synth, measure

def setup(hop, bands):
    rep.HOP = synth.HOP = hop
    rep.BANDS = synth.BANDS = bands
    rep.CENTRES = synth.CENTRES = rep.band_centres(bands)

def cases():
    s, v = audio.SPEECH, audio.SINGING
    out = [("speech", sorted((s / f"vctk/{p}").glob("*.flac"))[10], 0) for p in ("p225", "p226", "p245", "p251")]
    out += [("italian", f, 40) for f in sorted((s / "librivox/Italian").glob("*.mp3"))[::9][:4]]
    out += [("singing", sorted((v / g / "excerpts" / t).glob("*.wav"))[0], 1) for g, t in (("female1", "vibrato"), ("female2", "straight"), ("male1", "vibrato"), ("male2", "straight"))]
    return out

VARIANTS = ["base 512/64", "hop 256", "hop 128", "bands 96", "hop 256 bands 96", "two noises (floor)", "true phase of STFT, own size"]

def one(c):
    kind, path, start = c
    x = audio.hum_free(audio.load(path, start=start, seconds=4))
    x = x / max(1e-6, np.abs(x).max()) * 0.5
    t, f, v, _ = audio.track(x)
    res = []
    for name, hop, bands in (("a", 512, 64), ("b", 256, 64), ("c", 128, 64), ("d", 512, 96), ("e", 256, 96)):
        setup(hop, bands)
        centres = rep.centres_of(rep.frames_of(len(x)))
        f0, sl = rep.f0_at(t, f, v, centres)
        H, N = rep.analyse(x, f0, sl)
        y = synth.render(H, N, f0, len(x))
        if name == "a":
            z = synth.render(H, N, f0, len(x), seed=9)
            floor = (*measure.pesq_estoi(y, z), measure.mel_distance(y, z))
        res.append((*measure.pesq_estoi(x, y), measure.mel_distance(x, y)))
    res.append(floor)
    # the 128 mel bands alone with the phase of the recording: what the magnitudes themselves can carry
    M = measure.mel_bank(44100, 2048, 128)
    S = np.fft.rfft(np.stack([np.pad(x, 1024)[i * 256: i * 256 + 2048] * rep.hann(2048) for i in range(len(x) // 256 + 1) if i * 256 + 2048 <= len(x) + 2048]), axis=1)
    m = np.abs(S) @ M.T
    back = np.maximum(m @ np.linalg.pinv(M).T, 1e-7)
    Y = back * np.exp(1j * np.angle(S))
    y = np.zeros(len(x) + 4096); w = rep.hann(2048); n2 = np.zeros_like(y)
    for i, fr in enumerate(np.fft.irfft(Y, axis=1)):
        y[i * 256: i * 256 + 2048] += fr * w; n2[i * 256: i * 256 + 2048] += w * w
    y = (y / np.maximum(n2, 1e-3))[1024: 1024 + len(x)]
    res.append((*measure.pesq_estoi(x, y), measure.mel_distance(x, y)))
    return kind, res

if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(one, cases()))
    for k in ("speech", "italian", "singing"):
        A = np.mean([r[1] for r in R if r[0] == k], axis=0)
        print(k)
        for n, a in zip(VARIANTS, A):
            print(f"   {n:30s} PESQ {a[0]:.2f}  ESTOI {a[1]:.3f}  mel {a[2]:.2f} dB")
