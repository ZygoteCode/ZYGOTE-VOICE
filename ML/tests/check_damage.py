"""Every kind of damage on real voices: does it come back on its place, and how far does it move the envelopes?   python -m tests.check_damage   (inside ML/)"""
import sys, time
import numpy as np

from zvista import damage, data, ears


def main():
    rs = [r for r in data.recordings(("vctk", "gtsinger")) if data.split_of(r["corpus"], r["speaker"]) == "valid"]
    rng = np.random.default_rng(4)
    xs = [data.load_clean(rs[i]["path"], 8.0)[0] for i in rng.permutation(len(rs))[:4]]

    def bands(x):
        n = 2048
        F = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x, n)[::1024] * np.hanning(n), axis=1)) ** 2
        f = np.fft.rfftfreq(n, 1 / damage.FS)
        return np.stack([10 * np.log10(F[:, (f >= a) & (f < b)].mean(1) + 1e-9) for a, b in ((100, 1000), (1000, 3400), (3400, 8000), (8000, 16000))], 1)

    def report(name, ys, t):
        c, d = [], []
        for x, y in zip(xs, ys):
            m = min(len(x), len(y)); x, y = x[:m], y[:m]
            r = np.fft.irfft(np.fft.rfft(y, 1 << 20) * np.conj(np.fft.rfft(x, 1 << 20)))
            at = int(np.argmax(r)); c.append(((at if at < 1 << 19 else at - (1 << 20)), r.max() / np.sqrt(np.square(x).sum() * np.square(y).sum() + 1e-12)))
            A, B = bands(x), bands(y); w = A[:, 0] > A[:, 0].max() - 35
            d.append((B - A)[w].mean(0) - np.median((B - A)[w][:, 0]))
        print(f"{name:26s} shift {[v[0] for v in c]}, alike {np.mean([v[1] for v in c]):.2f}, bands {np.round(np.mean(d, 0), 1)} dB, {t / sum(map(len, xs)) * damage.FS:.3f} s per second", flush=True)
    for f in (damage.overload, damage.bits, damage.compressor, damage.gate, damage.cleaned, damage.resampled, damage.packets):
        for k in range(2):
            t = time.time(); ys = [np.asarray(f(x, np.random.default_rng(k * 10 + i)), np.float32) for i, x in enumerate(xs)]
            report(f.__name__, ys, time.time() - t)
    seen = {}
    r = np.random.default_rng(1)
    for kind in ("telephone", "call", "media") * 14:
        c = damage.codec_of(r, kind); seen.setdefault(c[0], c)
    for name, c in seen.items():
        t = time.time(); x = np.concatenate([v / (damage.loud(v) + 1e-9) * 0.08 for v in xs]); y = damage.through(x, c); t = time.time() - t
        if y is None:
            print(f"{name:26s} gives nothing: {c}"); continue
        at = np.cumsum([0] + [len(v) for v in xs])
        report(name + " " + " ".join(c[3][3:4]), [y[a: b] for a, b in zip(at, at[1:])], t)


if __name__ == "__main__":
    main()
