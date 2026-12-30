"""How a voice of RVC says things a moment at a time, against the same voice with the whole file before it: which chunk, which look ahead, how much of the past. Both get the same noise at the same moment, so
what is left between them is what the haste costs. The engine itself is Source/Large/Rvc/RvcLive.cpp.

    python -m tools.rvc_live try            (inside ML/) one change at a time around the usual setting
    python -m tools.rvc_live one key=value ..  one setting, saved to exports/rvc/<name>.wav beside the whole one"""
import sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal

from zvista import audio, hubert, pitches, rmvpe, rvc

ROOT, HOP16 = audio.ROOT, 160
SAYS = {"reads": ("00_speech_p243_to_p239", 40), "joy": ("03_joy_30847_to_p278", 40), "sings": ("06_song_f6_caro_vibrato_to_p239", 40), "aria": ("06_song_f6_caro_vibrato_to_p239", 12)}  # who performs, the speaker of the voice


def sound16(name, seconds=9.0):
    import soundfile as sf
    x, r = sf.read(ROOT / f"build/examples/{name}.wav", dtype="float32"); x = x if x.ndim == 1 else x.mean(1); x = signal.resample_poly(x, 16000, r).astype(np.float32)
    x = x[: int(seconds * 16000) // 320 * 320]; return x / max(1.0, np.abs(x).max() / 0.95)


class Voice:
    def __init__(self, rate="48", ear="fcpe", device="cuda"):
        c = torch.load(rvc.APPLIO / f"rvc/models/pretraineds/hifi-gan/f0G{rate}k.pth", map_location="cpu", weights_only=True)["model"]; t = {k: v for k, v in c.items() if not k.startswith("enc_q")}
        self.words, self.sound, self.table, self.d = rvc.fill(rvc.Words(), t).to(device), rvc.fill(rvc.Sound("hifi", rate), t).to(device), t["emb_g.weight"].float().to(device), device
        self.hear, self.fcpe, self.rmvpe = hubert.load("contentvec", device), pitches.fcpe(device), rmvpe.load(device); self.hop, self.rate = self.sound.hop, self.sound.rate

    @torch.inference_mode()
    def phones(self, x, usual=None):
        """usual: mean and mean square of the first filter's channels, in place of those of this window; what they are in this window lies in self.seen afterwards."""
        n, x = self.hear, torch.from_numpy(x)[None].to(self.d); h = n.convs[0](x[:, None]); self.seen = torch.stack([h[0].mean(1), h[0].square().mean(1)]); m, q = self.seen if usual is None else usual(self.seen); real = n.first.forward
        n.first.forward = lambda v: (v - m[None, :, None]) / torch.sqrt((q - m * m).clamp(min=0) + 1e-5)[None, :, None] * n.first.weight[None, :, None] + n.first.bias[None, :, None]
        try: h = n(x)[0][0]
        finally: n.first.forward = real
        return torch.cat([h, h[-1:]]).repeat_interleave(2, 0)[: x.shape[1] // HOP16]

    @torch.inference_mode()
    def pitch(self, x, ear, level=None):
        level = np.quantile(np.abs(x), 0.999) if level is None else level; x = x / max(level, 1e-9)
        f = pitches.track(self.fcpe, x) if ear == "fcpe" else rmvpe.track(self.rmvpe, x)[0]; return np.asarray(f[: len(x) // HOP16], np.float64)

    @torch.inference_mode()
    def told(self, phones, f): return self.words(phones[None], torch.from_numpy(rvc.steps(f).astype(np.float32))[None].to(self.d))[0]

    @torch.inference_mode()
    def say(self, told, noise, who, source):
        m, s = told.split(rvc.D); z = m + torch.exp(s) * torch.from_numpy(noise).to(self.d) * 0.66666; return self.sound(z[None], self.table[who][None], torch.from_numpy(source)[None, None].to(self.d))[0].float().cpu().numpy()


def swing(f, rate, hop, grain, phase=0.0):
    """The source from this phase on, and the phase at its end."""
    g = np.repeat(f, hop); p = phase + np.cumsum(g / rate); on = g > 0
    return (0.1 * np.sin(2 * np.pi * p) * on + np.where(on, 0.003, 0.1 / 3) * grain).astype(np.float32), float(p[-1] % 1.0) if len(p) else phase


def whole(v, x, who, ear, noise, grain, pad=100):
    b, a = signal.butter(5, 48, "high", fs=16000); y = signal.filtfilt(b, a, x).astype(np.float32); y = np.pad(y, pad * HOP16, mode="reflect"); f = v.pitch(y, ear); T = len(f); full = lambda a, n: np.concatenate([a[..., :n] * 0, a, a[..., :n] * 0], -1)
    s, _ = swing(f, v.rate, v.hop, full(grain, pad * v.hop)); told = v.told(v.phones(y), f); out = v.say(told, full(noise, pad)[:, :T], who, s); return out[pad * v.hop: -pad * v.hop], f[pad:-pad]


def moments(v, x, who, ear, noise, grain, c=4, H=5, C=16, X=2, W=267, P=48, high=True, fresh=False, again=False, edge=3, past="mirror", level="none", memory=0):
    """c: frames that come out at once; H: frames that are heard after them; C: of the past that the generator is told again; X: over which two chunks pass into each other; W: that are heard; P: for the pitch"""
    b, a = signal.butter(2, 48, "high", fs=16000); y = signal.lfilter(b, a, x).astype(np.float32) if high else x; N = len(x) // HOP16; y = np.concatenate([np.zeros(W * HOP16, np.float32), y, np.zeros((c + H) * HOP16, np.float32)])
    f, sung, at, out, tail, rng = np.zeros(W + N + c + H), np.zeros(W + N + c + H), np.zeros(W + N + c + H + 1), [], None, np.random.default_rng(9); wide = lambda a, n, m: np.concatenate([np.zeros((*a.shape[:-1], n), a.dtype), a, np.zeros((*a.shape[:-1], m), a.dtype)], -1)
    noise, grain = wide(noise, W, c + H), wide(grain, W * v.hop, (c + H) * v.hop)
    loud, kept, age = 0.0, None, 0.0
    def usual(now):  # the mean of all that was heard so far, and later of the last `memory` seconds
        nonlocal kept, age
        w = 1.0 if kept is None else max(c * 0.01 / memory, c * 0.01 / (age + (min(known, W * HOP16) / 16000 if kept is None else 0.0) + c * 0.01)); kept = now.clone() if kept is None else kept + w * (now - kept); age = known / 16000 if age == 0.0 else age + c * 0.01; return kept
    for S in range(W, W + N, c):  # the first frame that comes out now, counted from the beginning of y
        E = S + c + H; piece = y[(E - W) * HOP16: E * HOP16]; known = min(W, E - W) * HOP16
        if past == "mirror" and known < W * HOP16:  # what nobody has heard yet is what is known, there and back again
            back = piece[-known:]; turn = np.concatenate([back, back[::-1]]); need = W * HOP16 - known; piece = np.concatenate([np.tile(turn, need // len(turn) + 1)[-need:], back])
        loud = max(loud * 0.995 ** c, float(np.quantile(np.abs(piece[-P * HOP16:]), 0.999))); g = v.pitch(piece[-P * HOP16:], ear, dict(none=1.0, held=loud, window=None)[level]); f[E - P + edge: E] = g[edge:]; told = v.told(v.phones(piece, usual if memory else None), f[E - W: E])[:, -(C + c + H):]
        now = np.concatenate([sung[S - C: S], f[S: E]]); at[S] = 0.0 if again else at[S]; before, _ = swing(sung[S - C: S], v.rate, v.hop, grain[(S - C) * v.hop: S * v.hop], at[S - C]); after, _ = swing(f[S: E], v.rate, v.hop, grain[S * v.hop: E * v.hop], at[S])
        n = noise[:, S - C: E] if not fresh else rng.standard_normal((rvc.D, C + c + H)).astype(np.float32); o = v.say(told, n, who, np.concatenate([before, after]))[C * v.hop:]
        if tail is not None and X: w = np.sin(0.5 * np.pi * (np.arange(X * v.hop) + 0.5) / (X * v.hop)) ** 2; o[: X * v.hop] = w * o[: X * v.hop] + (1 - w) * tail[: X * v.hop]
        out.append(o[: c * v.hop]); tail = o[c * v.hop:].copy(); sung[S: S + c] = f[S: S + c]; p = at[S]
        for t in range(S, S + c): at[t + 1] = (at[t] + sung[t] * v.hop / v.rate) % 1.0
    return np.concatenate(out)[: N * v.hop], sung[W: W + N]


def look(y, rate):
    """dB of 100 bands every 5 ms"""
    n = 1024 if rate > 30000 else 512; h = rate // 200; w = np.hanning(n); f = np.lib.stride_tricks.sliding_window_view(np.pad(y, n // 2), n)[::h] * w; s = np.abs(np.fft.rfft(f)) ** 2; e = np.geomspace(4, n // 2, 101).round().astype(int); return 10 * np.log10(np.stack([s[:, a: max(a + 1, b)].mean(1) for a, b in zip(e[:-1], e[1:])], 1) + 1e-6)


def apart(a, b, rate):
    """Mean difference in dB where the whole one is less than 50 dB under its loudest."""
    A, B = look(a, rate), look(b, rate); n = min(len(A), len(B)); A, B = A[:n], B[:n]; on = B > B.max() - 50; return float(np.abs(A - B)[on].mean())


def notes(f, g):
    n = min(len(f), len(g)); f, g = f[:n], g[:n]; both = (f > 0) & (g > 0); c = 1200 * np.abs(np.log2(f[both] / g[both])); return float(np.mean((f > 0) != (g > 0)) * 100), float(np.median(c)), float((c > 100).mean() * 100)


def main():
    v, rng = Voice(), np.random.default_rng(0); usual = dict(c=10, H=5, C=8, X=2, W=267, P=48); base = "fcpe"; torch.backends.cudnn.benchmark = True
    data = {}
    for k, (name, who) in SAYS.items():
        x = sound16(name); N = len(x) // HOP16; noise, grain = rng.standard_normal((rvc.D, N)).astype(np.float32), rng.standard_normal(N * v.hop).astype(np.float32); data[k] = (x, who, noise, grain, whole(v, x, who, "rmvpe", noise, grain), whole(v, x, who, "fcpe", noise, grain), whole(v, x, who, "rmvpe", noise[:, ::-1].copy(), grain[::-1].copy())[0])
    say = lambda t, r: print(f"{t:34s}" + "".join(f"{a:7.2f}" for a in r) + f"   {np.mean(r):6.2f}", flush=True)
    print(" " * 34 + "".join(f"{k:>7s}" for k in SAYS) + "     mean   (dB from the whole file, same noise)"); say("whole, another noise", [apart(d[6], d[4][0], v.rate) for d in data.values()]); say("whole, fcpe instead of rmvpe", [apart(d[5][0], d[4][0], v.rate) for d in data.values()])
    def go(title, ear=base, **more):
        r, n = [], []
        for x, who, noise, grain, whole_r, whole_f, _ in data.values(): y, f = moments(v, x, who, ear, noise, grain, **(usual | more)); r.append(apart(y, (whole_r if ear == "rmvpe" else whole_f)[0], v.rate)); n.append(notes(f, (whole_r if ear == "rmvpe" else whole_f)[1]))
        say(title, r); return r, n
    asked = dict(a.split("=") for a in sys.argv[2:]); ear = asked.pop("ear", base); more = {} if sys.argv[1] == "try" else {k: (int(a) if a.lstrip("-").isdigit() else a == "True" if a in ("True", "False") else a) for k, a in asked.items()}
    if sys.argv[1] == "one":
        import soundfile as sf; title = ear + " " + " ".join(f"{k}={a}" for k, a in more.items()); _, n = go(title, ear, **more); print("   voiced wrongly %, cents, jumps %:", " | ".join("%.1f %.1f %.1f" % a for a in n))
    else:
        t = time.time(); go(f"usual, {ear}", ear)  # try H=2,3,8 C=0,4: every one of them alone
        for k, a in asked.items():
            for b in a.split(","): b = int(b) if b.lstrip("-").isdigit() else b == "True" if b in ("True", "False") else b; go(f"{k} = {b}", ear, **{k: b, **({"X": min(usual["X"], b)} if k == "H" else {})})
        print(f"{time.time() - t:.0f} s")


if __name__ == "__main__": main()
