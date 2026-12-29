"""The network of the engine for files, a moment at a time.

Offline it looks at the example and at the whole phrase at once, and works all of it out anew at every step. Most of that is the same again and again. Here every row that is finished (the example, and
what has been said so far) is told the network once, as the example is: its keys and values are kept, and the next rows only look back at them. So a chunk costs what its own rows cost, some 50 of
them, and not the 2000 of the window:

  chunk    rows that are finished in one go (11.6 ms each); they see each other
  ahead    rows after them that are already heard: worked out as well, so that the chunk knows where the sound goes, and thrown away
  past     rows of what has been said that are remembered

The rows before never see the ones after: that is the only thing that is new to the network. ask() is Walker.forward (seedvc.py) with a memory. The keys are remembered before they are turned by their places,
because the places begin anew with every chunk: the example, what is remembered of the past, the chunk. If they went on for ever the voice would be lost within minutes (CaDiS, arXiv 2611.38447)."""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import data, mouth, rmvpe, seedvc
from .measure import mel_bank, to16k

PAST = 172  # rows of what has been said that are remembered: two seconds
MOMENTS = (0, 5, 7, 9, 12)  # of the teacher's twelve steps: where the network that has learnt to work live stops on its way (tools/teach_live.py)


def ask(w, x, known, said, voice, t, free, bright, past):
    """The way for some rows, for several questions at once (B). bright: what they see through the window, worked out already (Walker.window), or None. past: keys (not turned yet) and values of every layer
    of the rows before, or None -> the way, and the keys and values of these rows"""
    n = x.shape[1]; p = past[0][0].shape[2] if past is not None else 0
    with torch.autocast(x.device.type, enabled=False): u = 1000 * t[:, None].float() * w.freqs; u = torch.cat([u.cos(), u.sin()], -1); a = torch.outer(torch.arange(p + n, device=x.device).float(), 10000 ** (-torch.arange(0, 64, 2, device=x.device).float() / 64)); all_ = a.cos(), a.sin(); turn = all_[0][p:], all_[1][p:]
    e = w.time(u.to(w.time[0].weight.dtype))[:, None]; told = torch.cat([known, w.said(said), voice[:, None].expand(-1, n, -1)], -1) * (~free)[:, None, None]; h = w.mix(torch.cat([x, told], -1)); h = h if bright is None else h + bright; kept, new = [], []
    for i, l in enumerate(w.layers):
        if i > seedvc.DEEP // 2: h = l.skip(torch.cat([h, kept.pop()], -1))
        q, k, v = (y.unflatten(2, (l.heads, -1)).transpose(1, 2) for y in l.qkv(l.n1(h, e)).chunk(3, -1)); new.append((k, v))
        if past is not None: k, v = torch.cat([past[i][0], k], 2), torch.cat([past[i][1], v], 2)
        h = h + l.o(F.scaled_dot_product_attention(seedvc.rotate(q, turn), seedvc.rotate(k, all_), v).transpose(1, 2).flatten(2)); y = l.n2(h, e); h = h + l.b(F.silu(l.a(y)) * l.gate(y))
        if i < seedvc.DEEP // 2: kept.append(h)
    return w.out(w.last(h, e)), new


class Memory:
    """Keys and values for one moment t of the way: the example, which stays, and at most `most` rows after it"""
    def __init__(self, new, most): self.first, self.most, self.kv = new[0][0].shape[2], most, new

    def add(self, new):
        out = []
        for (k, v), (a, b) in zip(self.kv, new):
            k, v = torch.cat([k, a], 2), torch.cat([v, b], 2); over = k.shape[2] - self.first - self.most
            if over > 0: k, v = (torch.cat([y[:, :, : self.first], y[:, :, self.first + over:]], 2) for y in (k, v))
            out.append((k, v))
        self.kv = out


@torch.inference_mode()
def heard(self, x44, n, octaves, fine, chunk, ahead, ear=None, seconds=30.0):
    """What the network is told about the rows of every chunk and those ahead of it, when nothing after them has been heard yet: the ear, the pitch and the window only get the sound up to there. n: rows of
    the phrase -> {first row: (what the guide says, (1, rows, 768); what is seen through the window, (1, rows, 768), or None)}"""
    out, x16 = {}, to16k(x44, data.FS).astype(np.float32); per = data.HOP * 16000 / data.FS
    for k in range(0, n, chunk):
        e = min(n, k + chunk + ahead); end = min(len(x16), int(round(e * per))); a = max(0, end - int(seconds * 16000)) // 320 * 320; p = x16[a: end]
        said = self.words(p, ear); f, _ = rmvpe.track(self.notes, p[max(0, len(p) - 160000):]); f = np.pad(f, (max(0, len(p) // 160 + 1 - len(f)), 0)); r0 = max(0, e - 258); r1 = int(np.ceil(a / per))  # the guide reads the last three seconds
        first = min(range(max(r0, r1), max(r0, r1) + min(40, k + 1 - max(r0, r1))), key=lambda r: (r * per - a) / 320 % 1.0)  # a row that begins where a value of the ear does, to a millisecond
        u, v = (first * per - a) / 320, (e * per - a) / 320; s = said[:, int(u): max(int(u) + 1, int(np.ceil(v)))]; g = torch.from_numpy(f[int(2 * int(u)):]).float().cuda()[None]
        told = self.guide(s, g * 2 ** octaves, e - first, fine)[:, k - first:]; b = None
        if self.sees:
            r = max(0, k - 2); v = seedvc.bad(self.mel(torch.from_numpy(np.ascontiguousarray(x44[: e * data.HOP], np.float32)).cuda()[None]).transpose(1, 2))[:, r:e] if self.sees == seedvc.MELS else mouth.view(torch.from_numpy(p).cuda(), max(1, round(len(p) / per)))[None, r - e:]
            with torch.autocast("cuda", torch.float16): b = self.walker.window(v)[:, k - r:]
        out[k] = told, b
    return out


@torch.inference_mode()
def walk(self, said, look, who, push, voice, T, until, seen, chunk, ahead, past=PAST):
    """SeedVC.walk, a chunk at a time. said (1, m + n, 768), look (1, m, 128): the example; T: the moments of the way -> (1, n, 128)"""
    w, m, N = self.walker, look.shape[1], said.shape[1]; dev = look.device; W = voice; voice = 1.0 if torch.is_tensor(W) else voice; B = 3 if voice else 2; free = torch.tensor([False, True, False][:B], device=dev); lean = F.pad(W, (0, 0, m, 0)) if torch.is_tensor(W) else None
    noise = torch.randn(1, N, seedvc.MELS, device=dev); steps = list(zip(T, T[1:])); count = lambda t: 1 if t >= until or t == 0 and "0" in self.through else 2 if t > 0.33 else B
    with torch.autocast("cuda", torch.float16):
        bright = None if seen is None else w.window(seen); none = lambda y: torch.zeros_like(y); opened = lambda t: "2" not in self.through or t <= 0.33 or (seen is not None and seen.shape[2] == seedvc.MELS)
        def tell(x, known, a, b, t, n, kv):
            """The questions about rows a .. b: with everything; with nothing, but for the window ("1"); with the words and without the voice"""
            now = self.moments[(a - m) // chunk * chunk] if self.moments and a >= m else None; S = said[:, a:b] if now is None else now[0][:, : b - a]; V = None if bright is None or not opened(t) else bright[:, a:b] if now is None else now[1][:, : b - a]; see = None if V is None else torch.cat([V, V if "1" in self.through else none(V), V][:n])
            return ask(w, x.expand(n, -1, -1), torch.cat([known, none(known), none(known)][:n]), torch.cat([S, none(S), S][:n]), torch.cat([who, none(who), none(who)][:n]), torch.full((n,), float(t), device=dev), free[:n], see, kv)
        memory = [Memory(tell(torch.zeros_like(look), look, 0, m, t, count(t), None)[1], past) for t, _ in steps]; out = []
        for k in range(m, N, chunk):
            e = min(N, k + chunk + ahead); x = noise[:, k:e].clone(); own = min(chunk, N - k)
            for (t, u), M in zip(steps, memory):
                n = count(t); d, *c = tell(x, torch.zeros_like(x), k, e, t, n, M.kv)[0].float().chunk(n); g = lean[:, k:e] if lean is not None else voice; v = d + (push * (d - c[0]) if c else 0) + (g * (d - c[1]) if len(c) > 1 else 0); x = x + v * float(u - t)
            done = x[:, :own]; out.append(done)
            if e < N or k + chunk < N:
                for (t, _), M in zip(steps, memory): M.add(tell(torch.zeros_like(done), done, k, k + own, t, count(t), M.kv)[1])
    return torch.cat(out, 1)


@torch.inference_mode()
def pupil(self, said, look, who, T, seen, chunk, ahead, past=PAST):
    """The same with a network that has learnt it (tools/teach_live.py): few steps, one question at each, and what is finished is told once, as finished"""
    w, m, N = self.walker, look.shape[1], said.shape[1]; dev = look.device; noise = torch.randn(1, N, seedvc.MELS, device=dev); T = [float(T[i]) for i in MOMENTS]; no = torch.zeros(1, dtype=torch.bool, device=dev); out = []
    with torch.autocast("cuda", torch.float16):
        bright = None if seen is None else w.window(seen)
        def tell(x, known, a, b, t, kv): now = self.moments[(a - m) // chunk * chunk] if self.moments and a >= m else (said[:, a:b], None if bright is None else bright[:, a:b]); return ask(w, x, known, now[0][:, : b - a], who, torch.full((1,), t, device=dev), no, None if now[1] is None else now[1][:, : b - a], kv)
        M = Memory(tell(torch.zeros_like(look), look, 0, m, 1.0, None)[1], past)
        for k in range(m, N, chunk):
            e, own = min(N, k + chunk + ahead), min(chunk, N - k); x = noise[:, k:e].clone()
            for t, u in zip(T, T[1:]): x = x + tell(x, torch.zeros_like(x), k, e, t, M.kv)[0].float() * (u - t)
            done = x[:, :own]; out.append(done)
            if k + chunk < N: M.add(tell(torch.zeros_like(done), done, k, k + own, 1.0, M.kv)[1])
    return torch.cat(out, 1)


# ---- all of it --------------------------------------------------------------------------------------------------------------------

class Tone:
    """The mean colour of what comes out goes to that of the voice's recordings, as seedvc.tone does for files, but on the spectrogram and before it is sung: that costs nothing and comes no later. It knows only
    what has been said so far, and believes it as far as it is enough. The same in Source/Large/NaturalLive.cpp."""
    ENOUGH, LASTS, HZ = 86.0, 2600.0, None  # rows of voice after which it is half believed; how long they count: one second, half a minute

    def __init__(self, look, share, sings):
        w = np.asarray(mel_bank(data.FS, 2048, seedvc.MELS), float); f = w @ (np.arange(1025) * data.FS / 2048) / w.sum(1); self.share, self.sings = share, sings; self.voice, self.sum, self.n, self.last = 10 * np.log10(np.exp(2.0 * look[self.loud(look, np.quantile(self.power(look), 0.95))]).mean(0) + 1e-12), np.zeros(look.shape[1]), 0.0, np.zeros(0)
        self.weight = 1 / (1 + np.exp(-(self.voice - self.voice.max() + 55) / 3)) * (1 / (1 + np.exp(-np.log((700 + f) / 1700) / 0.08)) if sings else 1.0); r = np.arange(-7, 8); k = np.exp(-0.5 * (r / 2.5) ** 2); self.kernel = k / k.sum()

    power = staticmethod(lambda look: np.exp(2.0 * look.astype(np.float64)).sum(1))

    def loud(self, look, top): return self.power(look) > top * 10 ** -2.5

    def hear(self, done):
        """done: rows as the network has made them"""
        self.last = np.r_[self.last, self.power(done)][-860:]; on = self.loud(done, np.quantile(self.last, 0.95)); keep = np.exp(-len(done) / self.LASTS); self.sum = self.sum * keep + np.exp(2.0 * done[on].astype(np.float64)).sum(0); self.n = self.n * keep + on.sum()

    def gain(self):
        """For every band, to be added to the logarithms"""
        if self.n < 1: return np.zeros(len(self.voice), np.float32)
        own = 10 * np.log10(self.sum / self.n + 1e-12); apart = self.voice - own; e = 10 ** (own / 10); level = (e * apart).sum() / e.sum(); smooth = lambda v: np.convolve(np.pad(v, 7, "edge"), self.kernel, "valid"); w = self.weight
        return (np.clip(self.share * self.n / (self.n + self.ENOUGH) * smooth(w * (apart - level)) / (smooth(w) + 0.055) * w, -6, 6) * np.log(10) / 20).astype(np.float32)


class Notes:
    """The pitch as a live engine knows it. RMVPE hears only the last 0.95 s, which is as good as more (tools/live_pitch_short.py); what it has said about moments further back is kept, and what it said about the
    last ones, without a future, is said again. The same in Source/Large/NaturalLive.cpp."""
    LONG, EDGE, KEPT = 96, 16, 320  # frames of 10 ms: that it hears; at the beginning of them, where it knows too little of what was; that are remembered

    def __init__(self, sings): self.sings, self.at, self.f, self.sure = sings, 0, np.zeros(0), np.zeros(0)

    @classmethod
    def window(cls, x16, total=None):
        """x16: all of the sound so far, or its end (total: samples of all of it) -> the piece that RMVPE hears, filled up with silence, and the number of its first frame"""
        total = len(x16) if total is None else total; n = (cls.LONG - 1) * 160; first = -(-max(0, total - n) // 160); p = np.zeros(n, np.float32); y = x16[len(x16) - (total - 160 * first):]; p[: len(y)] = y; return p, first

    def take(self, first, f, sure, frames):
        """What it has said about the frames from number `first` on, of which there are so many"""
        f, sure = f[:frames], sure[:frames]; end = self.at + len(self.f); a = first if end == 0 else min(max(first + self.EDGE, self.at), end); self.f = np.r_[self.f[: a - self.at], f[a - first:]]; self.sure = np.r_[self.sure[: a - self.at], sure[a - first:]]
        if (over := len(self.f) - self.KEPT) > 0: self.f, self.sure, self.at = self.f[over:], self.sure[over:], self.at + over

    def rows(self, r, x16, total):
        """Hz at the rows r of the spectrogram (0: nobody sings; before the beginning too). x16: the end of the sound so far, at least as much as is remembered here; in songs a pitch counts only where it is certain"""
        f = self.f
        if self.sings: s = np.zeros(len(f) * 160, np.float32); y = x16[len(x16) - min(len(x16), total - 160 * self.at):]; s[: min(len(y), len(s))] = y[: len(s)]; f = rmvpe.bridged(rmvpe.sung(f, self.sure), s)
        t = np.clip((r + 0.5) * data.HOP / data.FS * 100 - self.at, 0, len(f) - 1.001); i = t.astype(int); u = t - i; a, b = f[i], f[i + 1]; return np.where(r < 0, 0.0, np.where((a > 1) & (b > 1), np.exp(np.log(np.maximum(a, 1)) * (1 - u) + np.log(np.maximum(b, 1)) * u), np.where(u < 0.5, a, b)))


def guided(g, said, f):
    """Guide.forward for words that lie over the rows already: said (B, R, 768), f (B, R) Hz"""
    q = ((1127 * torch.log(1 + f.float() / 700) - g.LOW) * 254 / (g.HIGH - g.LOW) + 1).clamp(1, 254.999); j = q.floor().long(); v = (q - j)[..., None]; note = torch.where((f > 1)[..., None], g.notes(j) * (1 - v) + g.notes(j + 1) * v, g.notes.weight[1]); return g.net((g.into(said) + note).transpose(1, 2)).transpose(1, 2)


class Stream:
    """The live engine as a whole: chunk + ahead rows of sound go in, chunk rows of another voice come out, and nothing else is known of what comes. The same in Source/Large/NaturalLive.cpp.

    voice: seconds of the voice at 44.1 kHz; who: the 192 numbers that say who it is; octaves: from the performer to the voice. ear: another ear than the published one, which hears the last half minute anew for
    every chunk; quick: one that has learnt to hear a moment at a time (Hearer), in its place."""
    EVENS = 12 * data.FS  # samples over which the loud moments of the performer are found: the networks have learnt from recordings with these at -20 dBFS
    READS, SEES, SINGS, BLENDS, MINDS = 258, 860, 14, 1, 3.0  # rows that the guide reads, that tell the window what is usual, that the vocoder is given of the past, over which two chunks pass into each other; seconds of loudness

    def __init__(self, S, voice, who, octaves, chunk, ahead, ear=None, past=PAST, ms=80.0, seed=0, quick=None, colour=0.0, sings=False):
        self.S, self.w, self.C, self.A, self.ear, self.octaves, self.ms, self.past, self.seed, self.quick, self.sings = S, S.walker, chunk, ahead, ear, octaves, ms, past, seed, quick, sings; b = S.hear(voice); m = b["look"].shape[1]; self.who = who; self.room = seedvc.quiet(voice)
        said = b["said"] if ear is None else S.words(b["x16"], ear); told = S.guide(said, b["f0"], m, 0.0); seen = None if not S.sees else torch.zeros(1, m, S.sees, device="cuda") if S.sees == seedvc.MELS else b["seen"][:, :m]
        with torch.autocast("cuda", torch.float16): self.first = self.ask(torch.zeros_like(b["look"]), b["look"], told, None if seen is None else self.w.window(seen), 1.0, None)[1]
        self.T = [float(v) for v in np.r_[0, .0048, .0192, .0431, .0761, np.linspace(.11, 1, 8)][list(MOMENTS)]]; self.tone = Tone(b["look"][0].float().cpu().numpy(), colour, sings) if colour else None; self.restart()
        if self.tone:  # what the network does to the colour is told by the voice itself, said anew by it: so the first word has the right one
            n = int(3.4 * data.FS / data.HOP) // chunk; x = np.resize(voice, (n * chunk + chunk + ahead) * data.HOP); self.octaves = 0.0; [self.next(x[k * chunk * data.HOP: (k * chunk + chunk + ahead) * data.HOP]) for k in range(n)]; self.octaves = octaves; self.restart()

    def restart(self):
        """What comes now has nothing to do with what was"""
        chunk, ahead, quick = self.C, self.A, self.quick; self.memory = Memory(self.first, self.past); self.dice = np.random.default_rng(self.seed); self.noise = np.zeros((0, seedvc.MELS), np.float32)
        self.x, self.at, self.k, self.mel, self.tail, self.raw = np.zeros(0, np.float32), 0, 0, torch.zeros(1, 0, seedvc.MELS, device="cuda"), None, np.zeros(0, np.float32)
        self.hearer = None if quick is None else Hearer(quick, chunk * VALUES // ROWS, int((ahead * data.HOP - 160) * 16000 / SLOWED) // 320); self.known, self.loud, self.notes = torch.zeros(0, 768, device="cuda"), [], Notes(self.sings); assert quick is None or chunk % ROWS == 0

    def ask(self, x, known, said, bright, t, kv): return ask(self.w, x, known, said, self.who, torch.full((1,), t, device="cuda"), torch.zeros(1, dtype=torch.bool, device="cuda"), bright, kv)

    def heard(self, end):
        """What the network is told about the rows up to `end` -> (1, chunk + ahead, 768) twice: what the guide says, what is seen"""
        S, n = self.S, self.C + self.A; was = seedvc.loudness(self.x[-self.EVENS:]); gain = 10 ** (min(40.0, -20.0 - was) / 20) if was > -75 else 1.0; x16 = to16k(self.x, data.FS).astype(np.float32) * np.float32(gain); total = len(x16) + self.at * 160 // 441; b = None
        r = np.arange(end - self.READS, end); R = torch.from_numpy(np.maximum(r, 0)).cuda().double()
        if self.hearer: said = self.hear(R)
        else: p = x16[max(0, len(x16) - 480000) // 320 * 320:]; t0 = (total - len(p)) / 16000; said = S.words(p, self.ear)[0]; said = said[(((R * data.HOP / data.FS) - t0) * 50 + 0.5).long().clamp(0, len(said) - 1)]
        q, first = Notes.window(x16, total); self.notes.take(first, *rmvpe.track(S.notes, q), min(Notes.LONG, (total - 160 * first) // 160 + 1)); told = guided(S.guide, said[None], torch.from_numpy(self.notes.rows(r, x16, total) * 2 ** self.octaves).cuda()[None])[:, -n:]
        if S.sees:
            first = max(0, end - (n + 2 if S.sees == seedvc.MELS else self.SEES)); a = first * data.HOP - self.at
            if S.sees == seedvc.MELS: v = seedvc.bad(S.mel(torch.from_numpy(np.ascontiguousarray(self.x[max(0, a - 2048):] * gain, np.float32)).cuda()[None]).transpose(1, 2))[:, -(end - first):]
            else: v = mouth.view(torch.from_numpy(x16[max(0, round(a * 16000 / data.FS)):]).cuda(), end - first)[None]
            b = self.w.window(v[:, -(n + 2):])[:, -n:]
        return told, b

    def hear(self, r):
        """The words at the rows r, by the ear that hears a moment at a time"""
        H = self.hearer; V, n = self.k * VALUES // ROWS, H.c + H.a; size = ROWS * data.HOP; s = -(-max(self.at, (self.k - 3 * ROWS) * data.HOP) // size) * size; v = s // size * VALUES; y = torch.from_numpy(to16k(self.x[s - self.at:], SLOWED).astype(np.float32)).cuda()
        y = F.pad(y[: (V + n - v) * 320], (200, 200)); at = 2 * (V - v) + torch.arange(-2, 2 * n + 1, device="cuda"); assert len(y) == (V + n - v) * 320 + 400
        with torch.autocast("cuda", enabled=False): bank, window = (b.cuda() for b in H.ear.fixed); m = torch.log10((torch.view_as_real(torch.fft.rfft(y.unfold(0, 400, 160)[at.clamp(min=0)] * window)).square().sum(-1) @ bank.T).clamp(min=1e-10))
        self.loud = [q for q in self.loud if q[0] > V - LAST] + [(V, float(m[at >= 0].max()))]; top = max(QUIET, max(q[1] for q in self.loud)); m = torch.where((at < 0)[:, None], 0.0, (m.clamp(min=top - 8) + 4) / 4)
        h = H.next(m.T).float(); first = V - len(self.known); all_ = torch.cat([self.known, h]); self.known = torch.cat([self.known, h[: H.c]])[-400:]; return all_[(r * VALUES / ROWS + 0.5).long().clamp(first, V + n - 1) - first]

    @torch.inference_mode()
    def next(self, x):
        """(chunk + ahead) * 512 samples, the first of them the first that comes out -> chunk * 512 samples"""
        C, A, H = self.C, self.A, data.HOP; self.x = np.concatenate([self.x, x if self.k == 0 else x[A * H:]]).astype(np.float32); over = max(0, len(self.x) - 31 * data.FS) // 882 * 882; self.x, self.at = self.x[over:], self.at + over; end = self.k + C + A
        self.noise = np.concatenate([self.noise, self.dice.standard_normal((C + A - len(self.noise), seedvc.MELS)).astype(np.float32)]); z = torch.from_numpy(self.noise).cuda()[None]; self.noise = self.noise[C:]
        with torch.autocast("cuda", torch.float16):
            told, bright = self.heard(end); y = z.clone()
            for t, u in zip(self.T, self.T[1:]): y = y + self.ask(y, torch.zeros_like(y), told, bright, t, self.memory.kv)[0].float() * (u - t)
            done = y[:, :C]; self.memory.add(self.ask(torch.zeros_like(done), done, told[:, :C], None if bright is None else bright[:, :C], 1.0, self.memory.kv)[1])
        if self.tone: self.tone.hear(done[0].cpu().numpy()); y = y + torch.from_numpy(self.tone.gain()).cuda(); done = y[:, :C]  # what is sung; the network remembers what it has said
        look = torch.cat([self.mel, y[:, : C + max(self.BLENDS, min(A, 8))]], 1); s = self.S.sound(look)[self.mel.shape[1] * H:]; self.mel = torch.cat([self.mel, done], 1)[:, -self.SINGS:]; out, b = s[: C * H].copy(), self.BLENDS * H
        if self.tail is not None: w = np.sin(np.linspace(0, np.pi / 2, b)) ** 2; out[:b] = self.tail * (1 - w) + out[:b] * w
        self.tail = s[C * H: C * H + b].copy(); self.k += C; return self.after(out)

    def after(self, y):
        """The performer's loudness, slowly followed, and his silences: seen over the last seconds"""
        n = int(self.MINDS * data.FS); self.raw = np.concatenate([self.raw, y])[-n:]; e = self.k * data.HOP - self.at; a = self.x[max(0, e - len(self.raw)): e]; r = self.raw[-len(a):]
        if len(a) < 4096: return y
        la, ly = seedvc.level(a), seedvc.level(r); there = lambda l: 1 / (1 + np.exp(-(l - np.quantile(l, 0.95) + 35) / 3)); w = there(la) * there(ly); d = la - ly; middle = np.sum(w * d) / (w.sum() + 1e-6); s = self.ms / 1000 * data.FS / 256; t = np.arange(-int(4 * s) - 1, int(4 * s) + 2); k = np.exp(-0.5 * (t / s) ** 2); k /= k.sum(); smooth = lambda v: np.convolve(v, k, "full")[len(t) // 2: len(t) // 2 + len(v)]
        g = np.clip(smooth(w * (d - middle)) / (smooth(w) + 0.05), -9, 9) + middle; z = r * 10 ** (np.interp(np.arange(len(r)), np.arange(len(g)) * 256 + 128, g) / 20); z = seedvc.clicks(a, seedvc.hush(a, z.astype(np.float32), self.room)); return z[-len(y):].astype(np.float32)

    def all(self, x):
        """A whole performance, as a host would send it"""
        C, H, n = self.C, data.HOP, self.C + self.A; count = -(-len(x) // (C * H)); x = np.pad(x, (0, (count * C + n) * H - len(x))); return np.concatenate([self.next(x[k * C * H: (k * C + n) * H]) for k in range(count)])


# ---- an ear that hears a moment at a time ----------------------------------------------------------------------------------------

LAST, AGO, QUIET = 1500, 500, -4.0  # places that Whisper knows (they come round again); values of the past that are remembered: ten seconds; what is taken for the loudest moment as long as nothing louder has been heard
ROWS, VALUES = 12, 7  # so many rows of the spectrogram have so many values of the ear: 139.3 and 140 ms. It is given the sound a two-hundredth slower than it was, so that the two go together for ever
SLOWED = ROWS * data.HOP * 16000 / (VALUES * 320)  # Hz, 43,886: what stands for 44,100 when a sound is brought to its 16,000


def pieces(ear, x, chunk, ahead):
    """What the ear is shown at every step, for a sound at 16 kHz (B, samples): frames of 10 ms, 80 bands, held against the loudest moment so far, from two frames before a chunk of so many values of 20 ms
    to the end of what is heard at that time, `ahead` values after the chunk. There the sound ends, and with it the last two frames. -> (B, steps, 80, 2 (chunk + ahead) + 3)"""
    with torch.autocast(x.device.type, enabled=False):
        x = x.float(); bank, window = (v.to(x.device) for v in ear.fixed); B, n = x.shape; steps = (n // 320 - ahead) // chunk; ends = (torch.arange(1, steps + 1, device=x.device) * chunk + ahead) * 2; F_ = int(ends[-1]) + 1
        power = lambda y: torch.log10((torch.view_as_real(torch.fft.rfft(y * window)).square().sum(-1) @ bank.T).clamp(min=1e-10)); y = F.pad(x, (200, 200)); whole = power(y.unfold(1, 400, 160)[:, :F_])  # (B, frames, 80), centred at 0, 160, ..
        cut = torch.stack([y.unfold(1, 400, 160)[:, ends - 1] * (torch.arange(400, device=x.device) < 360), y.unfold(1, 400, 160)[:, ends] * (torch.arange(400, device=x.device) < 200)], 2); cut = power(cut)  # (B, steps, 2, 80)
        top = torch.maximum(whole.amax(2).cummax(1).values[:, ends - 2], cut.amax((2, 3))).clamp(min=QUIET)[..., None, None]; at = ends[:, None] + torch.arange(-2 * (chunk + ahead) - 2, 1, device=x.device); m = whole[:, at.clamp(min=0)]; m = torch.cat([m[:, :, :-2], cut], 2)
        return torch.where((at < 0)[None, ..., None], 0.0, (torch.maximum(m, top - 8) + 4) / 4).transpose(2, 3)


def begun(ear, m):
    """The two convolutions, without the zeros that Whisper puts round a half minute: (.., 80, 2 n + 3) -> (.., n, 768)"""
    s = m.shape[:-2]; h = F.gelu(F.conv1d(m.flatten(0, -3).to(ear.c1.weight.dtype), ear.c1.weight, ear.c1.bias)); return F.gelu(F.conv1d(h, ear.c2.weight, ear.c2.bias, stride=2)).transpose(1, 2).unflatten(0, s)


def hearing(ear, x, chunk, ahead, offset=0, light=0):
    """What the encoder of Whisper small (or one that has learnt this) says of a sound at 16 kHz (B, samples) of at most half a minute when it hears it in chunks of so many values of 20 ms, sees `ahead`
    values beyond each and remembers AGO values of the past. All chunks at once, as in the lessons: the values ahead of a chunk are worked out for it alone, in copies that nobody else may look at (after
    Emformer, Shi et al. 2021). offset: at which place it begins; light: so many layers are worked out again on the way back, in lessons, instead of being remembered. -> what it says of the chunks (B, steps * chunk, 768), and of what lies ahead of each (B, steps, ahead, 768). Hearer does it one by one."""
    h = begun(ear, pieces(ear, x, chunk, ahead)); B, S, n, D = h.shape; dev = h.device; T = S * chunk; at = torch.arange(S, device=dev)[:, None] * chunk + torch.arange(n, device=dev); h = h + ear.where.weight[(at + offset) % LAST]; mine, then = at[:, :chunk].flatten(), at[:, chunk:].flatten()
    x = torch.cat([h[:, :, :chunk].flatten(1, 2), h[:, :, chunk:].flatten(1, 2)], 1); q = torch.cat([torch.arange(S, device=dev).repeat_interleave(chunk), torch.arange(S, device=dev).repeat_interleave(ahead)]); c = torch.arange(len(q), device=dev) >= T; at = torch.cat([mine, then])
    see = (~c[None]) & (q[None] <= q[:, None]) & (at[None] >= (q * chunk)[:, None] - AGO) | c[None] & (q[None] == q[:, None])
    def layer(x, l): a = l.own; y = l.n1(x); cut = lambda v: v.unflatten(2, (a.heads, -1)).transpose(1, 2); x = x + a.o(F.scaled_dot_product_attention(cut(a.q(y)), cut(a.k(y)), cut(a.v(y)), attn_mask=see).transpose(1, 2).flatten(2)); return x + l.b(F.gelu(l.a(l.n2(x))))
    for i, l in enumerate(ear.layers): x = checkpoint(layer, x, l, use_reentrant=False) if i < light and torch.is_grad_enabled() else layer(x, l)
    x = ear.end(x); return x[:, :T], x[:, T:].unflatten(1, (S, ahead))


@torch.inference_mode()
def told(S, source, octaves, sings, chunk, ahead, quick):
    """What a live engine tells the network about every chunk of a performance (Stream.heard), all chunks at once: for lessons. source: 44.1 kHz, evened; quick: the ear that hears a moment at a time. Everything
    is heard with no more of the future than there is live, mistakes and all. -> (chunks, chunk + ahead, 768)"""
    H, n, c = data.HOP, chunk + ahead, chunk * VALUES // ROWS; a = int((ahead * H - 160) * 16000 / SLOWED) // 320; J = -(-(len(source) // H) // chunk); x = np.pad(source, (0, (J * chunk + n) * H - len(source))).astype(np.float32)
    y = torch.from_numpy(to16k(x, SLOWED).astype(np.float32)[: (J * c + a) * 320]).cuda(); r = np.arange(J)[:, None] * chunk + n + np.arange(-Stream.READS, 0)
    with torch.autocast("cuda", torch.float16): done, late = hearing(quick, y[None], c, a)
    i = torch.from_numpy((np.maximum(r, 0) * 2 * VALUES + ROWS) // (2 * ROWS)).cuda(); j = torch.arange(J, device="cuda")[:, None]; i = torch.minimum(i, j * c + c + a - 1); new = i >= (j + 1) * c; said = torch.where(new[..., None], late[0][j, (i - (j + 1) * c).clamp(min=0)], done[0][i.clamp(max=J * c - 1)]).float()
    x16 = to16k(x, data.FS).astype(np.float32); ends = [((k * chunk + n) * H * 160) // 441 for k in range(J)]; Q = [Notes.window(x16[:e]) for e in ends]; loud = [seedvc.loudness(x[max(0, (k * chunk + n) * H - Stream.EVENS): (k * chunk + n) * H]) for k in range(J)]  # evened as far as one can by then
    s = rmvpe.spectrogram(torch.from_numpy(np.stack([q * np.float32(10 ** (min(40.0, -20.0 - w) / 20) if w > -75 else 1.0) for (q, _), w in zip(Q, loud)])).cuda())
    with torch.autocast("cuda", torch.float16): p = S.notes(s).float().cpu().numpy()
    N, f = Notes(sings), []
    for k, (e, (_, first)) in enumerate(zip(ends, Q)): N.take(first, *rmvpe.pitch(p[k]), min(Notes.LONG, (e - 160 * first) // 160 + 1)); f.append(N.rows(r[k], x16[:e], e))
    with torch.autocast("cuda", torch.float16): return guided(S.guide, said, torch.from_numpy(np.stack(f) * 2 ** octaves).cuda())[:, -n:].float()


class Hearer:
    """The same ear at work: a chunk after the other, what is finished remembered as keys and values."""
    def __init__(self, ear, chunk, ahead): self.ear, self.c, self.a, self.at, self.kv = ear, chunk, ahead, 0, [None] * len(ear.layers)

    @torch.no_grad()
    def next(self, m):
        """m: (80, 2 (chunk + ahead) + 3), as pieces() makes them -> (chunk + ahead, 768)"""
        n = self.c + self.a; x = begun(self.ear, m[None])[0] + self.ear.where.weight[torch.arange(self.at, self.at + n, device=m.device) % LAST]; self.at += self.c
        for i, l in enumerate(self.ear.layers):
            a = l.own; y = l.n1(x); cut = lambda v: v.unflatten(1, (a.heads, -1)).transpose(0, 1); k, v = cut(a.k(y)), cut(a.v(y)); K, V = (k, v) if self.kv[i] is None else (torch.cat([p, q], 1) for p, q in zip(self.kv[i], (k, v)))
            x = x + a.o(F.scaled_dot_product_attention(cut(a.q(y)), K, V).transpose(0, 1).flatten(1)); x = x + l.b(F.gelu(l.a(l.n2(x)))); keep = K.shape[1] - self.a; self.kv[i] = tuple(p[:, max(0, keep - AGO): keep] for p in (K, V))
        return self.ear.end(x)
