"""The ear of the restoration that is told what is said. A ruined recording hides sounds that nobody can hear any more; whoever knows the sentence hears them all the same. So the ear that has learnt to
hear through damage (tools/heal_words.py) is given the text too, letter by letter: what Whisper large has written down (scribe.py), or what the user has corrected. It answers what the published
Whisper small would hear in the good recording.

  letters   small letters of the Latin scripts, marks of a pause, the gaps between words. Each has a time (from the word it is in), the time that one letter takes there, and how sure somebody is
            of its word; a word that the user has written is certain
  looks     at every one of its twelve layers the ear looks at the letters near in time, and at "nothing": six heads, from 40 ms to a second wide, wider where letters are long (songs). Which of these
            letters counts is learnt. The last layer of a look starts at zero: the ear begins as the one that it was
  no text   everybody looks at "nothing": the same network is the ear without a text

Fixed sizes everywhere (LETTERS), because graphics cards work out a graph of fixed size in one go."""
import hashlib
import json
import math
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from . import data, scribe, whisper

WIDE, HEADS, LETTERS, SIDE = 384, 6, 640, 768
NEAR = (0.04, 0.08, 0.15, 0.3, 0.6, 1.0)  # seconds: how far each head looks, and so many lengths of the letter besides
ALPHABET = " abcdefghijklmnopqrstuvwxyz'àáâãäåæçèéêëìíîïðñòóôõöøùúûüýþÿœßāăąćčďđēęěğīıłńňőřśşšţťūůűźżžșț.,;:!?-…"  # 0: nothing, 1: a letter of another script, then these
CODE = {c: i + 2 for i, c in enumerate(ALPHABET)}; CODE |= {"’": CODE["'"], "‘": CODE["'"], "–": CODE["-"], "—": CODE["-"], "¿": CODE["?"], "¡": CODE["!"]}
PAUSES = set(".,;:!?-…")


def spelt(text):
    """A word as codes; its marks of a pause stay, at its end"""
    out = []
    for c in unicodedata.normalize("NFC", text.lower()):
        if c in CODE: out.append(CODE[c])
        elif c.isalpha(): out.append(1)
    return out


def loudness(x16):
    """dB, every 20 ms, over five of them"""
    n = max(1, len(x16) // 320); e = np.square(np.asarray(np.resize(x16, n * 320) if len(x16) < 320 else x16[: n * 320], np.float64).reshape(n, 320)).mean(1); return 10 * np.log10(np.convolve(np.pad(e, 2, "edge"), np.ones(5) / 5, "valid") + 1e-10)


def letters(words, x16, sure=None):
    """Words of a window with their times in it (scribe.Word), and the window itself -> codes, times (s), the time that a letter takes (s), and how sure: LETTERS each. A word lasts until the next one
    begins, pause and all, and now and then the first sound of the next one is in it too; its letters lie on the longest stretch that sounds (less than 25 dB under its loudest moment and 3 dB over the
    noise of the recording), closures of up to a fifth of a second in it.
    sure: a number for all words instead of their own (1: the user has written them; the scribe is never surer than 0.999)."""
    e = loudness(x16); floor = np.quantile(e, 0.1) + 3; code, when, last, how = (np.zeros(LETTERS, d) for d in (np.int64, np.float32, np.float32, np.float32)); k = 0
    for w in words:
        s = spelt(w.text)
        if not s or k + len(s) + 1 > LETTERS: continue
        a, b = int(w.start * 50), max(int(w.start * 50) + 1, int(math.ceil(w.end * 50))); p = e[min(a, len(e) - 1): b]; on = np.flatnonzero(p > max(p.max() - 25, min(floor, p.max() - 1))); gap = np.flatnonzero(np.diff(on) > 10); u, v = np.r_[on[0], on[gap + 1]], np.r_[on[gap], on[-1]]; j = int(np.argmax(v - u)); a, b = (a + u[j]) / 50, (a + v[j] + 1) / 50; n = sum(c < 2 or ALPHABET[c - 2] not in PAUSES for c in s) or 1; d = (b - a) / n
        for i, c in enumerate(s + [CODE[" "]]): code[k], when[k], last[k], how[k] = c, a + (min(i, n) + 0.5) * d, d, min(w.sure, 0.999) if sure is None else sure; k += 1
    return code, when, last, how


class Letters(nn.Module):
    """Codes and how sure -> numbers for every letter that know the letters around it"""
    def __init__(self):
        super().__init__(); self.what, self.sure, self.hand = nn.Embedding(len(ALPHABET) + 2, WIDE), nn.Linear(1, WIDE), nn.Parameter(torch.zeros(WIDE)); self.nothing = nn.Parameter(torch.randn(WIDE) * 0.02)
        self.near = nn.ModuleList(nn.Conv1d(WIDE, WIDE, 5, padding=2) for _ in range(3)); self.norms = nn.ModuleList(nn.LayerNorm(WIDE) for _ in range(3)); self.turns = nn.ModuleList(Turn() for _ in range(2)); self.end = nn.LayerNorm(WIDE)
        nn.init.normal_(self.what.weight, std=0.02); nn.init.zeros_(self.sure.weight); nn.init.zeros_(self.sure.bias)

    def forward(self, code, sure):
        """(B, L), (B, L) -> (B, 1 + L, WIDE): the first is nothing"""
        there = (code > 0).to(self.nothing.dtype)[..., None]; s = sure[..., None].to(self.nothing.dtype); x = self.what(code) + self.sure(2 * s - 1) + self.hand * (s > 0.9995).to(s.dtype); x = x * there
        for c, n in zip(self.near, self.norms): x = (x + F.gelu(c(n(x).transpose(1, 2)).transpose(1, 2))) * there
        shut = (1 - there[..., 0]) * -1e4
        for t in self.turns: x = t(x, shut)
        return torch.cat([self.nothing.expand(len(code), 1, -1), self.end(x)], 1)


class Turn(nn.Module):
    """Letters look at each other; how far apart they are counts (a slope for every head)"""
    def __init__(self):
        super().__init__(); self.n1, self.n2 = nn.LayerNorm(WIDE), nn.LayerNorm(WIDE); self.qkv, self.o, self.a, self.b = nn.Linear(WIDE, 3 * WIDE), nn.Linear(WIDE, WIDE), nn.Linear(WIDE, 4 * WIDE), nn.Linear(4 * WIDE, WIDE); self.slope = nn.Parameter(-torch.logspace(-2.2, 0, HEADS))
        self.register_buffer("steps", torch.arange(LETTERS).float(), persistent=False)

    def forward(self, x, shut):
        i = self.steps[: x.shape[1]].to(x.dtype); q, k, v = (y.unflatten(2, (HEADS, -1)).transpose(1, 2) for y in self.qkv(self.n1(x)).chunk(3, -1)); lean = self.slope.view(1, -1, 1, 1) * (i[:, None] - i[None]).abs() + shut[:, None, None]
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, attn_mask=lean.to(q.dtype)).transpose(1, 2).flatten(2)); return x + self.b(F.gelu(self.a(self.n2(x))))


class Look(nn.Module):
    """The ear looks at the letters near in time"""
    def __init__(self):
        super().__init__(); self.n, self.q, self.k, self.v, self.o = nn.LayerNorm(SIDE), nn.Linear(SIDE, WIDE), nn.Linear(WIDE, WIDE, bias=False), nn.Linear(WIDE, WIDE), nn.Linear(WIDE, SIDE); nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)

    def forward(self, x, text, near):
        """x (B, T, 768), text (B, 1 + L, WIDE), near (B, HEADS, T, 1 + L): how much less a letter counts because it is far in time"""
        cut = lambda y: y.unflatten(2, (HEADS, -1)).transpose(1, 2); q = cut(self.q(self.n(x))); return x + self.o(F.scaled_dot_product_attention(q, cut(self.k(text)), cut(self.v(text)), attn_mask=near.to(q.dtype)).transpose(1, 2).flatten(2))


class Told(nn.Module):
    """Sound at 16 kHz, at most half a minute, and its letters -> what the published ear hears in the good recording, 50 rows a second"""
    light = 8  # so many layers are worked out again on the way back, in lessons, instead of being remembered: they would not fit on a card of 6 GB

    def __init__(self, ear=None):
        super().__init__(); self.ear = ear or whisper.Encoder(); self.text = Letters(); self.looks = nn.ModuleList(Look() for _ in range(whisper.SMALL.up)); self.register_buffer("clock", torch.arange(1500).float() * 0.02, persistent=False); self.register_buffer("wide", torch.tensor(NEAR).view(1, -1, 1, 1), persistent=False)

    @torch.no_grad()
    def near(self, code, when, last):
        """How much less every letter counts at every moment: a Gaussian of the seconds between them. To look at nothing costs nothing"""
        apart = self.clock[None, None, :, None] - when[:, None, None].float(); near = -0.5 * apart.square() / (self.wide.square() + last[:, None, None].float().square()); return F.pad(near.clamp(min=-50) + (code == 0).float()[:, None, None] * -1e4, (1, 0))

    def forward(self, x, code, when, last, sure):
        """x (B, samples) or the spectrogram that the ear makes of them (B, 80, 3000)"""
        e = self.ear; m = e.look(x) if x.dim() == 2 else x; h = F.gelu(e.c2(F.gelu(e.c1(m.to(e.c1.weight.dtype))))).transpose(1, 2) + e.where.weight; text = self.text(code, sure)
        with torch.autocast(h.device.type, enabled=False): near = self.near(code, when, last).to(torch.float16 if h.device.type == "cuda" and torch.is_autocast_enabled() else h.dtype)
        for i, (l, k) in enumerate(zip(e.layers, self.looks)):
            if self.training and i < self.light: h = checkpoint(lambda h, text, l=l, k=k: l(k(h, text, near)), h, text, use_reentrant=False)
            else: h = l(k(h, text, near))
        return e.end(h)


SAID = data.audio.ROOT / "ML/runs/heard/said"


def mark(x16): return hashlib.sha1(np.ascontiguousarray(x16, np.float32).tobytes()).hexdigest()[:20]


def said(x16, kind="heard"):
    """What is said in a recording of an exam (16 kHz), as tools/say_cases.py has kept it. kind: "heard", by Whisper large from this very recording; "right", as somebody would have corrected it"""
    f = SAID / f"{mark(x16)}.json"
    if not f.exists(): raise FileNotFoundError(f"nobody has written down what is said here: python tools/say_cases.py ({f.name})")
    d = json.loads(f.read_text(encoding="utf-8")); return [scribe.Word(w[0], w[1], w[2], w[3], tuple(w[4])) for w in d.get(kind) or d["heard"]], kind if kind in d else "heard"


def load(run, device="cuda"):
    from . import tune
    m = Told(); m.load_state_dict({k: v.float() for k, v in torch.load(tune.RUNS / run / "told.pt", map_location="cpu", weights_only=True).items()}); return m.eval().requires_grad_(False).to(device)


def pack(rows, device="cuda", short=False):
    """Letters of several windows (letters()) as one batch. short: only as many as the longest of them has, which gives the same and costs less"""
    n = max(32, -(-max(int((r[0] > 0).sum()) for r in rows) // 32) * 32) if short else LETTERS; return tuple(torch.from_numpy(np.stack(v)[:, :n]).to(device) for v in zip(*rows))
