"""Writes down what is said in a recording of any length: the words, when each of them is said and how sure it is of them. Whisper large v3 (OpenAI, Apache 2.0 on Hugging Face), the largest of its
family and the last whose weights are open. The restoration reads what it writes (told.py), and who uses the plug-in may correct it. The rules are those that OpenAI publishes with the network;
only the weights are theirs. The same steps in Source/Large/Scribe.cpp.

    python -m zvista.scribe <file.wav> .. [--language it] [--turbo]        (inside ML/; 4 GB on the card)

A recording is cut where it is quiet into windows of at most half a minute. In every window the most likely word piece is taken at every step, with the marks of time that the network has learnt to
put around what it writes: without them it leaves out whole sentences after a pause. Then the whole text is read once more against the sound: ten of its 640 ears look at the place where the
piece is said (Whisper's alignment heads), and the way through these looks that never goes back tells when (words())."""
import json, sys
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from . import whisper
from .vocoder import PRE

LARGE = whisper.Size(PRE / "whisper_large", 1280, 20, 5120, 32, 32, 128, 51866, 50360, 50364)
ROW, LONG = 320, 480000  # samples at 16 kHz in one step of what it hears, and in a window
MOST = 224  # pieces of text in a window


class Word(NamedTuple):
    text: str; start: float; end: float; sure: float; pieces: tuple  # seconds; the probability of its least likely piece


def cuts(x16, most=29.0, least=20.0):
    """Where a long recording is cut: in the quietest tenth of a second between `least` and `most` seconds after the last cut."""
    n = len(x16) // ROW; e = np.square(np.asarray(x16[: n * ROW], np.float64).reshape(n, ROW)).mean(1); e = np.convolve(np.pad(e, 2, "edge"), np.ones(5) / 5, "valid"); at = [0]
    while n - at[-1] > most * 50: a, b = at[-1] + int(least * 50), at[-1] + int(most * 50); at.append(a + int(e[a:b].argmin()))
    return [(a * ROW, b * ROW) for a, b in zip(at, at[1:])] + [(at[-1] * ROW, len(x16))]


def way(cost):
    """The cheapest way through (pieces, moments): every moment belongs to one piece, pieces come one after the other and each has one moment at least -> the first moment of every piece"""
    n, m = cost.shape
    if m < n: return np.minimum(np.arange(n) * max(1, m) // max(1, n), max(0, m - 1))
    best = np.full(m, np.inf); C = np.cumsum(cost, 1); best[:] = C[0]; came = np.zeros((n, m), int)
    for i in range(1, n):
        enter = np.r_[np.inf, best[:-1]] - np.r_[0, C[i, :-1]]; k = np.minimum.accumulate(enter); first = np.maximum.accumulate(np.where(enter <= k, np.arange(m), 0)); best = k + C[i]; came[i] = first
    out = np.zeros(n, int); j = m - 1
    for i in range(n - 1, 0, -1): out[i] = came[i, j]; j = out[i] - 1
    return out


class Speller:
    """A text as the pieces that the network knows (the byte pairs of GPT-2, whose table OpenAI publishes with it): for a text that somebody has corrected"""
    def __init__(self, names, byte, folder=LARGE.folder):
        self.ids = {k: v for k, v in names.items()}; self.char = {v: k for k, v in byte.items()}; lines = (folder / "merges.txt").read_text(encoding="utf-8").splitlines(); self.rank = {tuple(l.split(" ")): i for i, l in enumerate(l for l in lines if l and not l.startswith("#version"))}

    @staticmethod
    def parts(text):
        """A space goes with what follows it; letters, digits and marks stay apart, and so do the English 's, 't, 're, 've, 'm, 'll, 'd"""
        kind = lambda c: "l" if c.isalpha() else "n" if c.isnumeric() else "s" if c.isspace() else "m"; out, i, n = [], 0, len(text)
        while i < n:
            short = next((s for s in ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d") if text.startswith(s, i)), None)
            if short: out.append(short); i += len(short); continue
            j = i + (text[i] == " " and i + 1 < n and kind(text[i + 1]) != "s"); k = kind(text[j]); e = j + 1
            while e < n and kind(text[e]) == k: e += 1
            if k == "s" and e < n and e - i > 1: e -= 1  # the last space goes with the next word
            out.append(text[i:e]); i = e
        return out

    def __call__(self, text):
        out = []
        for p in self.parts(text):
            s = [self.char[b] for b in p.encode("utf-8")]
            while len(s) > 1:
                r = min(((self.rank.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(s, s[1:]))))
                if r[0] == 1 << 30: break
                a, b = s[r[1]], s[r[1] + 1]; new, i = [], 0
                while i < len(s):
                    if i + 1 < len(s) and s[i] == a and s[i + 1] == b: new.append(a + b); i += 2
                    else: new.append(s[i]); i += 1
                s = new
            out += [self.ids[v] for v in s]
        return out


class Scribe:
    def __init__(self, z=LARGE, device="cuda"):
        self.z, self.dev, self.stamps = z, device, True; self.a, self.b = (whisper.load(p, "cpu", z).half().to(device) for p in ("encoder", "decoder")); g = json.loads((z.folder / "generation_config.json").read_text(encoding="utf-8")); names = json.loads((z.folder / "vocab.json").read_text(encoding="utf-8")); self.names = {v: k for k, v in names.items()}
        b = [*range(33, 127), *range(161, 173), *range(174, 256)]; c = b + [256 + i for i in range(256 - len(b))]; b += [i for i in range(256) if i not in b[:188]]; self.byte = {chr(k): v for k, v in zip(c, b)}; self.tongues = {k.strip("<|>"): v for k, v in g["lang_to_id"].items()}
        self.eyes = g["alignment_heads"]; self.START, self.END = 50258, 50257; self.say, self.plain = z.say, z.plain; self.first = z.plain + 1  # the first mark of time, 0.00
        never = torch.zeros(z.pieces, dtype=torch.bool); never[[t for t in g["suppress_tokens"] if t != self.END]] = True; never[self.END + 1: self.first] = True
        for i, s in self.names.items():  # numbers in letters, as they are spoken: "1984" says nothing about sounds. (Not isdigit(): in this alphabet of bytes the raised two is half of an "o" with an accent)
            if any(ch in "0123456789" for ch in s): never[i] = True
        self.spell = Speller(names, self.byte, z.folder if (z.folder / "merges.txt").exists() else LARGE.folder); self.never = never.to(device); self.blank = torch.tensor([220, self.END], device=device)

    def read(self, ids): return bytes(self.byte[c] for i in ids if i < self.END for c in self.names[i]).decode("utf-8", "replace")

    @torch.inference_mode()
    def hear(self, X):
        """Windows at 16 kHz, each of at most half a minute -> (B, 1500, 1280)"""
        return self.a(torch.stack([F.pad(torch.from_numpy(np.ascontiguousarray(x, np.float32)), (0, LONG - len(x))) for x in X]).to(self.dev))

    def _open(self, H):
        """What every layer of the writing half asks of the sound, once for a window"""
        cut = lambda y: y.unflatten(2, (self.z.heads, -1)).transpose(1, 2); return [(cut(l.other.k(H)), cut(l.other.v(H))) for l in self.b.layers]

    def _step(self, ids, at, heard, kept):
        """Pieces ids (B, n) at the places at .. at + n, with what was kept of the ones before -> (B, n, d), and where in the sound the alignment heads look, (B, n, 1500)"""
        cut = lambda y: y.unflatten(2, (self.z.heads, -1)).transpose(1, 2); back = lambda y: y.transpose(1, 2).flatten(2); n = ids.shape[1]; x = self.b.words(ids) + self.b.where.weight[at: at + n]; look = 0
        for i, (l, (k, v), own) in enumerate(zip(self.b.layers, heard, kept)):
            h = l.n1(x); own[0][:, :, at: at + n], own[1][:, :, at: at + n] = cut(l.own.k(h)), cut(l.own.v(h)); x = x + l.own.o(back(F.scaled_dot_product_attention(cut(l.own.q(h)), own[0][:, :, : at + n], own[1][:, :, : at + n], is_causal=n > 1)))
            q = cut(l.other.q(l.n3(x)))
            if mine := [e[1] for e in self.eyes if e[0] == i]: look = look + ((q[:, mine].float() @ k[:, mine].float().transpose(2, 3)) / (self.z.d // self.z.heads) ** 0.5).softmax(-1).sum(1) / len(self.eyes)
            x = x + l.other.o(back(F.scaled_dot_product_attention(q, k, v))); x = x + l.b(F.gelu(l.a(l.n2(x))))
        return self.b.end(x), look

    @torch.inference_mode()
    def tongue(self, H, heard=None):
        """How likely every language is, the logarithm, (B, languages) in the order of self.tongues"""
        heard = heard or self._open(H); x, _ = self._step(torch.full((len(H), 1), self.START, device=self.dev), 0, heard, self._room(len(H), 1)); return (x[:, 0] @ self.b.words.weight[list(self.tongues.values())].T).float().log_softmax(-1)

    def _room(self, B, n): d = self.z.d // self.z.heads; return [torch.zeros(2, B, self.z.heads, n, d, dtype=torch.float16, device=self.dev) for _ in self.b.layers]

    @torch.inference_mode()
    def write(self, H, languages, warm=0.0, seed=0):
        """The text of every window as pieces, without its marks of time; the mean logarithm of their probability; and for words() the probability of every piece and where it was looked for, one row
        more for the end. warm: not always the likeliest piece, for a second try."""
        B, stamps = len(H), self.stamps; heard = self._open(H); head = torch.tensor([[self.START, self.tongues[l], self.say] + ([] if stamps else [self.plain]) for l in languages], device=self.dev); n = head.shape[1]; kept = self._room(B, n + MOST); p, look = (v[:, -1] for v in self._step(head, 0, heard, kept)); looks, chances = [], []
        ids, total, count, done = torch.zeros(B, 0, dtype=torch.long, device=self.dev), torch.zeros(B, device=self.dev), torch.zeros(B, device=self.dev), torch.zeros(B, dtype=torch.bool, device=self.dev); dice = torch.Generator(self.dev).manual_seed(seed); V = torch.arange(self.z.pieces, device=self.dev)
        for step in range(MOST):
            q = (p @ self.b.words.weight.T).float(); q[:, self.never] = -torch.inf
            if step == 0: q[:, self.blank] = -torch.inf
            if not stamps: q[:, self.first:] = -torch.inf
            else:
                mark = lambda k: ids[:, -k] >= self.first if step >= k else torch.full((B,), step < k and k == 2, device=self.dev)
                last, before = mark(1), mark(2); q[last & before, self.first:] = -torch.inf; w = (last & ~before)[:, None] & (V < self.END); q[w] = -torch.inf  # marks come in pairs, but for the one before the end
                if step: seen = torch.where(ids >= self.first, ids, 0).amax(1); low = torch.where(seen > 0, torch.where(last & ~before, seen, seen + 1), 0); q[(V[None] >= self.first) & (V[None] < low[:, None])] = -torch.inf  # and never go back
                else: q[:, : self.first] = -torch.inf; q[:, self.first + 51:] = -torch.inf  # the first one is a mark, within a second
                l = q.log_softmax(-1); sum_ = l[:, self.first:].logsumexp(-1) > l[:, : self.first].amax(-1); q[sum_[:, None] & (V < self.first)] = -torch.inf
            l = q.log_softmax(-1); looks.append(look); new = torch.multinomial((l / warm).softmax(-1), 1, generator=dice)[:, 0] if warm else l.argmax(-1); new = torch.where(done, self.END, new); chance = l.gather(1, new[:, None])[:, 0]; chances.append(chance); total += torch.where(done, 0, chance); count += ~done; done = done | (new == self.END); ids = torch.cat([ids, new[:, None]], 1)
            if done.all(): break
            p, look = (v[:, 0] for v in self._step(new[:, None], n + step, heard, kept))
        ids, looks, chances, out = ids.cpu(), torch.stack(looks, 1).cpu().numpy(), torch.stack(chances, 1).exp().cpu().numpy(), []
        for row, w, c in zip(ids, looks, chances): on = [k for k, i in enumerate(row) if i < self.END]; end = min([k for k, i in enumerate(row) if i == self.END] or [len(row) - 1]); out.append(([int(row[k]) for k in on], c[on], w[on + [end]]))
        return [o[0] for o in out], (total / count).cpu().tolist(), [o[1:] for o in out]

    @torch.inference_mode()
    def check(self, H, languages, texts):
        """A text that somebody has corrected, read against the sound: for every window the probability of each of its pieces, and where in the sound it is looked for, one row more for the end"""
        head = [[self.START, self.tongues[l], self.say, self.plain] for l in languages]; n, N = 4, max(map(len, texts)); ids = torch.tensor([h + list(t) + [self.END] * (N + 1 - len(t)) for h, t in zip(head, texts)], device=self.dev); x, look = self._step(ids, 0, self._open(H), self._room(len(H), n + N + 1))
        p = (x[:, n - 1: -1] @ self.b.words.weight.T).float(); p[..., self.END + 1:] = -torch.inf; p = p.log_softmax(-1).gather(2, ids[:, n:, None])[..., 0].exp(); return [(p[i, : len(t)].cpu().numpy(), look[i, n - 1: n + len(t)].cpu().numpy()) for i, t in enumerate(texts)]

    def words(self, ids, sure, look, seconds):
        """Pieces, their probability and their looks -> words with their times. Each look is held against the mean of all pieces at that moment, so that a place where everybody looks (a noise, the end)
        tells nothing; the row before the first piece is the silence before it, the last row what comes after the last one."""
        if not len(ids): return []
        m = max(1, min(1500, int(np.ceil(seconds * 50)))); w = look[:, :m] / (look[:, :m].sum(1, keepdims=True) + 1e-9); w = (w - w.mean(0)) / (w.std(0) + 1e-9); first, groups = way(-w), []
        for k, i in enumerate(ids):  # a word begins with a space; where a language has none, with every whole letter
            if groups and (not self.whole(g := [ids[j] for j in groups[-1]]) or g == [220] or not self.names[i].startswith("Ġ") and not self.apart(i)): groups[-1].append(k)
            else: groups.append([k])
        return [Word(t, float(first[g[0]]) / 50, float(first[g[-1] + 1]) / 50, float(min(sure[k] for k in g)), tuple(ids[k] for k in g)) for g in groups if (t := self.read([ids[k] for k in g]).strip())]

    def apart(self, i):
        """The first byte of a letter that is a word or a syllable by itself: Chinese, Japanese, Korean, Thai"""
        return self.byte[self.names[i][0]] >= 0xE0 and not self.names[i].startswith("â")

    def whole(self, ids):
        """These pieces are whole letters (a letter of other scripts may be cut into two pieces)"""
        try: bytes(self.byte[c] for i in ids for c in self.names[i]).decode("utf-8"); return True
        except UnicodeDecodeError: return False

    def lost(self, ids, p):
        """It has lost its way: says the same thing again and again (of its runs of four pieces fewer than 42 of a hundred are different), or does not believe a word of it"""
        n = len(ids) - 3; return p < -1.0 or n >= 9 and len({tuple(ids[k: k + 4]) for k in range(n)}) < 0.42 * n

    @staticmethod
    def once(ids):
        """How many pieces there are before it says for the second time what it has said before (four pieces in a row)"""
        seen = set()
        for k in range(len(ids) - 3):
            if tuple(ids[k: k + 4]) in seen: return k
            seen.add(tuple(ids[k: k + 4]))
        return len(ids)

    def many(self, X, languages=None, batch=4):
        """Windows -> for each (language, words, mean logarithm of the probability)"""
        out = []
        for k in range(0, len(X), batch):
            H = self.hear(X[k: k + batch]); names = list(self.tongues); L = [names[int(i)] for i in self.tongue(H).argmax(1)] if languages is None else [languages] * len(H) if isinstance(languages, str) else languages[k: k + batch]; T, P, C = self.write(H, L)
            for i in range(len(T)):
                for warm in (0.2, 0.4, 0.6):  # as OpenAI does
                    if not self.lost(T[i], P[i]): break
                    t, p, c = self.write(H[i: i + 1], L[i: i + 1], warm=warm)
                    if not self.lost(t[0], p[0]) or self.once(t[0]) > self.once(T[i]): T[i], P[i], C[i] = t[0], p[0], c[0]
                if self.lost(T[i], 0.0) and (k := self.once(T[i])) < len(T[i]): T[i], C[i] = T[i][:k], (C[i][0][:k], np.concatenate([C[i][1][:k], C[i][1][-1:]]))  # nothing has helped: what it says again and again is not in the sound
            out += [(L[i], self.words(T[i], *C[i], len(X[k + i]) / 16000), P[i]) for i in range(len(T))]
        return out

    def __call__(self, x16, language=None, batch=4):
        """A recording of any length at 16 kHz -> its language and its words"""
        C = cuts(x16); X = [x16[a:b] for a, b in C]
        if language is None:
            votes = 0
            for k in range(0, len(X), batch): votes = votes + self.tongue(self.hear(X[k: k + batch])).sum(0)
            language = list(self.tongues)[int(votes.argmax())]
        return language, [Word(w.text, w.start + a / 16000, w.end + a / 16000, w.sure, w.pieces) for (a, _), (_, W, _) in zip(C, self.many(X, language, batch)) for w in W]


if __name__ == "__main__":
    import soundfile as sf, time
    from .measure import to16k
    a = [v for v in sys.argv[1:] if not v.startswith("--")]; tongue = a.pop(a.index(sys.argv[sys.argv.index("--language") + 1])) if "--language" in sys.argv else None; S = Scribe(whisper.TURBO if "--turbo" in sys.argv else LARGE)
    for f in a:
        x, fs = sf.read(f, dtype="float32"); t = time.time(); l, W = S(to16k(x if x.ndim == 1 else x.mean(1), fs).astype(np.float32), tongue); print(f"{f} | {l} | {time.time() - t:.1f} s\n   " + " ".join(f"{w.text}[{w.start:.2f} {100 * w.sure:.0f}%]" for w in W), flush=True)
    print(f"most memory {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")
