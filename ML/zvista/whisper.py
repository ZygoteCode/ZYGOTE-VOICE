"""Whisper small (Radford et al. 2022, OpenAI; Apache 2.0 on Hugging Face): the encoder, which rivals of ours use as content, and the decoder, which
writes down what a person would understand. For the laboratory only. Written from the published structure; only the weights are theirs.

Seed-VC stands on the encoder of the small one. As a judge it is not to be trusted with bad recordings: a sound that hardly differs made its wrong letters jump from 6 to 45 of a hundred. So words
are judged by the large one (v3 turbo, MIT), which is no part of any engine: what it writes down, and how sure it is of what it has written down from the good recording (Writer.sure).

    python -m zvista.whisper <it|en> <file.wav> ..        (inside ML/)"""
import json, sys, zlib
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .measure import mel_bank, to16k
from .vocoder import PRE, safetensors

class Size(NamedTuple):
    folder: Path; d: int; heads: int; wide: int; up: int; down: int; bands: int; pieces: int; say: int; plain: int


SMALL, TURBO = Size(PRE / "whisper_small", 768, 12, 3072, 12, 12, 80, 51865, 50359, 50363), Size(PRE / "whisper_turbo", 1280, 20, 5120, 32, 4, 128, 51866, 50360, 50364); DIR = SMALL.folder


class Attention(nn.Module):
    def __init__(self, z):
        super().__init__(); D, self.heads = z.d, z.heads
        self.q, self.k, self.v, self.o = nn.Linear(D, D), nn.Linear(D, D, bias=False), nn.Linear(D, D), nn.Linear(D, D)

    def forward(self, x, other=None, causal=False):
        cut = lambda y: y.unflatten(2, (self.heads, -1)).transpose(1, 2); y = x if other is None else other
        return self.o(F.scaled_dot_product_attention(cut(self.q(x)), cut(self.k(y)), cut(self.v(y)), is_causal=causal).transpose(1, 2).flatten(2))


class Layer(nn.Module):
    def __init__(self, z, listens):
        super().__init__(); D = z.d
        self.n1, self.n2, self.own, self.a, self.b = nn.LayerNorm(D), nn.LayerNorm(D), Attention(z), nn.Linear(D, z.wide), nn.Linear(z.wide, D); self.listens = listens
        if listens: self.n3, self.other = nn.LayerNorm(D), Attention(z)

    def forward(self, x, heard=None):
        x = x + self.own(self.n1(x), causal=self.listens)
        if self.listens: x = x + self.other(self.n3(x), heard)
        return x + self.b(F.gelu(self.a(self.n2(x))))


class Encoder(nn.Module):
    """Sound at 16 kHz, at most 30 s -> what is said, 50 vectors a second."""
    def __init__(self, z=SMALL):
        super().__init__(); D = z.d
        self.c1, self.c2, self.where = nn.Conv1d(z.bands, D, 3, padding=1), nn.Conv1d(D, D, 3, 2, 1), nn.Embedding(1500, D); self.layers = nn.ModuleList(Layer(z, False) for _ in range(z.up)); self.end = nn.LayerNorm(D)
        self.fixed = torch.tensor(mel_bank(16000, 400, z.bands, 0, 8000), dtype=torch.float32), torch.hann_window(400)  # no buffers: they stay in full precision

    def look(self, x):
        """The spectrogram that it reads: the logarithm of 80 (128) mel bands every 10 ms"""
        n = x.shape[-1]; assert n <= 480000
        with torch.autocast(x.device.type, enabled=False):
            bank, window = (v.to(x.device) for v in self.fixed); s = torch.stft(F.pad(x.float(), (0, 480000 - n)), 400, 160, 400, window, center=True, pad_mode="reflect", return_complex=True)[..., :-1]
            m = torch.log10((bank @ (s.real.square() + s.imag.square())).clamp(min=1e-10)); return (torch.maximum(m, m.amax((1, 2), keepdim=True) - 8) + 4) / 4

    def forward(self, x):
        m = self.look(x); h = F.gelu(self.c2(F.gelu(self.c1(m.to(self.c1.weight.dtype))))).transpose(1, 2) + self.where.weight
        for l in self.layers: h = l(h)
        return self.end(h)


class Decoder(nn.Module):
    def __init__(self, z=SMALL):
        super().__init__(); D = z.d
        self.words, self.where = nn.Embedding(z.pieces, D), nn.Embedding(448, D); self.layers = nn.ModuleList(Layer(z, True) for _ in range(z.down)); self.end = nn.LayerNorm(D)

    def forward(self, ids, heard):
        x = self.words(ids) + self.where.weight[: ids.shape[1]]
        for l in self.layers: x = l(x, heard)
        return self.end(x) @ self.words.weight.T


def load(part="encoder", device="cuda", z=SMALL):
    t = {}
    for k, v in safetensors(z.folder / "model.safetensors").items():
        if k.startswith(f"model.{part}."):
            k = k[len(part) + 7:]
            for a, b in (("self_attn_layer_norm", "n1"), ("encoder_attn_layer_norm", "n3"), ("final_layer_norm", "n2"), ("self_attn", "own"), ("encoder_attn", "other"), ("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v"), ("out_proj", "o"), ("fc1", "a"), ("fc2", "b"),
                         ("conv1", "c1"), ("conv2", "c2"), ("embed_positions", "where"), ("embed_tokens", "words")): k = k.replace(a, b)
            t["end" + k[10:] if k.startswith("layer_norm") else k] = v.float()
    m = dict(encoder=Encoder, decoder=Decoder)[part](z); m.load_state_dict(t); return m.eval().requires_grad_(False).to(device)


def ear(folder, device="cuda"):
    """The encoder of a run of tools/heal_words.py, which hears in a ruined recording what the published one would hear in the good one"""
    m = load(device=device); m.load_state_dict(torch.load(Path(folder) / "words.pt", map_location=device, weights_only=True)); return m


class Writer:
    """Writes down what is said: the most likely word piece at every step, no search."""
    START, END, FIRST = 50258, 50257, 50259

    def __init__(self, z=SMALL):
        self.z, self.a, self.b = z, load("encoder", z=z).half(), load("decoder", z=z).half(); names = json.loads((z.folder / "vocab.json").read_text(encoding="utf-8")); self.names = {v: k for k, v in names.items()}
        b = [*range(33, 127), *range(161, 173), *range(174, 256)]; c = b + [256 + i for i in range(256 - len(b))]; b += [i for i in range(256) if i not in b[:188]]; self.byte = {chr(k): v for k, v in zip(c, b)}  # the alphabet of GPT-2 for bytes

    def __call__(self, x16, language="it", most=120): return self.read(self.pieces(x16, language, most))

    def begin(self, language): return [self.START, self.FIRST + dict(en=0, zh=1, de=2, es=3, ru=4, ko=5, fr=6, ja=7, it=15)[language], self.z.say, self.z.plain]

    def hear(self, x16): return self.a(torch.from_numpy(np.ascontiguousarray(x16, np.float32)).cuda()[None])

    @torch.inference_mode()
    def sure(self, x16, texts, language="it"):
        """For each of several texts (word pieces) of one sound how sure it is of every piece, given the sound and the pieces before: the mean of the natural logarithms of their probability, 0 at the
        best. No search that may lose its way, so two sounds that hardly differ get marks that hardly differ."""
        h = self.hear(x16); k = self.begin(language); out = []
        for ids in texts: p = self.b(torch.tensor([k + ids], device="cuda"), h)[0, len(k) - 1: -1].float().log_softmax(-1); out.append(float(p[torch.arange(len(ids)), torch.tensor(ids, device="cuda")].mean()))
        return out

    @torch.inference_mode()
    def pieces(self, x16, language="it", most=120):
        h = self.hear(x16); ids = self.begin(language); k = len(ids)
        while len(ids) < k + most:
            p = self.b(torch.tensor([ids], device="cuda"), h)[0, -1].float(); p[self.END + 1:] = -1e9
            if len(ids) == k: p[self.END] = p[220] = -1e9
            ids.append(int(p.argmax()))
            if ids[-1] == self.END: break
        return ids[k:]

    def read(self, ids): return bytes(self.byte[c] for i in ids if i < self.END for c in self.names[i]).decode("utf-8", "replace").strip()


def plain(s):
    """Letters only, small, one space between words."""
    return " ".join("".join(c if c.isalpha() else " " for c in s.lower().replace("'", " ")).split())


def errors(said, truth):
    """Share of letters that are wrong, missing or too many, 1 at the most; nothing to say about sentences of numbers, which are written in many ways."""
    if sum(c.isdigit() for c in truth) > sum(c.isalpha() for c in truth): return float("nan")
    a, b = plain(said), plain(truth); row = np.arange(len(b) + 1)
    for i, c in enumerate(a, 1):
        new = np.minimum(row[1:] + 1, row[:-1] + np.array([c != d for d in b], int)); out = np.empty(len(b) + 1, int); out[0] = i
        for j, v in enumerate(new, 1): out[j] = min(v, out[j - 1] + 1)
        row = out
    return min(1.0, float(row[-1]) / max(1, len(b)))


def heard(W, sounds, tongue, good=None, text=None, pieces=None, more=()):
    """Are the words still there? sounds: {name: samples at 16 kHz}, versions of one sentence; good: the name of the one that says it right, or text: what was said. A Writer may leave out whole sentences; so
    what is said is, of all that it has written down from any of them, what it finds the most likely for the good one, and what is heard in a version is what it finds the most likely there.
    -> {name: wrong (letters of a hundred), sure (of the right words: the mean logarithm of the probability of a piece, times 100), said}, and the words. pieces: what it has written down before;
    more: other texts to choose from. What says the same thing again and again is no text: a Writer that has lost its way finds that very likely"""
    ids = {k: (pieces or {}).get(k) or W.pieces(x, tongue) for k, x in sounds.items()}; pool = [list(p) for p in sorted({tuple(v) for v in (*ids.values(), *more)})]; pool = [p for p in pool if len(b := W.read(p).encode()) < 1.7 * len(zlib.compress(b))] or pool; q = {k: W.sure(x, pool, tongue) for k, x in sounds.items()}
    j = int(np.argmax(q[good])) if good else int(np.argmin([errors(W.read(p), text) for p in pool])); truth = text or W.read(pool[j]); best = {k: W.read(pool[int(np.argmax(v))]) for k, v in q.items()}
    return {k: dict(wrong=100 * errors(best[k], truth), sure=100 * v[j], said=best[k]) for k, v in q.items()}, truth


if __name__ == "__main__":
    import soundfile as sf
    w = Writer()
    for f in sys.argv[2:]:
        x, fs = sf.read(f, dtype="float32"); print(f, "|", w(to16k(x if x.ndim == 1 else x[:, 0], fs), sys.argv[1]))
