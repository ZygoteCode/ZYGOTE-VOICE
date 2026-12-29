"""How a sentence is pronounced: two judges that write down what they hear, sound by sound, and do not guess words. Neither has anything to do with the ears of the engine (Whisper).

  letters   wav2vec 2.0 XLSR-53, refined on Italian (jonatasgrosman/wav2vec2-large-xlsr-53-italian, Apache-2.0): the letters it hears, one after the other
  phones    wav2vec 2.0 LV-60, refined on many languages written in IPA (facebook/wav2vec2-lv-60-espeak-cv-ft, Apache-2.0): so it hears an English vowel in an Italian word

  tongue    ECAPA for 107 languages (speechbrain/lang-id-voxlingua107-ecapa, Apache-2.0): which language it sounds like, whatever is said

All three only judge: nothing learns from them."""
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import ecapa
from .vocoder import PRE

ITALIAN = set("a e ɛ i o ɔ u p b t d k ɡ f v s z ʃ ts dz tʃ dʒ m n ɲ ŋ ɱ l ʎ r ɾ j w".split())  # what espeak writes for Italian, without length


class Layer(nn.Module):
    def __init__(self, d=1024, heads=16, wide=4096):
        super().__init__(); self.heads = heads; self.attention = nn.ModuleDict({k: nn.Linear(d, d) for k in ("k_proj", "v_proj", "q_proj", "out_proj")}); self.layer_norm, self.final_layer_norm = nn.LayerNorm(d), nn.LayerNorm(d); self.feed_forward = nn.ModuleDict(dict(intermediate_dense=nn.Linear(d, wide), output_dense=nn.Linear(wide, d)))

    def forward(self, x):
        h = self.layer_norm(x); B, T, D = h.shape; q, k, v = (self.attention[n](h).view(B, T, self.heads, -1).transpose(1, 2) for n in ("q_proj", "k_proj", "v_proj")); x = x + self.attention["out_proj"](F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D))
        return x + self.feed_forward["output_dense"](F.gelu(self.feed_forward["intermediate_dense"](self.final_layer_norm(x))))


class Wav2Vec2(nn.Module):
    """The large one with its norms in front. (B, samples at 16 kHz, mean 0, variance 1) -> (B, 50 a second, symbols)"""
    def __init__(self, symbols):
        super().__init__(); self.convs = nn.ModuleList(nn.Conv1d(1 if i == 0 else 512, 512, k, s) for i, (k, s) in enumerate(zip((10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)))); self.norms = nn.ModuleList(nn.LayerNorm(512) for _ in range(7))
        self.first, self.into, self.where, self.layers, self.last, self.say = nn.LayerNorm(512), nn.Linear(512, 1024), nn.Conv1d(1024, 1024, 128, padding=64, groups=16), nn.ModuleList(Layer() for _ in range(24)), nn.LayerNorm(1024), nn.Linear(1024, symbols)

    def forward(self, x, features=False):
        h = x[:, None]
        for c, n in zip(self.convs, self.norms): h = F.gelu(n(c(h).transpose(1, 2)).transpose(1, 2))
        h = self.into(self.first(h.transpose(1, 2))); h = h + F.gelu(self.where(h.transpose(1, 2))[..., :-1]).transpose(1, 2)
        for l in self.layers: h = l(h)
        h = self.last(h); return h if features else self.say(h)


def load(name, device="cuda"):
    d = PRE / name; s = torch.load(d / "pytorch_model.bin", map_location="cpu", weights_only=True); v = json.loads((d / "vocab.json").read_text(encoding="utf-8")); t = {}
    for k, w in s.items():
        k = k.removeprefix("wav2vec2.")
        if k.startswith("feature_extractor.conv_layers."): i, r = k.split(".")[2:4]; k = (f"convs.{i}." if r == "conv" else f"norms.{i}.") + k.split(".")[-1]
        else:
            for a, b in (("feature_projection.layer_norm.", "first."), ("feature_projection.projection.", "into."), ("encoder.pos_conv_embed.conv.", "where."), ("encoder.layers.", "layers."), ("encoder.layer_norm.", "last."), ("lm_head.", "say.")):
                if k.startswith(a): k = b + k[len(a):]; break
        t[k] = w.float()
    g, w = t.pop("where.weight_g"), t.pop("where.weight_v"); t["where.weight"] = w * g / w.norm(dim=(0, 1), keepdim=True); m = Wav2Vec2(len(v)); m.load_state_dict({k: x for k, x in t.items() if k in m.state_dict()}); return m.eval().requires_grad_(False).half().to(device) if device == "cuda" else m.eval().requires_grad_(False), {i: k for k, i in v.items()}


class Accent:
    def __init__(self, names=("italian", "phones")): self.nets = {n: load(n) for n in names}

    @torch.inference_mode()
    def heard(self, name, x16):
        """The probability of every symbol, 50 times a second"""
        x = torch.from_numpy(np.ascontiguousarray(x16, np.float32)).cuda(); x = (x - x.mean()) / (x.var() + 1e-7).sqrt()
        with torch.autocast("cuda", torch.float16): return self.nets[name][0](x[None])[0].float().softmax(-1)

    def written(self, name, x16):
        """Symbols one after the other, and when each begins (seconds)"""
        v = self.nets[name][1]; i = self.heard(name, x16).argmax(-1).cpu().numpy(); k = np.flatnonzero((i != 0) & (np.r_[-1, i[:-1]] != i)); return [v[int(i[j])] for j in k], k * 0.02

    def letters(self, x16): return "".join(self.written("italian", x16)[0]).replace("|", " ").replace("<s>", "").replace("</s>", "").strip()

    def misheard(self, x16, truth16):
        """Of a hundred sounds of a language in IPA those that are heard otherwise, are missing or too many, held against what the same judge hears in the good recording. It does not guess words, and has
        nothing to do with Whisper: so it can judge a restoration that Whisper has told what is said"""
        a, b = ([p for p in self.written("phones", x)[0] if p not in ("<s>", "</s>", "<unk>", "<pad>", "|")] for x in (x16, truth16)); return 100 * sum(compare(a, b)[0].values()) if len(b) > 4 else float("nan")

    def foreign(self, x16):
        """The share of the sounds that Italian does not have"""
        s = [p.rstrip("ː").replace("ː", "") for p in self.written("phones", x16)[0] if p not in ("<s>", "</s>", "<unk>", "|")]; return float(np.mean([p not in ITALIAN for p in s])) if s else float("nan")


class Tongue:
    """How much it sounds like Italian and not like English, German or another language."""
    def __init__(self):
        self.net = ecapa.load(name="tongue", bands=60, out=256); self.w = {k: v.cuda() for k, v in torch.load(PRE / "tongue/classifier.ckpt", map_location="cpu", weights_only=True).items()}; self.names = [l.split(":")[0].strip("' ") for l in (PRE / "tongue/label_encoder.txt").read_text(encoding="utf-8").splitlines() if "=>" in l and l.startswith("'")]

    @torch.inference_mode()
    def __call__(self, x16):
        """The logarithm of the probability of every language, by its short name"""
        w = self.w; n = lambda k, h: F.batch_norm(h, w[k + ".running_mean"], w[k + ".running_var"], w[k + ".weight"], w[k + ".bias"]); l = lambda k, h: F.linear(h, w[k + ".weight"], w[k + ".bias"]); y = ecapa_voice(x16)
        h = n("norm.norm", F.leaky_relu(self.net.told(y))); h = n("DNN.block_0.norm.norm", F.leaky_relu(l("DNN.block_0.linear.w", h))); return dict(zip(self.names, F.log_softmax(l("out.w", h), 1)[0].float().cpu().tolist()))


def ecapa_voice(x16):
    from .ears import loud_part
    x = np.asarray(x16, np.float32); k = np.repeat(loud_part(x), 320); y = x[: len(k)][k]; return torch.from_numpy(np.ascontiguousarray(y if len(y) > 16000 else x))[None].cuda()


def compare(said, truth):
    """Letters (or phones) of the truth: how many are missing, are others, and how many too many; shares of its length. Also the pairs that were taken for each other."""
    n, m = len(truth), len(said); D = np.zeros((n + 1, m + 1), int); D[:, 0], D[0] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1): D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (truth[i - 1] != said[j - 1]))
    i, j, gone, other, more, pairs = n, m, 0, 0, 0, []
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (truth[i - 1] != said[j - 1]):
            if truth[i - 1] != said[j - 1]: other += 1; pairs.append((truth[i - 1], said[j - 1]))
            i, j = i - 1, j - 1
        elif i and D[i, j] == D[i - 1, j] + 1: gone += 1; pairs.append((truth[i - 1], "")); i -= 1
        else: more += 1; pairs.append(("", said[j - 1])); j -= 1
    return dict(gone=gone / max(1, n), other=other / max(1, n), more=more / max(1, n)), pairs
