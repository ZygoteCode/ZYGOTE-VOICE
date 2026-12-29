"""Judges that have learnt from the votes of people on singing too. For the laboratory only.

  Audiobox Aesthetics (Meta 2025, weights CC BY 4.0): speech, songs and sounds; how pleasant (CE), how useful (CU), how rich (PC) and how well made (PQ) a sound is, 1 to 10
  SingMOS Pro (Tang et al. 2025, code MIT, votes CC BY 4.0): how natural a synthetic or converted singing voice is, 1 to 5; most of its singers are Chinese and Japanese

Written from the published structures; only the weights are theirs. As with opinion.py, only comparisons between versions of the same phrases mean something, with the real
recordings beside them.

    python -m zvista.sung <file.wav> ..        (inside ML/)"""
import json, math, sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .measure import to16k
from .vocoder import PRE, safetensors


class Convs(nn.Module):
    """What wav2vec 2.0, HuBERT and WavLM hear first: seven convolutions, a vector every 20 ms. each: a normalisation after each of them, or one after the first."""
    def __init__(self, each, bias=False):
        super().__init__()
        self.c = nn.ModuleList(nn.Conv1d(1 if i == 0 else 512, 512, k, s, bias=bias) for i, (k, s) in enumerate(zip((10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2)))); self.each = each; self.n = nn.ModuleList(nn.LayerNorm(512) for _ in range(7)) if each else nn.GroupNorm(512, 512)

    def forward(self, x):
        x = x[:, None]
        for i, c in enumerate(self.c): x = c(x); x = F.gelu(self.n[i](x.transpose(1, 2)).transpose(1, 2) if self.each else self.n(x) if i == 0 else x)
        return x.transpose(1, 2)


class Layer(nn.Module):
    def __init__(self, d, heads, wide, before, gated=False):
        super().__init__(); self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4)); self.n1, self.n2, self.a, self.b = nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, wide), nn.Linear(wide, d); self.heads, self.before = heads, before
        if gated: self.gate, self.much = nn.Linear(d // heads, 8), nn.Parameter(torch.ones(1, heads, 1, 1))

    def attend(self, x, bias, hidden):
        q, k, v = (f(x).unflatten(2, (self.heads, -1)).transpose(1, 2) for f in (self.q, self.k, self.v)); m = None
        if bias is not None:  # how far apart two moments are counts, as much as the moment itself lets it (Chi et al. 2021)
            a, b = torch.sigmoid(self.gate(x.unflatten(2, (self.heads, -1)).transpose(1, 2)).unflatten(-1, (2, 4)).sum(-1)).chunk(2, -1); m = (a * (b * self.much - 1) + 2) * bias
        if hidden is not None: m = (0 if m is None else m) + torch.zeros_like(hidden, dtype=x.dtype).masked_fill(hidden, -torch.inf)[:, None, None]
        return self.o(F.scaled_dot_product_attention(q, k, v, m).transpose(1, 2).flatten(2))

    def forward(self, x, bias=None, hidden=None):
        go = lambda y: self.b(F.gelu(self.a(y)))
        if self.before: x = x + self.attend(self.n1(x), bias, hidden); return x + go(self.n2(x))
        x = self.n1(x + self.attend(x, bias, hidden)); return self.n2(x + go(x))


class Ear(nn.Module):
    """wav2vec 2.0 large (before = True) or WavLM base (far = True)"""
    def __init__(self, d, heads, wide, deep, before, far, bias=False):
        super().__init__(); self.convs, self.norm, self.project, self.position = Convs(before, bias), nn.LayerNorm(512), nn.Linear(512, d), nn.Conv1d(d, d, 128, padding=64, groups=16); self.end = nn.LayerNorm(d); self.layers = nn.ModuleList(Layer(d, heads, wide, before, far) for _ in range(deep)); self.before = before; self.far = nn.Embedding(320, heads) if far else None

    def apart(self, n):
        """320 steps of distance: one by one up to 80, then ever wider, to both sides."""
        r = torch.arange(n, device=self.far.weight.device); r = r[None] - r[:, None]; a = r.abs(); far = (80 + torch.log(a.clamp(min=1).float() / 80) / math.log(800 / 80) * 80).long().clamp(max=159); return self.far((r > 0).long() * 160 + torch.where(a < 80, a, far)).permute(2, 0, 1)[None]

    def forward(self, x, length=None):
        """x: (B, samples at 16 kHz); length: how many of them are sound. Returns what every layer hears, the first being what they start from; and where there is sound."""
        h = self.norm(self.convs(x)); hidden = None
        if length is not None: p = torch.arange(x.shape[1], device=x.device)[None] >= length[:, None]; p = p[:, : p.shape[1] - p.shape[1] % h.shape[1]] if p.shape[1] % h.shape[1] else p; hidden = p.unflatten(1, (h.shape[1], -1)).all(-1)
        h = self.project(h); h = h if hidden is None else h.masked_fill(hidden[..., None], 0); h = h + F.gelu(self.position(h.transpose(1, 2))[..., :-1]).transpose(1, 2); h = h if self.before else self.end(h); out = [h]; bias = None if self.far is None else self.apart(h.shape[1])
        for l in self.layers: h = l(h, bias, hidden); out.append(h)
        if self.before: out[-1] = self.end(h)
        return out, hidden


def names(state, before):
    """The names of fairseq -> ours."""
    t = {}
    for k, v in state.items():
        if k.startswith("feature_extractor.conv_layers."):
            i, part, *rest = k.split(".")[2:]; t[f"convs.c.{i}.{rest[-1]}" if part == "0" else f"convs.n.{i}.{rest[-1]}" if before else f"convs.n.{rest[-1]}"] = v.float()
        elif k.startswith("encoder.pos_conv.0."):
            if k.endswith("weight_g"): w = state[k[:-1] + "v"].float(); t["position.weight"] = w * v.float() / w.norm(dim=(0, 1), keepdim=True)
            elif k.endswith("bias"): t["position.bias"] = v.float()
        elif k.startswith(("encoder.layers.", "encoder.layer_norm", "layer_norm", "post_extract_proj")):
            for a, b in (("encoder.layer_norm", "end"), ("encoder.layers.0.self_attn.relative_attention_bias", "far"), ("encoder.", ""), ("post_extract_proj", "project"), ("self_attn.q_proj", "q"), ("self_attn.k_proj", "k"), ("self_attn.v_proj", "v"), ("self_attn.out_proj", "o"),
                         ("self_attn.grep_linear", "gate"), ("self_attn.grep_a", "much"), ("self_attn_layer_norm", "n1"), ("final_layer_norm", "n2"), ("fc1", "a"), ("fc2", "b")): k = k.replace(a, b)
            t["norm" + k[10:] if k.startswith("layer_norm") else k] = v.float()
    return t


class Aesthetics(nn.Module):
    AXES = ("CE", "CU", "PC", "PQ")

    def __init__(self):
        super().__init__(); s = safetensors(PRE / "aesthetics/model.safetensors"); self.how = json.loads((PRE / "aesthetics/config.json").read_text()); self.ear = Ear(768, 12, 3072, 12, False, True); self.ear.load_state_dict(names({k[12:]: v for k, v in s.items() if k.startswith("wavlm_model.")}, False)); self.weigh = nn.ParameterDict({a: nn.Parameter(s[f"layer_weights.{a}"].float()) for a in self.AXES})
        self.say = nn.ModuleDict(); deep = self.how["proj_num_layer"]
        for a in self.AXES:
            keys = sorted({int(k.split(".")[2]) for k in s if k.startswith(f"proj_layer.{a}.")}); m = {}
            for i in keys: w = s[f"proj_layer.{a}.{i}.weight"]; m[str(i)] = nn.LayerNorm(len(w)) if w.dim() == 1 else nn.Linear(w.shape[1], w.shape[0])
            q = nn.Sequential(*[m.get(str(i), nn.GELU() if i - 1 in keys and str(i) not in m else nn.Identity()) for i in range(max(keys) + 1)]); q.load_state_dict({k[len(f"proj_layer.{a}."):]: v.float() for k, v in s.items() if k.startswith(f"proj_layer.{a}.")}); self.say[a] = q
        self.eval().requires_grad_(False)

    def forward(self, x16):
        """x16 (N) -> CE, CU, PC, PQ: pieces of ten seconds, the last one filled up and the filling hidden"""
        P = [x16[i: i + 160000] for i in range(0, len(x16), 160000)]; n = torch.tensor([len(p) for p in P], device=x16.device, dtype=torch.float32); h, hidden = self.ear(torch.stack([F.pad(p, (0, 160000 - len(p))) for p in P]), n); h = torch.stack(h, -1); there = (~hidden).float()[..., None]; out = []
        for a in self.AXES: e = (h * self.weigh[a].softmax(-1)).sum(-1); e = F.normalize((e * there).sum(1) / there.sum(1).clamp(min=1), dim=-1); v = self.say[a](e)[:, 0].float(); t = self.how["target_transform"][a]; out.append(float(((v * t["std"] + t["mean"]) * n).sum() / n.sum()))
        return out


class SingMos(nn.Module):
    def __init__(self):
        super().__init__(); s = torch.load(PRE / "singmos/large.pth", map_location="cpu", weights_only=True); s = s.get("model", s) if isinstance(s.get("model", None), dict) else s; pre = next(k for k in s if k.endswith("post_extract_proj.weight"))[: -len("post_extract_proj.weight")]; t = names({k[len(pre):]: v for k, v in s.items() if k.startswith(pre)}, True)
        self.ear = Ear(1024, 16, 4096, 24, True, False, any(k.startswith("convs.c.0.bias") for k in t)); self.ear.load_state_dict(t); self.register_buffer("kind", s["domain_emb.weight"][1].float()); self.say = nn.Sequential(nn.Linear(1152, 64), nn.ReLU(), nn.Dropout(0.0), nn.Linear(64, 1)); self.say.load_state_dict({k.replace("decoder.net.", ""): v.float() for k, v in s.items() if k.startswith("decoder.net.")}); self.eval().requires_grad_(False)

    def forward(self, x16):
        h = self.ear(F.layer_norm(x16, x16.shape)[None])[0][-1]; return float((torch.tanh(self.say(torch.cat([h, self.kind.expand(1, h.shape[1], -1)], 2))) * 2 + 3).mean())


class Sung:
    def __init__(self): self.a, self.s = Aesthetics().cuda().half(), SingMos().cuda().half()

    @torch.inference_mode()
    def __call__(self, x, fs=44100):
        """(SingMOS, CE, CU, PQ) of a mono sound"""
        x = np.asarray(x, np.float64); x = x / max(1e-6, np.abs(x).max()) * 0.7; y = torch.from_numpy(np.ascontiguousarray(to16k(x, fs), np.float32)).cuda()
        with torch.autocast("cuda", torch.float16): a, s = self.a(y), self.s(y)
        return s, a[0], a[1], a[3]


if __name__ == "__main__":
    import soundfile as sf
    J = Sung()
    for f in sys.argv[1:]: x, fs = sf.read(f); print(f, "SingMOS %.2f  pleasant %.2f  useful %.2f  well made %.2f" % J(x if x.ndim == 1 else x[:, 0], fs))
