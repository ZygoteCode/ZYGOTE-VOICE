"""HuBERT base (Hsu et al. 2021, Apache 2.0) and the models with its shape (ContentVec). Written from the published structure."""
import torch
import torch.nn.functional as F
from torch import nn

from .vocoder import PRE

RATE, STRIDE, FIRST = 16000, 320, 200  # vector i describes the 25 ms around sample 200 + 320 i


class Layer(nn.Module):
    def __init__(self, d=768, heads=12, wide=3072):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.a, self.b = nn.Linear(d, wide), nn.Linear(wide, d)
        self.heads = heads

    def forward(self, x, mask=None):
        B, T, D = x.shape
        q, k, v = (f(x).view(B, T, self.heads, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        x = self.n1(x + self.o(F.scaled_dot_product_attention(q, k, v, mask).transpose(1, 2).reshape(B, T, D)))
        return self.n2(x + self.b(F.gelu(self.a(x))))


class Hubert(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(1 if i == 0 else 512, 512, k, s, bias=False) for i, (k, s) in enumerate(zip((10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2))))
        self.first = nn.GroupNorm(512, 512)
        self.norm = nn.LayerNorm(512)
        self.project = nn.Linear(512, 768)
        self.position = nn.Conv1d(768, 768, 128, padding=64, groups=16)
        self.start = nn.LayerNorm(768)
        self.layers = nn.ModuleList(Layer() for _ in range(12))

    def forward(self, x, wanted=(12,)):
        """x: (B, samples at 16 kHz). Returns the outputs of the wanted layers, (B, T, 768) each."""
        x = x[:, None]
        for i, c in enumerate(self.convs):
            x = c(x)
            x = F.gelu(self.first(x) if i == 0 else x)
        x = self.project(self.norm(x.transpose(1, 2)))
        x = self.start(x + F.gelu(self.position(x.transpose(1, 2))[..., :-1]).transpose(1, 2))
        out = {}
        for i, layer in enumerate(self.layers, 1):
            if i > max(wanted):
                break
            x = layer(x)
            if i in wanted:
                out[i] = x
        return [out[i] for i in wanted]


def load(name="contentvec", device="cuda"):
    s = torch.load(PRE / name / "pytorch_model.bin", map_location="cpu", weights_only=True)
    t = {}
    for k, v in s.items():
        if k.startswith("feature_extractor"):
            i = k.split(".")[2]
            t[f"convs.{i}.weight" if ".conv.weight" in k else "first." + k.split(".")[-1]] = v
        elif k.startswith("feature_projection"):
            t[k.replace("feature_projection.layer_norm", "norm").replace("feature_projection.projection", "project")] = v
        elif k == "encoder.pos_conv_embed.conv.bias":
            t["position.bias"] = v
        elif k in ("encoder.pos_conv_embed.conv.weight_v", "encoder.pos_conv_embed.conv.parametrizations.weight.original1"):  # the names of older and of newer files
            t["position.weight"] = v * s[k[:-1] + ("g" if k.endswith("v") else "0")] / v.norm(dim=(0, 1), keepdim=True)
        elif k.startswith("encoder.layer_norm"):
            t[k.replace("encoder.layer_norm", "start")] = v
        elif k.startswith("encoder.layers"):
            for a, b in (("encoder.", ""), ("attention.q_proj", "q"), ("attention.k_proj", "k"), ("attention.v_proj", "v"), ("attention.out_proj", "o"),
                         ("final_layer_norm", "n2"), ("layer_norm", "n1"), ("feed_forward.intermediate_dense", "a"), ("feed_forward.output_dense", "b")):
                k = k.replace(a, b)
            t[k] = v
    m = Hubert()
    m.load_state_dict(t)
    return m.eval().requires_grad_(False).to(device)
