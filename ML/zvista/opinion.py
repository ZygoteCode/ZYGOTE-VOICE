"""Judges that have learnt from the votes of people how natural a synthetic voice sounds, 1 (bad) to 5 (excellent). For the laboratory only.

  UTMOS22 strong learner (Saeki et al. 2022; weights by way of tarepan/SpeechMOS, MIT)
  NISQA-TTS (Mittag & Moeller 2020; weights CC BY-NC-SA 4.0, from gabrielmittag/NISQA)

Written from the published structures; only the weights are theirs, and pickled files are opened as tensors only. Their numbers mean something in comparison:
between versions of the same sentences, with the real recordings beside them.

    python -m zvista.opinion <file.wav> ..        (inside ML/)"""
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import hubert
from .measure import mel_bank, to16k
from .vocoder import PRE


def _named(k):
    """fairseq's names for a wav2vec 2.0 -> ours (hubert.py)"""
    if k.startswith("feature_extractor.conv_layers."):
        i, part, end = k.split(".")[2:]
        return f"convs.{i}.weight" if part == "0" else f"first.{end}"
    for a, b in (("encoder.layer_norm", "start"), ("layer_norm", "norm"), ("post_extract_proj", "project")):
        if k.startswith(a):
            return k.replace(a, b)
    if k.startswith("encoder.layers"):
        for a, b in (("encoder.", ""), ("self_attn.q_proj", "q"), ("self_attn.k_proj", "k"), ("self_attn.v_proj", "v"), ("self_attn.out_proj", "o"), ("self_attn_layer_norm", "n1"),
                     ("final_layer_norm", "n2"), ("fc1", "a"), ("fc2", "b")):
            k = k.replace(a, b)
        return k
    return None


class Utmos(nn.Module):
    def __init__(self):
        super().__init__()
        s = torch.load(PRE / "utmos/utmos22_strong_step7459_v1.pt", map_location="cpu", weights_only=True)
        self.ear = hubert.Hubert()
        own = {_named(k[9:]): v for k, v in s.items() if k.startswith("wav2vec2.") and _named(k[9:])}
        g, v = (s[f"wav2vec2.encoder.pos_conv.0.weight_{x}"] for x in "gv")
        own |= {"position.bias": s["wav2vec2.encoder.pos_conv.0.bias"], "position.weight": v * g / v.norm(dim=(0, 1), keepdim=True)}
        self.ear.load_state_dict(own)
        self.register_buffer("who", torch.cat([s["domain_emb"], s["judge_emb"]], 1))
        self.run = nn.LSTM(1024, 512, batch_first=True, bidirectional=True)
        self.run.load_state_dict({k[6:]: v for k, v in s.items() if k.startswith("blstm.")})
        self.say = nn.Sequential(nn.Linear(1024, 2048), nn.ReLU(), nn.Linear(2048, 1))
        self.say.load_state_dict({k[11:]: v for k, v in s.items() if k.startswith("projection.")})
        self.eval().requires_grad_(False)

    def forward(self, x16):
        h = self.ear(x16[None])[0]
        return float(self.say(self.run(torch.cat([h, self.who[None].expand(1, h.shape[1], -1)], 2))[0]).mean() * 2 + 3)


class NisqaTts(nn.Module):
    FS = 48000

    def __init__(self):
        super().__init__()
        s = torch.load(PRE / "nisqa/nisqa_tts.tar", map_location="cpu", weights_only=True)["model_state_dict"]
        wide = (1, 16, 32, 64, 64, 64, 64)
        self.conv = nn.ModuleList(nn.Conv2d(a, b, 3, padding=1) for a, b in zip(wide, wide[1:]))
        self.norm = nn.ModuleList(nn.BatchNorm2d(b) for b in wide[1:])
        self.out, self.run, self.say = nn.Linear(768, 20), nn.LSTM(20, 128, batch_first=True, bidirectional=True), nn.Linear(256, 1)
        own = {}
        for k, v in s.items():
            k = k.replace("cnn.model.", "").replace("time_dependency.model.lstm.", "run.").replace("pool.model.linear.", "say.").replace("fc_out.", "out.")
            own[f"conv.{int(k[4]) - 1}{k[5:]}" if k.startswith("conv") else f"norm.{int(k[2]) - 1}{k[3:]}" if k.startswith("bn") else k] = v
        self.load_state_dict(own)
        self.register_buffer("bank", torch.tensor(mel_bank(self.FS, 4096, 48, 0, 8000), dtype=torch.float32))
        self.register_buffer("window", torch.hann_window(960))
        self.eval().requires_grad_(False)

    def forward(self, x48):
        m = torch.stft(x48, 4096, 480, 960, self.window, center=True, pad_mode="reflect", return_complex=True).abs()
        m = 20 * torch.log10((self.bank @ m).clamp(min=1e-4))
        m = torch.maximum(m, m.max() - 80)
        x = m.T.unfold(0, 15, 1)[:, None]  # (frames, 1, 48, 15)
        for i, (c, n) in enumerate(zip(self.conv, self.norm)):
            x = F.relu(n(c(x)))
            if i == 0: x = F.max_pool2d(x, 2, 2, (0, 1))
            elif i in (1, 3): x = F.max_pool2d(x, 2, 2)
        h = self.run(self.out(x.flatten(1))[None])[0][0]
        return float(self.say(torch.cat([h[-1, :128], h[0, 128:]])))


class NisqaDim(nn.Module):
    """NISQA 2.0 for recordings and telephones: quality, and why: noise, gaps, colouring (Mittag 2021; weights CC BY-NC-SA 4.0, only to judge). 1 bad, 5 good."""
    FS, SAYS = 48000, ("quality", "noise", "gaps", "colour", "loudness")

    def __init__(self):
        super().__init__(); s = torch.load(PRE / "nisqa/nisqa.tar", map_location="cpu", weights_only=True)["model_state_dict"]; wide = (1, 16, 32, 64, 64, 64, 64)
        self.conv = nn.ModuleList(nn.Conv2d(a, b, 3, padding=(1, 0) if i == 5 else 1) for i, (a, b) in enumerate(zip(wide, wide[1:]))); self.norm = nn.ModuleList(nn.BatchNorm2d(b) for b in wide[1:]); self.into, self.n0 = nn.Linear(384, 64), nn.LayerNorm(64)
        self.look = nn.ModuleList(nn.MultiheadAttention(64, 1, batch_first=True) for _ in range(2)); self.l1, self.l2 = (nn.ModuleList(nn.Linear(64, 64) for _ in range(2)) for _ in range(2)); self.n1, self.n2 = (nn.ModuleList(nn.LayerNorm(64) for _ in range(2)) for _ in range(2)); self.weigh1, self.weigh2, self.say = (nn.ModuleList(nn.Linear(a, b) for _ in range(5)) for a, b in ((64, 128), (128, 1), (64, 1))); own = {}
        for k, v in s.items():
            q = k.split(".")
            if k.startswith("cnn."): own[f"{'conv' if q[2].startswith('conv') else 'norm'}.{int(q[2][-1]) - 1}.{q[3]}"] = v
            elif k.startswith("pool_layers."): own[f"{dict(linear1='weigh1', linear2='weigh2', linear3='say')[q[3]]}.{q[1]}.{q[4]}"] = v
            elif q[2] == "norm1": own["n0." + q[3]] = v
            elif q[2] == "linear": own["into." + q[3]] = v
            else: own[f"{dict(self_attn='look', linear1='l1', linear2='l2', norm1='n1', norm2='n2')[q[4]]}.{q[3]}.{'.'.join(q[5:])}"] = v
        self.load_state_dict(own); self.register_buffer("bank", torch.tensor(mel_bank(self.FS, 4096, 48, 0, 20000), dtype=torch.float32)); self.register_buffer("window", torch.hann_window(960)); self.eval().requires_grad_(False)

    def forward(self, x48):
        m = torch.stft(x48, 4096, 480, 960, self.window, center=True, pad_mode="reflect", return_complex=True).abs(); m = 20 * torch.log10((self.bank @ m).clamp(min=1e-4)); m = torch.maximum(m, m.max() - 80); x = m.T.unfold(0, 15, 4)[:, None]
        for i, (c, n) in enumerate(zip(self.conv, self.norm)):
            x = F.relu(n(c(x)))
            if i in (0, 1, 3): x = F.adaptive_max_pool2d(x, {0: (24, 7), 1: (12, 5), 3: (6, 3)}[i])
        h = self.n0(self.into(x.flatten(1)))[None]
        for a, b, c, d, e in zip(self.look, self.l1, self.l2, self.n1, self.n2): h = d(h + a(h, h, h, need_weights=False)[0]); h = e(h + c(F.relu(b(h))))
        return {k: float(s((h * w(F.relu(v(h))).softmax(1)).sum(1))) for k, v, w, s in zip(self.SAYS, self.weigh1, self.weigh2, self.say)}


def raise48(x, fs):
    """Exact change of rate to 48 kHz."""
    if fs == 48000: return x
    n = len(x); size = 147 * 1024
    while size < n + 4096: size *= 2
    big = size // 147 * 160
    return np.fft.irfft(np.fft.rfft(x, size), big)[: n * 160 // 147] * (big / size)


class Opinion:
    def __init__(self):
        self.a, self.b = Utmos().cuda(), NisqaTts().cuda()

    @torch.inference_mode()
    def __call__(self, x, fs=44100):
        """(UTMOS, NISQA-TTS) of a mono sound"""
        assert fs == 44100
        x = np.asarray(x, np.float64); x = x / max(1e-6, np.abs(x).max()) * 0.7
        t = lambda y: torch.from_numpy(np.ascontiguousarray(y, np.float32)).cuda()
        return self.a(t(to16k(x, fs))), self.b(t(raise48(x, fs)))


if __name__ == "__main__":
    import soundfile as sf
    o = Opinion()
    for f in sys.argv[1:]:
        x, fs = sf.read(f)
        print(f, "%.2f  %.2f" % o(x if x.ndim == 1 else x[:, 0], fs))
