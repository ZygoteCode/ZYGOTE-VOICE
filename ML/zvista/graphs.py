"""The big networks of others as ONNX graphs without their weights. What we give away is the structure and a table: which number of the official
file belongs where. The plug-in downloads the official file, reads it as plain numbers (Source/Weights), lays the numbers down as the table says
and works out the check answers before it uses anything (docs/architecture/large_engine.md).

    python -m zvista.graphs [hubert|bigvgan|rmvpe ...]        (inside ML/; writes ../Models/large/<name>.onnx, .txt and .check)
    python -m zvista.graphs lighter bigvgan           a graph in 16 bits for graphics cards beside the one that is there; the weights stay the same
    python -m zvista.graphs ears                      what voices of RVC and Applio may have learnt to hear with beside ContentVec: the ears of version 1, and five other networks of the same shape
    python -m zvista.graphs pack <run> [<twin> <ear> <reader> [<called>]]           the four networks of the natural engine that may be passed on, with what the run has learnt, as one file of our own
                                                              (exports/natural_<called or run>.safetensors, half precision), and their tables for this file"""
import hashlib, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

import torch.nn.functional as F

from . import audio, data, doctor, hubert, pitches, rmvpe, seedvc, told, vocoder, whisper

OUT = audio.ROOT / "Models/large"
RELEASE = "https://github.com/ZygoteCode/ZYGOTE-VOICE/releases/download/v0.1.0/"  # where our own networks lie; a new version of them gets a new name and the address of its release
SMALL = 64  # numbers that stay in the graph: sizes, slopes, fixed filters


class Content(nn.Module):
    """Sound at 16 kHz -> the 256 principal numbers of HuBERT's last layer, 50 times a second."""
    def __init__(self):
        super().__init__()
        self.net = hubert.load("hubert_base", "cpu")
        b = data.basis()
        self.register_buffer("mean", torch.from_numpy(b["mean"])); self.register_buffer("axes", torch.from_numpy(b["axes"]))

    def forward(self, x):
        return (self.net(x)[0] - self.mean) @ self.axes


class Phones(nn.Module):
    """Sound at 16 kHz -> the last layer of ContentVec, 768 numbers 50 times a second: what voices of RVC v2 have learnt to hear."""
    def __init__(self):
        super().__init__()
        self.net = hubert.load("contentvec", "cpu")

    def forward(self, x):
        return self.net(x)[0]


class Sound(nn.Module):
    """Mel spectrogram -> sound at 44.1 kHz."""
    def __init__(self):
        super().__init__()
        self.net = vocoder.load("bigvgan", "cpu")

    def forward(self, mel):
        return self.net(mel)


class Pitch(nn.Module):
    """Mel spectrogram after HTK, 100 frames a second, a multiple of 32 of them -> likelihood of 360 pitches."""
    def __init__(self):
        super().__init__()
        self.net = rmvpe.load("cpu")

    def forward(self, mel):
        return self.net(mel)


class OldPhones(nn.Module):
    """The same for voices of version 1: 256 numbers of the ninth layer, as RVC has always done it, and then 256 of the last one, as Applio did when it still trained such voices."""
    def __init__(self, name="contentvec"):
        super().__init__()
        self.net, s = hubert.load(name, "cpu"), torch.load(vocoder.PRE / name / "pytorch_model.bin", map_location="cpu", weights_only=True)
        self.final_proj = nn.Linear(768, 256); self.final_proj.load_state_dict({k: s["final_proj." + k] for k in ("weight", "bias")})

    def forward(self, x):
        a, b = self.net(x, (9, 12))
        return torch.cat([self.final_proj(a), self.final_proj(b)], 2)


class LightEar(nn.Module):
    """One of the two in 16 bits. The first filter and its norm over the whole of time stay in 32: a quiet voice squared is nothing in 16."""
    def __init__(self, m):
        super().__init__(); n = m.net
        self.m = m.half(); n.convs[0].float(); n.first.float()

    def forward(self, x):
        n = self.m.net; h = F.gelu(n.first(n.convs[0](x[:, None]))).half()
        for c in n.convs[1:]: h = F.gelu(c(h))
        h = n.project(n.norm(h.transpose(1, 2))); h = n.start(h + F.gelu(n.position(h.transpose(1, 2))[..., :-1]).transpose(1, 2)); out = {}
        for i, l in enumerate(n.layers, 1): h = l(h); out[i] = h
        return (torch.cat([self.m.final_proj(out[9]), self.m.final_proj(out[12])], 2) if hasattr(self.m, "final_proj") else h).float()


class Fast(nn.Module):
    """FCPE: the pitch from a mel spectrogram, with nothing but convolutions."""
    def __init__(self): super().__init__(); self.net = pitches.fcpe()

    def forward(self, mel): return self.net(mel)


class Moments(nn.Module):
    """CREPE: the pitch of moments of 64 ms, one by one."""
    def __init__(self): super().__init__(); self.net = pitches.crepe()

    def forward(self, moments): return self.net(moments)


class Words(nn.Module):
    """Logarithm of 80 mel bands, 3000 frames of 10 ms -> the last layer of Whisper small, 768 numbers 50 times a second."""
    def __init__(self):
        super().__init__(); self.net = whisper.load("encoder", "cpu").float()

    def forward(self, mel):
        n = self.net; h = F.gelu(n.c2(F.gelu(n.c1(mel)))).transpose(1, 2) + n.where.weight
        for l in n.layers: h = l(h)
        return n.end(h)


class Telling(nn.Module):
    """The ear of the restoration with the text in its hand (told.py): the spectrogram as above, and for each of 640 letters which it is, when it is said, how long it lasts and how sure somebody is of it"""
    exact = True  # seconds do not go into 16 bits

    def __init__(self): super().__init__(); self.net = told.Told()

    def forward(self, mel, code, when, last, sure): return self.net(mel, code.long(), when, last, sure)


class Who(nn.Module):
    """CAMPPlus: 80 bands of a Kaldi filter bank without their mean, a multiple of 200 frames or any other number -> 192 numbers that tell who speaks."""
    def __init__(self):
        super().__init__(); w = {k.replace("xvector.", ""): v for k, v in torch.load(vocoder.PRE / "campplus/campplus_cn_common.bin", map_location="cpu", weights_only=True).items()}; self.names = {}
        for k, v in w.items():
            if v.is_floating_point(): self.names[k] = k.replace(".", "_"); self.register_parameter(self.names[k], nn.Parameter(v, False))

    def norm(self, k, x):
        g = lambda n: getattr(self, self.names[k + n]) if k + n in self.names else None; shape = (1, -1) + (1,) * (x.dim() - 2); y = (x - g(".running_mean").view(shape)) / torch.sqrt(g(".running_var").view(shape) + 1e-5); a, b = g(".weight"), g(".bias"); return y if a is None else y * a.view(shape) + b.view(shape)

    def conv(self, k, x, **how): g = lambda n: getattr(self, self.names[k + n]) if k + n in self.names else None; return (F.conv2d if x.dim() == 4 else F.conv1d)(x, g(".weight"), g(".bias"), **how)

    def forward(self, bank):
        """(1, T, 80). The steps of seedvc.Voice, but for the mean of every hundred frames: taken with a whole last piece, as DirectML wants it."""
        r, x = F.relu, bank.transpose(1, 2)[:, None]; x = r(self.norm("head.bn1", self.conv("head.conv1", x, padding=1)))
        for k in ("layer1.0", "layer1.1", "layer2.0", "layer2.1"):
            k, s = "head." + k, (2 if k[-1] == "0" else 1, 1); y = self.norm(k + ".bn2", self.conv(k + ".conv2", r(self.norm(k + ".bn1", self.conv(k + ".conv1", x, stride=s, padding=1))), padding=1))
            x = r(y + (self.norm(k + ".shortcut.1", self.conv(k + ".shortcut.0", x, stride=s)) if k + ".shortcut.0.weight" in self.names else x))
        x = r(self.norm("head.bn2", self.conv("head.conv2", x, stride=(2, 1), padding=1))).flatten(1, 2); x = r(self.norm("tdnn.nonlinear.batchnorm", self.conv("tdnn.linear", x, stride=2, padding=2)))
        for b, (n, gap) in enumerate(((12, 1), (24, 2), (16, 2)), 1):
            for j in range(1, n + 1):
                k = f"block{b}.tdnnd{j}."; y = r(self.norm(k + "nonlinear2.batchnorm", self.conv(k + "linear1", r(self.norm(k + "nonlinear1.batchnorm", x)))))
                near = y.unflatten(2, (-1, 100)).mean(3, keepdim=True).expand(-1, -1, -1, 100).flatten(2); x = torch.cat([x, self.conv(k + "cam_layer.linear_local", y, padding=gap, dilation=gap) * torch.sigmoid(self.conv(k + "cam_layer.linear2", r(self.conv(k + "cam_layer.linear1", y.mean(2, keepdim=True) + near))))], 1)
            x = self.conv(f"transit{b}.linear", r(self.norm(f"transit{b}.nonlinear.batchnorm", x)))
        x = r(self.norm("out_nonlinear.batchnorm", x)); m = x.mean(2, keepdim=True); d = torch.sqrt((x - m).square().sum(2) / (x.shape[2] - 1)); return self.norm("dense.nonlinear.batchnorm", self.conv("dense.linear", torch.cat([m[..., 0], d], 1)[..., None])[..., 0])


class Guiding(nn.Module):
    """What is said (1, T, 768), laid over the frames of the spectrogram already, and the place of the pitch in the table, between two steps (1, T) -> (1, T, 768)."""
    def __init__(self):
        super().__init__(); self.net = seedvc.load("cpu")[1].float()

    def forward(self, said, note):
        g = self.net; j = torch.floor(note); v = (note - j)[..., None]; j = j.long(); return g.net((g.into(said) + g.notes(j) * (1 - v) + g.notes(j + 1) * v).transpose(1, 2)).transpose(1, 2)


class Walking(nn.Module):
    """One question to the network: which way from here? x, known (1, T, 128), said (1, T, 768), voice (1, 192), t (1,); with a window also seen (1, T, 51 or 128)"""
    def __init__(self, seen=0):
        super().__init__(); self.net = seedvc.load("cpu", seen)[0].float()

    def forward(self, x, known, said, voice, t, *seen):
        return self.net(x, known, said, voice, t, None, *seen)


class Judging(nn.Module):
    """Rows of the spectrogram of a recording (1, T, 128) -> how many dB each point is likely to be from the good one (doctor.py)."""
    def __init__(self): super().__init__(); self.net = doctor.load()

    def forward(self, look): return self.net(look)


def official(name):
    """The tensors of the official file under the names that Source/Weights gives them."""
    if "tensors" in FILES[name]: return FILES[name]["tensors"]
    if name == "whisper": return vocoder.safetensors(whisper.DIR / "model.safetensors")
    if name == "fcpe": return {"model." + k: v for k, v in torch.load(vocoder.PRE / "fcpe/fcpe.pt", map_location="cpu", weights_only=True)["model"].items()}
    if name == "crepe": return torch.load(vocoder.PRE / "crepe/full.pth", map_location="cpu", weights_only=True)
    if name == "campplus": return {k: v.detach() for k, v in torch.load(vocoder.PRE / "campplus/campplus_cn_common.bin", map_location="cpu", weights_only=True).items()}
    if name in ("guide", "walker"): return {f"net.{a}.{k}": v for a, t in torch.load(vocoder.PRE / "seedvc/svc_44k_v2.pth", map_location="cpu", weights_only=True)["net"].items() if isinstance(t, dict) for k, v in ((k, v.detach()) for k, v in t.items() if torch.is_tensor(v))}
    if name in ("hubert", "contentvec"):
        return torch.load(vocoder.PRE / {"hubert": "hubert_base"}.get(name, name) / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if name == "bigvgan":
        return {"generator." + k: v for k, v in torch.load(vocoder.PRE / "bigvgan_44k_512/bigvgan_generator.pt", map_location="cpu", weights_only=True)["generator"].items()}
    return torch.load(vocoder.PRE / "rmvpe/rmvpe.pt", map_location="cpu", weights_only=True)


FILES = {
    "hubert": dict(file="pytorch_model.bin", page="https://huggingface.co/facebook/hubert-base-ls960", url="https://huggingface.co/facebook/hubert-base-ls960/resolve/main/pytorch_model.bin", bytes=377569754,
                   sha256="062249fffb353eab67547a2fbc129f7c31a2f459faf641b19e8fb007cc5c48ad", licence="Apache-2.0", net=Content, given="sound", got="content", steps={"sound": {1: "samples"}, "content": {1: "vectors"}}),
    "contentvec": dict(file="pytorch_model.bin", page="https://huggingface.co/lengyue233/content-vec-best", url="https://huggingface.co/lengyue233/content-vec-best/resolve/main/pytorch_model.bin", bytes=378342945,
                       sha256="d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e", licence="MIT, as its page states", net=Phones, given="sound", got="phones", steps={"sound": {1: "samples"}, "phones": {1: "vectors"}}),
    "bigvgan": dict(file="bigvgan_generator.pt", page="https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x", url="https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x/resolve/main/bigvgan_generator.pt", bytes=489041291,
                    sha256="d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357", licence="MIT", net=Sound, given="mel", got="sound", steps={"mel": {2: "frames"}, "sound": {1: "samples"}}),
    "rmvpe": dict(file="rmvpe.pt", page="https://huggingface.co/lj1995/VoiceConversionWebUI", url="https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt", bytes=181184272,
                  sha256="6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193", licence="MIT, as its page states", net=Pitch, given="mel", got="pitch", steps={"mel": {2: "frames"}, "pitch": {1: "frames"}}),
    "fcpe": dict(file="DDSP_200k.pt", page="https://huggingface.co/ChiTu/FCPE", url="https://huggingface.co/ChiTu/FCPE/resolve/aeec888cd3eecd9a350945205a86340ef9293548/DDSP_200k.pt", bytes=43362881,
                 sha256="8544427eebbf2baef6213cc9a05057e46961617a8e5bd96975a0d42da6a09059", licence="CC BY-NC-SA 4.0, not for commercial use", net=Fast, given="mel", got="pitch", steps={"mel": {1: "frames"}, "pitch": {1: "frames"}}),
    "crepe": dict(file="full.pth", page="https://github.com/maxrmorrison/torchcrepe", url="https://raw.githubusercontent.com/maxrmorrison/torchcrepe/745670a18bf8c5f1a2f08c910c72433badde3e08/torchcrepe/assets/full.pth", bytes=88991291,
                  sha256="133225604dedd2e4005f8bbd1bd0a2ec073ba8b7a6cd31ff6d5edbbfa3539986", licence="MIT", net=Moments, given="moments", got="pitch", steps={"moments": {0: "moments"}, "pitch": {0: "moments"}}),
    "whisper": dict(file="model.safetensors", page="https://huggingface.co/openai/whisper-small", url="https://huggingface.co/openai/whisper-small/resolve/main/model.safetensors", bytes=966995080,
                    sha256="1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b", licence="Apache-2.0", net=Words, given="mel", got="words", steps={}, rows=24),
    "campplus": dict(file="campplus_cn_common.bin", page="https://huggingface.co/funasr/campplus", url="https://huggingface.co/funasr/campplus/resolve/main/campplus_cn_common.bin", bytes=28036335,
                     sha256="3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8", licence="Apache-2.0", net=Who, given="bank", got="who", steps={"bank": {1: "frames"}}),
    "guide": dict(file="DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth", page="https://huggingface.co/Plachta/Seed-VC", url="https://huggingface.co/Plachta/Seed-VC/resolve/main/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth", bytes=820865494,
                  sha256="42aef93ffe65857c840d270252fa040f7ba04514945ec460f3ac1ac2a96de684", licence="GPL-3.0", net=Guiding, given=("said", "note"), got="told", steps={"said": {1: "frames"}, "note": {1: "frames"}, "told": {1: "frames"}}),
    "walker": dict(file="DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth", page="https://huggingface.co/Plachta/Seed-VC", url="https://huggingface.co/Plachta/Seed-VC/resolve/main/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth", bytes=820865494,
                   sha256="42aef93ffe65857c840d270252fa040f7ba04514945ec460f3ac1ac2a96de684", licence="GPL-3.0", net=Walking, given=("x", "known", "said", "voice", "t"), got="way", steps={k: {1: "frames"} for k in ("x", "known", "said", "way")})}


APPLIO = "https://huggingface.co/IAHispano/Applio/resolve/fa013c74c160d5d9964da9b128b0485f3312a105/Resources/embedders/"
EARS = {  # networks of the shape of ContentVec that people have trained voices with: the graph is the same, the numbers are others. {name: (folder of the laboratory, page, address, bytes, fingerprint, licence)}
    "spin": ("spin", "https://huggingface.co/IAHispano/Applio", APPLIO + "spin/pytorch_model.bin", 378356791, "057f12bfda54e2d486d86a52a3beb2a07c96a888bc6ac0c382c12ac18dbd500c", "MIT, as the page of Applio states"),
    "spin_v2": ("spin_v2", "https://huggingface.co/dr87/spinv2_rvc", APPLIO + "spin-v2/pytorch_model.bin", 378356791, "9a9ac0be326057b17607a988be497793817f8274e987cf691a1b61192510f823", "MIT"),
    "hubert_zh": ("hubert_zh", "https://huggingface.co/TencentGameMate/chinese-hubert-base", "https://huggingface.co/TencentGameMate/chinese-hubert-base/resolve/fce0375452b1dd6c080ac3248d423d4d037bc831/pytorch_model.bin", 377552987, "2fefccd26c2794a583b80f6f7210c721873cb7ebae2c1cde3baf9b27855e24d8", "MIT"),
    "hubert_ja": ("hubert_ja", "https://huggingface.co/rinna/japanese-hubert-base", APPLIO + "japanese_hubert_base/pytorch_model.bin", 377554841, "6c023ccb71e4c2b5a324c94fc5ebe12403d3081c5f370df229892419996fd113", "Apache-2.0"),
    "hubert_ko": ("hubert_ko", "https://huggingface.co/team-lucid/hubert-base-korean", "https://huggingface.co/team-lucid/hubert-base-korean/resolve/e4d80ff0b7ae7701be69f2f3375316b1c10c4294/pytorch_model.bin", 377554841, "931f6232879f8eadf7dbd9e00e1fa4cac61ad269af89d509b2ed75009b1a02c5", "Apache-2.0")}


def ears():
    """Beside contentvec.onnx, whose weights and table stay as they are: a graph for voices of version 1 (contentvec_old), both in 16 bits for cards, and for the other networks nothing but a table and a check."""
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper
    there, x = audio.ROOT / "ML/exports/large", example("contentvec"); pieces = [l.split("\t") for l in (OUT / "contentvec.txt").read_text(encoding="utf-8").splitlines() if l.split("\t")[0] in ("copy", "norm")]
    base = onnx.load(str(OUT / "contentvec.onnx"), load_external_data=False); at = {i.name: ({e.key: e.value for e in i.external_data}, list(i.dims)) for i in base.graph.initializer if i.external_data}; by_place = {int(p[1]): p for p in pieces}; F_ = FILES["contentvec"]
    head = lambda size, given, out, f: ["zygote weights 1"] + [f"{k}\t{f[k]}" for k in ("file", "page", "url", "bytes", "sha256", "licence")] + [f"size\t{size}", "input\tsound\t" + " ".join(map(str, given.shape)), "output\tphones\t" + " ".join(map(str, out.shape))]
    def write(m, light, name, own):
        """own: {weight: place} of what does not lie in contentvec.weights"""
        whole = audio.ROOT / f"ML/exports/{name}_whole.onnx"; net = LightEar(m) if light else m
        with torch.no_grad(): torch.onnx.export(net, (x,), str(whole), input_names=["sound"], output_names=["phones"], dynamic_axes={"sound": {1: "samples"}, "phones": {1: "vectors"}}, opset_version=17, dynamo=False, do_constant_folding=False, training=torch.onnx.TrainingMode.PRESERVE)
        g = onnx.load(str(whole)); whole.unlink(); casts = []
        for i in list(g.graph.initializer):
            n = i.name.removeprefix("m."); size = 4 * int(np.prod(i.dims))
            if n in at: place, file = int(at[n][0]["offset"]), "contentvec"; assert at[n][1] == list(i.dims), n
            elif n in own: place, file = own[n], "contentvec_old"
            else: assert size <= 4 * SMALL, n; continue
            if i.data_type == onnx.TensorProto.FLOAT16:
                w = onnx.TensorProto(name=i.name + "_32", data_type=onnx.TensorProto.FLOAT, dims=list(i.dims)); outside(w, place, size, file, False); g.graph.initializer.append(w); g.graph.initializer.remove(i); casts.append(onnx.helper.make_node("Cast", [w.name], [i.name], to=onnx.TensorProto.FLOAT16))
            else: outside(i, place, size, file, False)
        [g.graph.node.insert(k, c) for k, c in enumerate(casts)]; [n.ClearField("doc_string") for n in g.graph.node]; g.producer_name = "ZYGOTE VOICE"; f = name + (".live.card.onnx" if light else ".onnx"); onnx.save(g, str(OUT / f)); (there / f).write_bytes((OUT / f).read_bytes()); return f
    run = lambda f, v: ort.InferenceSession(str(there / f), providers=["CPUExecutionProvider"]).run(None, {"sound": v.numpy()})[0]
    far = lambda f, want: print(f"{f}: {(OUT / f).stat().st_size / 1e3:.0f} KB, {float(np.sqrt(np.mean((run(f, x) - want) ** 2) / np.mean(want ** 2))):.1e} away", flush=True)
    m = Phones().eval().requires_grad_(False); want = m(x).numpy(); far(write(m, True, "contentvec", {}), want)
    own = {"final_proj.weight": 0, "final_proj.bias": -(-4 * 768 * 256 // 4096) * 4096}; m = OldPhones().eval().requires_grad_(False); want = m(x); size = own["final_proj.bias"] + 4096; w = np.zeros(size, np.uint8)
    for n, a in own.items(): b = dict(m.named_parameters())[n].numpy(); w[a: a + b.nbytes] = np.frombuffer(b.tobytes(), np.uint8)
    w.tofile(there / "contentvec_old.weights"); f = write(m, False, "contentvec_old", own); far(f, want.numpy())
    (OUT / "contentvec_old.txt").write_text("\n".join(head(size, x, want, F_) + [f"copy\t{a}\t{dict(m.named_parameters())[n].numel()}\t{n}" for n, a in own.items()]) + "\n", encoding="utf-8"); np.concatenate([x.numpy().ravel(), want.numpy().ravel()]).astype(np.float32).tofile(OUT / "contentvec_old.check"); far(write(m, True, "contentvec_old", own), want.numpy())
    for name, (folder, page, url, size, sha, licence) in EARS.items():
        t = torch.load(vocoder.PRE / folder / "pytorch_model.bin", map_location="cpu", weights_only=True); new = lambda k: k.replace("weight_g", "parametrizations.weight.original0").replace("weight_v", "parametrizations.weight.original1") if k not in t else k
        lines = [[*p[:-(2 if p[0] == "norm" else 1)], *(new(k) for k in p[-(2 if p[0] == "norm" else 1):])] for p in pieces]; assert all(l[-1] in t and t[l[-2] if l[0] == "norm" else l[-1]].numel() == int(l[2]) for l in lines), name
        m = Phones().eval().requires_grad_(False); m.net = hubert.load(folder, "cpu"); want = m(x); whole = int(next(l.split("\t")[1] for l in (OUT / "contentvec.txt").read_text(encoding="utf-8").splitlines() if l.startswith("size")))
        (OUT / f"{name}.txt").write_text("\n".join(head(whole, x, want, dict(file="pytorch_model.bin", page=page, url=url, bytes=size, sha256=sha, licence=licence)) + ["\t".join(l) for l in lines]) + "\n", encoding="utf-8")
        np.concatenate([x.numpy().ravel(), want.numpy().ravel()]).astype(np.float32).tofile(OUT / f"{name}.check"); print(f"{name}: table and check, loudest {float(want.abs().max()):.2f}", flush=True)


PACK = ("walker", "guide", "whisper", "campplus")
TWIN = {"restorer": "walker", "restorer_guide": "guide", "restorer_ear": "whisper", "restorer_told": "whisper"}  # the same networks once more, with what they have learnt about bad recordings
JUDGE = dict(net=Judging, given="look", got="away", steps={"look": {1: "frames"}, "away": {1: "frames"}})  # says what is ruined: ours, 5 MB


def pack(run, twin=None, ear=None, reader=None, called=None):
    """One file instead of three official ones: Seed-VC with our lessons (GPL-3.0), the listening half of Whisper small and CAMPPlus (Apache-2.0). The graphs stay as they are; the
    tables and the checks are made anew for the numbers of this file. twin: a run that has learnt to mend bad recordings; its two networks go along. ear: a run of
    tools/heal_words.py: what the twin is told about the words comes from there; the voices keep the published one, which hears more of a mood. reader: a run of tools/tell_words.py, the ear with the text
    in its hand. It only works where there is a text: without one the other hears exactly what it has always heard. called: the name of the file, natural_<called>.safetensors, in place of that of the run; numbers that
    are others need a name that is another."""
    import json, struct
    names = PACK + ((*(k for k in TWIN if dict(restorer_ear=ear, restorer_told=reader).get(k, True)), "doctor") if twin else ()); second = torch.load(data.audio.ROOT / f"ML/runs/{twin}/seedvc.pt", map_location="cpu", weights_only=True) if twin else {}
    if twin: FILES.update({k: FILES[v] for k, v in TWIN.items()} | dict(doctor=JUDGE))
    for name, r in (("walker", run), ("restorer", twin)):  # some have a window
        if r and (n := seedvc.sees(r)): w = FILES[name]; FILES[name] = w | dict(net=lambda n=n: Walking(n), given=(*w["given"], "seen"), steps=w["steps"] | dict(seen={1: "frames"}), seen=n)
    from .tune import terms; asked = terms(None, *filter(None, (run, twin, ear, reader))); learnt_from = f"; learnt in part from {', '.join(asked)}" if asked else ""
    half, there = {}, data.audio.ROOT / f"ML/exports/natural_{called or run}.safetensors"; learnt = torch.load(data.audio.ROOT / f"ML/runs/{run}/seedvc.pt", map_location="cpu", weights_only=True)
    ears = {n: torch.load(data.audio.ROOT / f"ML/runs/{r}/{f}.pt", map_location="cpu", weights_only=True) for n, r, f in (("restorer_ear", ear, "words"), ("restorer_told", reader, "told")) if r}
    if reader: FILES["restorer_told"] = FILES["whisper"] | dict(net=Telling, given=("mel", "code", "when", "last", "sure"), letters=told.LETTERS)
    for name in names:
        m = FILES[name]["net"](); own = ears[name] if name in ears else (second if name in TWIN else learnt).get(TWIN.get(name, name), {})
        for k, v in m.named_parameters(): short = k.removeprefix("net."); half[f"{name}.{k}"] = (own[short] if short in own else v.detach()).half().contiguous()
    head, at = {"__metadata__": {"made of": f"Seed-VC (Plachta, GPL-3.0), refined for ZYGOTE VOICE ({run}); Whisper small (OpenAI, Apache-2.0){', once more as it hears through damage' if ear else ''}{', and as it hears with the text in its hand' if reader else ''}; CAMPPlus (3D-Speaker, Apache-2.0){learnt_from}", "licence": "GPL-3.0" + learnt_from}}, 0
    for k, v in half.items(): head[k] = dict(dtype="F16", shape=list(v.shape), data_offsets=[at, at + 2 * v.numel()]); at += 2 * v.numel()
    text = json.dumps(head).encode(); text += b" " * (-len(text) % 8)
    with open(there, "wb") as f: f.write(struct.pack("<Q", len(text)) + text); [f.write(v.numpy().tobytes()) for v in half.values()]
    h = hashlib.sha256()
    with open(there, "rb") as f:
        while b := f.read(1 << 24): h.update(b)
    print(f"{there.name}: {len(half)} tensors, {there.stat().st_size / 1e6:.0f} MB, {h.hexdigest()}", flush=True)
    for name in names:
        net = FILES[name]["net"]
        def ours(net=net, name=name):
            m = net()
            with torch.no_grad(): [v.copy_(half[f"{name}.{k}"].float()) for k, v in m.named_parameters()]
            return m
        FILES[name] = FILES[name] | dict(file=there.name, page="https://github.com/ZygoteCode/ZYGOTE-VOICE", url=RELEASE + there.name, bytes=there.stat().st_size, sha256=h.hexdigest(), licence="GPL-3.0 (Seed-VC, refined); Apache-2.0 (Whisper, CAMPPlus)" + learnt_from, net=ours, half=True, tensors={k: v for k, v in half.items() if k.startswith(name + ".")}); make(name)


def example(name, seen=0, letters=0):
    """Something that sounds like a voice, made of nothing but formulas: the check answers are computed from it."""
    if letters: i = torch.arange(letters).float()[None]; on = (i < 200).float(); return example("whisper"), on * (2 + i % 27), on * 0.13 * i, on * 0.12, on * (0.5 + 0.4 * torch.cos(i))
    name = TWIN.get(name, name)
    if name in ("hubert", "contentvec"):
        t = np.arange(16000) / 16000
        f = 140 * 2 ** (0.2 * np.sin(2 * np.pi * 1.3 * t))
        p = 2 * np.pi * np.cumsum(f) / 16000
        x = sum(np.sin(k * p) / k * np.exp(-((k * f - 700) / 900) ** 2) for k in range(1, 40)) + 0.01 * np.sin(1e4 * np.sin(3e3 * t))
        return torch.from_numpy(0.2 * x[None].astype(np.float32))
    wave = lambda T, n, a, b, up=1.0: torch.from_numpy((up * np.cos(2 * np.pi * (np.arange(n)[None, None] / a + np.arange(T)[None, :, None] / b)) * np.exp(-np.arange(n) / n)[None, None]).astype(np.float32))  # (1, T, n)
    if name == "whisper": return (0.4 * wave(3000, 80, 9.0, 57.0) + 0.1 * wave(3000, 80, 3.3, 411.0)).transpose(1, 2)
    if name == "fcpe": return wave(64, 128, 9.0, 17.0, 2.5) - 5
    if name == "crepe": t = np.arange(1024) / 16000; f = 110 * 2 ** (np.arange(8) / 5)[:, None]; x = np.sin(2 * np.pi * f * t) + 0.5 * np.sin(4 * np.pi * f * t + 1) + 0.2 * np.sin(6 * np.pi * f * t + 2); return torch.from_numpy(((x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True, ddof=1)).astype(np.float32))
    if name == "campplus": return 2 * wave(400, 80, 11.0, 23.0) + wave(400, 80, 4.1, 140.0)
    if name == "doctor": return wave(64, 128, 9.0, 17.0, 2.5) - 5
    if name == "guide": return wave(64, 768, 31.0, 19.0), torch.from_numpy((120 + 60 * np.sin(np.arange(64) / 9.0)).astype(np.float32))[None]
    if name == "walker": return wave(64, 128, 7.0, 13.0), wave(64, 128, 9.0, 17.0, 2.5) - 3, wave(64, 768, 41.0, 11.0, 0.7), wave(1, 192, 13.0, 9.0, 1.5)[0], torch.tensor([0.35]), *([wave(64, seen, 5.0, 8.0)] if seen else [])
    n, T = 128, 32
    b, t = np.arange(n)[None, :, None], np.arange(T)[None, None]
    x = -2.5 + 2.5 * np.cos(2 * np.pi * (b / 9 + t / 17)) - 0.02 * b
    return torch.from_numpy(x.astype(np.float32))


def key(a):
    a = np.ascontiguousarray(a, np.float32)
    return a.shape, hashlib.sha256(a.tobytes()).hexdigest()


def recipes(tensors, wanted):
    """For every weight of the graph the tensor of the official file that it is: as it stands, or a direction and a length (weight normalisation)."""
    known = {}
    for k, v in tensors.items():
        if v.is_floating_point():
            known.setdefault(key(v.float().numpy()), dict(op="copy", tensors=[k]))
            if k.endswith("weight_g"):
                d = tensors[k[:-1] + "v"].float(); g = v.float()
                axis = next((i for i, n in enumerate(g.shape) if n > 1), 0)
                w = d * g / d.norm(dim=[i for i in range(d.ndim) if i != axis], keepdim=True)
                known[key(w.numpy())] = dict(op="norm", tensors=[k[:-1] + "v", k], axis=axis)
                x = d * g / d.flatten(1).norm(dim=1).view(-1, *[1] * (d.ndim - 1)) if axis == 0 else w
                known[key(x.numpy())] = dict(op="norm", tensors=[k[:-1] + "v", k], axis=axis)
    out, lost = [], []
    for n, a in wanted.items():
        r = known.get(key(a))
        (out if r else lost).append(dict(name=n, shape=list(a.shape), **r) if r else n)
    return out, lost


class Halved(nn.Module):
    """The same network in 16 bits; what goes in and comes out stays in 32."""
    def __init__(self, m): super().__init__(); self.m = m.half()

    def forward(self, *x): return self.m(*(v.half() if v.is_floating_point() and not (k and getattr(self.m, "exact", False)) else v for k, v in enumerate(x))).float()


def outside(i, at, size, name, half):
    """Takes the numbers of an initializer out of the graph: they lie in the file of the weights."""
    import onnx
    i.ClearField("raw_data"); i.ClearField("float_data"); i.ClearField("int32_data"); i.data_location = onnx.TensorProto.EXTERNAL; i.data_type = onnx.TensorProto.FLOAT16 if half else onnx.TensorProto.FLOAT; del i.external_data[:]
    for k, v in (("location", name + ".weights"), ("offset", str(at)), ("length", str(size))): e = i.external_data.add(); e.key, e.value = k, v


def for_cards(name, m, x, given, F_, where):
    """The graph that graphics cards use: the same weights, reckoned with in 16 bits."""
    import onnx
    whole = data.audio.ROOT / f"ML/exports/{name}_card.onnx"
    with torch.no_grad(): torch.onnx.export(Halved(m), x, str(whole), input_names=list(given), output_names=[F_["got"]], dynamic_axes=F_["steps"], opset_version=17, dynamo=False, do_constant_folding=False, training=torch.onnx.TrainingMode.PRESERVE)
    g = onnx.load(str(whole)); whole.unlink(); left = []
    for i in g.graph.initializer:
        r = where.get(i.name.removeprefix("m."))
        if r: outside(i, r["at"], 2 * int(np.prod(i.dims)), name, True)
        elif int(np.prod(i.dims)) > SMALL: left.append((i.name, list(i.dims)))
    for n in g.graph.node: n.ClearField("doc_string")
    g.producer_name = "ZYGOTE VOICE"; onnx.save(g, str(OUT / f"{name}.card.onnx")); print(f"{name}: a graph of its own for cards, {(OUT / f'{name}.card.onnx').stat().st_size / 1e3:.0f} KB, with numbers of its own: {left}")


def lighter(name):
    """A graph for cards that reckons in 16 bits, for a network whose official weights are laid down with 32: they are made numbers of 16 bits once, when the graph is opened. The table and the weights stay
    as they are. Only for the short pieces of the live engine: DirectML gives nonsense with it for 262,144 samples and more"""
    import onnx
    from onnx import numpy_helper
    F_ = FILES[name]; m = F_["net"]().eval().requires_grad_(False); x = example(name); given = [F_["given"]]; whole = data.audio.ROOT / f"ML/exports/{name}_card.onnx"
    with torch.no_grad(): torch.onnx.export(Halved(m), (x,), str(whole), input_names=given, output_names=[F_["got"]], dynamic_axes=F_["steps"], opset_version=17, dynamo=False, do_constant_folding=False, training=torch.onnx.TrainingMode.PRESERVE)
    g = onnx.load(str(whole)); whole.unlink(); old = onnx.load(str(OUT / f"{name}.onnx"), load_external_data=False); at = {i.name: ({e.key: e.value for e in i.external_data}, list(i.dims)) for i in old.graph.initializer if i.external_data}; casts, same = [], {}
    for i in list(g.graph.initializer):
        n = i.name.removeprefix("m."); a = numpy_helper.to_array(i)
        if n in at:
            place, dims = at.pop(n); assert dims == list(i.dims); w = onnx.TensorProto(name=i.name + "_32", data_type=onnx.TensorProto.FLOAT, dims=dims); outside(w, int(place["offset"]), int(place["length"]), name, False); g.graph.initializer.append(w); g.graph.initializer.remove(i); casts.append(onnx.helper.make_node("Cast", [w.name], [i.name], to=onnx.TensorProto.FLOAT16))
        elif (k := (tuple(i.dims), i.data_type, a.tobytes())) in same: same[k].append(i.name); g.graph.initializer.remove(i)
        else: same[k] = [i.name]
    twin = {b: v[0] for v in same.values() for b in v[1:]}; assert not at, f"weights that the light graph does not use: {list(at)[:3]}"
    for n in g.graph.node:
        n.ClearField("doc_string")
        for k, v in enumerate(n.input):
            if v in twin: n.input[k] = twin[v]
    [g.graph.node.insert(k, c) for k, c in enumerate(casts)]; g.producer_name = "ZYGOTE VOICE"; onnx.save(g, str(OUT / f"{name}.live.card.onnx")); print(f"{name}: a graph in 16 bits for cards, {(OUT / f'{name}.live.card.onnx').stat().st_size / 1e3:.0f} KB, {len(casts)} weights made smaller when it is opened")


def make(name):
    import onnx
    import onnxruntime as ort
    from onnx import numpy_helper
    F_ = FILES[name]
    m = F_["net"]().eval().requires_grad_(False)
    x = example(name, F_.get("seen", 0), F_.get("letters", 0)); x = x if isinstance(x, tuple) else (x,); given = F_["given"] if isinstance(F_["given"], tuple) else (F_["given"],)
    OUT.mkdir(parents=True, exist_ok=True)
    whole = data.audio.ROOT / f"ML/exports/{name}_whole.onnx"
    with torch.no_grad():
        want = m(*x)
        # Nothing folded: every weight keeps its own name and its own shape; the runtime folds what it likes when it opens the graph.
        torch.onnx.export(m, x, str(whole), input_names=list(given), output_names=[F_["got"]], dynamic_axes=F_["steps"], opset_version=17, dynamo=False, do_constant_folding=False, training=torch.onnx.TrainingMode.PRESERVE)
    g = onnx.load(str(whole))
    first, same = {}, {}  # equal constants (the filters of the activations) are kept once
    for i in list(g.graph.initializer):
        k = (tuple(i.dims), i.data_type, numpy_helper.to_array(i).tobytes())
        if k in first and i.name.split(".")[-1] == "h":
            same[i.name] = first[k]; g.graph.initializer.remove(i)
        else:
            first.setdefault(k, i.name)
    for n in g.graph.node:
        for k, v in enumerate(n.input):
            if v in same:
                n.input[k] = same[v]
    big = {i.name: numpy_helper.to_array(i) for i in g.graph.initializer if int(np.prod(i.dims)) > SMALL}
    table, ours = recipes(official(name), big)
    print(f"{name}: {len(big)} large tensors, {len(table)} of the official file, ours: {[(n, big[n].shape) for n in ours]}")
    assert sum(big[n].size for n in ours) < 3e5, "a weight of others would lie in the graph"
    at = 0
    where, half = {r["name"]: r for r in table}, bool(F_.get("half"))
    for i in g.graph.initializer:
        r = where.get(i.name)
        if r is None:
            continue
        size = (2 if half else 4) * int(np.prod(i.dims))
        r["at"] = at
        outside(i, at, size, name, half)
        at += -(-size // 4096) * 4096  # whole pages: the runtime maps the file into memory
    if half:  # for the processor every one of them is made a number of 32 bits again, once, when the graph is opened
        for n in g.graph.node:
            for k, v in enumerate(n.input):
                if v in where: n.input[k] = v + "_32"
        for k, r in enumerate(table): g.graph.node.insert(k, onnx.helper.make_node("Cast", [r["name"]], [r["name"] + "_32"], to=onnx.TensorProto.FLOAT))
    for n in g.graph.node:
        n.ClearField("doc_string")
    g.producer_name = "ZYGOTE VOICE"
    onnx.save(g, str(OUT / f"{name}.onnx"))
    if half: for_cards(name, F_["net"]().eval().requires_grad_(False), x, given, F_, where)
    # the numbers laid down as the plug-in will lay them down, and the graph run on them
    weights = np.zeros(at, np.uint8)
    for r in table:
        a = np.ascontiguousarray(big[r["name"]], np.float16 if half else np.float32)
        weights[r["at"]: r["at"] + a.nbytes] = np.frombuffer(a.tobytes(), np.uint8)
    there = data.audio.ROOT / "ML/exports/large"; there.mkdir(parents=True, exist_ok=True)
    weights.tofile(there / f"{name}.weights"); (there / f"{name}.onnx").write_bytes((OUT / f"{name}.onnx").read_bytes())
    o = ort.SessionOptions(); o.intra_op_num_threads = 3
    got = ort.InferenceSession(str(there / f"{name}.onnx"), o, providers=["CPUExecutionProvider"]).run(None, {k: v.numpy() for k, v in zip(given, x)})[0]
    worst = float(np.abs(got - want.numpy()).max())
    want = want[:, : F_.get("rows")]  # the first rows of a long answer are enough for the check
    if half: (there / f"{name}.card.onnx").write_bytes((OUT / f"{name}.card.onnx").read_bytes()); c = ort.InferenceSession(str(there / f"{name}.card.onnx"), o, providers=["CPUExecutionProvider"]).run(None, {k: v.numpy() for k, v in zip(given, x)})[0]; print(f"{name}: in 16 bits {float(np.abs(c[:, : F_.get('rows')] - want.numpy()).max()):.1e} away")
    lines = ["zygote weights 1"] + [f"{k}\t{F_[k]}" for k in ("file", "page", "url", "bytes", "sha256", "licence")] + [f"size\t{at}"] + [f"input\t{k}\t" + " ".join(map(str, v.shape)) for k, v in zip(given, x)] + [f"output\t{F_['got']}\t" + " ".join(map(str, want.shape))]
    for r in table:
        n = int(np.prod(r["shape"]))
        lines.append(f"{'half' if half else 'copy'}\t{r['at']}\t{n}\t{r['tensors'][0]}" if r["op"] == "copy" else f"norm\t{r['at']}\t{n}\t{r['axis']}\t{r['tensors'][0]}\t{r['tensors'][1]}")
    (OUT / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.concatenate([*(v.numpy().ravel() for v in x), want.numpy().ravel()]).astype(np.float32).tofile(OUT / f"{name}.check")
    whole.unlink()
    print(f"{name}: graph {(OUT / f'{name}.onnx').stat().st_size / 1e3:.0f} KB, table {(OUT / f'{name}.txt').stat().st_size / 1e3:.0f} KB, weights {at / 1e6:.0f} MB; largest difference between PyTorch and ONNX Runtime {worst:.1e} (loudest answer {float(want.abs().max()):.2f})", flush=True)
    assert worst < 2e-3 * max(1.0, float(want.abs().max()))


if __name__ == "__main__":
    if sys.argv[1:2] == ["pack"]: pack(*sys.argv[2:7])
    elif sys.argv[1:2] == ["lighter"]: [lighter(n) for n in sys.argv[2:]]
    elif sys.argv[1:2] == ["ears"]: ears()
    else:
        for n in sys.argv[1:] or FILES: make(n)
