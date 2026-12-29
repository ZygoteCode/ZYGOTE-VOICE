"""PyTorch -> .zvn, the file the plug-in reads, and ONNX for everybody else. Every file carries frames with their answers: the plug-in works
them out again before it uses a network."""
import copy, json, struct, sys
from pathlib import Path
import numpy as np
import torch

from .net import CORE_REACH, EAR_REACH, CONTENT, PERF, Core, Listener
from .voice import Finish


def fnv(b):
    h = 14695981039346656037
    a = np.frombuffer(b, np.uint8)
    for v in a.tolist():
        h = ((h ^ v) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


class Rows:
    """A matrix in steps of one byte, with a step of its own for every row."""
    def __init__(self, w):
        w = w.detach().float().cpu().numpy()
        self.steps = np.maximum(np.abs(w).max(1), 1e-20).astype(np.float32) / 127
        self.bytes = np.round(w / self.steps[:, None]).astype(np.int8)
        self.size, self.rows = w.size, len(w)

    def values(self):
        return self.bytes.astype(np.float32) * self.steps[:, None]


def pack(description, tensors):
    """"ZVN2", length of the description, description, number of tensors, their lengths, their rows (0: floats), the numbers, FNV-1a."""
    text = json.dumps(description).encode()
    rows = [t.rows if isinstance(t, Rows) else 0 for t in tensors]
    k = len(tensors)
    out = [b"ZVN2", struct.pack("<I", len(text)), text, struct.pack("<I", k), struct.pack(f"<{k}I", *[t.size for t in tensors]), struct.pack(f"<{k}I", *rows)]
    for t in tensors:
        if isinstance(t, Rows):
            b = t.bytes.tobytes()
            out += [t.steps.tobytes(), b, bytes(-len(b) % 4)]
        else:
            out.append(np.ascontiguousarray(t, np.float32).tobytes())
    b = b"".join(out)
    return b + struct.pack("<Q", fnv(b))


def small(m):
    """The network as it will be in the plug-in: every large matrix but the common operator in steps of one byte."""
    m = copy.deepcopy(m)
    for n, p in m.named_parameters():
        if p.ndim == 2 and n.endswith("weight") and min(p.shape) >= 16 and not n.startswith("base"):
            p.data = torch.from_numpy(Rows(p).values())
    return m


def writers(compact):
    n = lambda t: t.detach().float().cpu().numpy().ravel()
    def lin(l, always_exact=False):
        return [Rows(l.weight) if compact and min(l.weight.shape) >= 16 and not always_exact else n(l.weight), n(l.bias)]
    def block(b, steer):
        r = [n(b.time), n(b.norm.g)] + lin(b.up) + lin(b.down) + [n(b.scale)]
        return r + lin(b.steer) if steer else r
    return n, lin, block


def core_tensors(m, compact):
    n, lin, block = writers(compact)
    t = lin(m.content) + lin(m.perf[0]) + lin(m.perf[2])
    for b in m.blocks:
        t += block(b, True)
    t += [n(m.norm.g)] + lin(m.features) + lin(m.base, True) + [n(h) for part in m.hold for h in part]
    i = m.identity
    t += lin(i.enter)
    for b in i.blocks:
        t += block(b, False)
    # The batch normalisation of the voice vector is a scale and a shift by now: they go into the last matrix.
    s = torch.rsqrt(i.even.running_var + i.even.eps)
    leave = i.leave.weight * s[:, None]
    return t + lin(i.look) + [Rows(leave) if compact else n(leave), n((i.leave.bias - i.even.running_mean) * s)]


def difference(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2) / np.mean(a ** 2)))


def core(m, path, name="", info=None, frames=64, compact=True, finish=None):
    """finish: see voice.py; None: the voices keep the calm of a mean."""
    m = m.float().cpu().eval()
    d = m.content.out_features
    torch.manual_seed(7)
    c, p, v = torch.randn(1, frames, CONTENT), torch.randn(1, frames, PERF), torch.randn(1, m.blocks[0].steer.in_features)
    with torch.no_grad():
        want = exact = m.phi(c, p, v)[0].numpy()
        if compact:
            want = small(m).phi(c, p, v)[0].numpy()
            print(f"steps of one byte change the features by {100 * difference(exact, want):.2f} %")
    text = dict(kind="core", name=name, width=d, features=m.features.out_features, voice=v.shape[1], identity_width=m.identity.enter.out_features, wide=m.blocks[0].up.out_features // d,
                ahead=[b.ahead for b in m.blocks], check_frames=frames, info=info or {})
    more = []
    if finish is not None:
        text.update(taps=finish.time.shape[-1], memory_amount=round(1000 * finish.amount), memory_reach=round(1000 * finish.reach))
        more = [t.detach().float().cpu().numpy().ravel() for t in (*finish.bands, *finish.time)]
        if finish.surface is not None:
            text.update(surface=finish.surface.shape[1])
            more.append(finish.surface.detach().float().cpu().numpy().ravel())
    b = pack(text, core_tensors(m, compact) + more + [torch.cat([c, p], -1)[0].numpy(), v[0].numpy(), want])
    Path(path).write_bytes(b)
    return len(b)


def stream(m, path, kind, inputs, name="", info=None, frames=64, compact=True):
    """A network from frames to frames (Source/DSP/Neural/FrameNet.h): m needs enter, blocks, norm and leave, and has one input of so many numbers."""
    m = m.float().cpu().eval()
    n, lin, block = writers(compact)
    torch.manual_seed(7)
    x = torch.randn(1, frames, inputs)
    with torch.no_grad():
        want = exact = m(x)[0].numpy()
        if compact:
            want = small(m)(x)[0].numpy()
            print(f"steps of one byte change the answers by {100 * difference(exact, want):.2f} %")
    t = lin(m.enter)
    for b in m.blocks:
        t += block(b, False)
    d = m.enter.out_features
    text = dict(kind=kind, name=name, width=d, wide=m.blocks[0].up.out_features // d, ahead=[b.ahead for b in m.blocks], check_frames=frames, info=info or {})
    b = pack(text, t + [n(m.norm.g)] + lin(m.leave) + [x[0].numpy(), want])
    Path(path).write_bytes(b)
    return len(b)


def listener(m, path, name="", info=None, frames=64, compact=True):
    return stream(m, path, "listener", Listener.INPUT, name, info, frames, compact)


class _Whole(torch.nn.Module):
    """A Mender with one input in place of two, and one answer: correction and doubt."""
    def __init__(self, m):
        super().__init__()
        self.enter = torch.nn.Linear(m.enter.in_features + m.slow.in_features, m.enter.out_features)
        self.enter.weight.data = torch.cat([m.enter.weight, m.slow.weight], 1).detach().float().cpu()
        self.enter.bias.data = (m.enter.bias + m.slow.bias).detach().float().cpu()
        self.blocks, self.norm, self.leave = m.blocks, m.norm, m.leave

    def forward(self, x):
        x = self.enter(x)
        for b in self.blocks:
            x = b(x)
        return self.leave(self.norm(x))


def mender(m, path, name="", info=None, frames=64, compact=True):
    w = _Whole(m)
    return stream(w, path, "mender", w.enter.in_features, name, info, frames, compact)


class _Features(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, content, performance, voice):
        return self.m.phi(content, performance, voice)


class _Vector(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, envelope, performance, content):
        return self.m.identity(envelope, performance, content, torch.ones_like(envelope[..., 0]))


def onnx(m, path):
    """The same networks for ONNX Runtime and other programs: a Listener as one file; a core as <name>.features.onnx (content, performance and
    voice vector to features), <name>.vector.onnx (reference to voice vector) and <name>.operator.npz (the common operator and the precision of
    its prior: the rest of a voice is a ridge regression, docs/mathematics/identity_operator.md). Every file is run once and compared."""
    import onnxruntime as ort
    m = m.float().cpu().eval()
    T = 50
    if isinstance(m, Listener):
        jobs = [(m, Path(path), (torch.randn(1, T, Listener.INPUT),), ["analysis"], ["content"])]
    else:
        c, p = torch.randn(1, T, CONTENT), torch.randn(1, T, PERF)
        jobs = [(_Features(m), Path(path).with_suffix(".features.onnx"), (c, p, torch.randn(1, m.blocks[0].steer.in_features)), ["content", "performance", "voice"], ["features"]),
                (_Vector(m), Path(path).with_suffix(".vector.onnx"), (torch.randn(1, T, 160), p, c), ["envelope", "performance", "content"], ["voice"])]
        np.savez(Path(path).with_suffix(".operator.npz"), weight=m.base.weight.detach().numpy(), bias=m.base.bias.detach().numpy(), precision=m.hold.detach().exp().numpy())
    for net, file, args, names, out in jobs:
        net.eval()
        dynamic = {n: {1: "frames"} for n, a in zip(names, args) if a.ndim == 3} | ({out[0]: {1: "frames"}} if out[0] != "voice" else {})
        with torch.no_grad():
            torch.onnx.export(net, args, str(file), input_names=names, output_names=out, dynamic_axes=dynamic, opset_version=17, dynamo=False)
            longer = tuple(torch.cat([a, a.flip(1)], 1) if a.ndim == 3 else a for a in args)
            want = net(*longer).numpy()
        got = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"]).run(None, {n: a.numpy() for n, a in zip(names, longer)})[0]
        worst = float(np.abs(got - want).max())
        print(f"{file.name}: {file.stat().st_size / 1e6:.1f} MB, largest difference in ONNX Runtime {worst:.1e}")
        assert worst < 2e-3


if __name__ == "__main__":
    s = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    facts = Path(sys.argv[1]).parent.name, dict(steps=s["step"], minutes=round(s["minutes"], 1))
    if s.get("kind") == "mender":
        from .restore import REACH, Mender
        m = Mender(s["shape"]["d"], REACH[s["shape"]["reach"]])
        m.load_state_dict(s["net"])
        print(mender(m, sys.argv[2], *facts), "bytes")
        sys.exit()
    if "features" not in s["shape"]:
        m = Listener(s["shape"]["d"], EAR_REACH[s["shape"]["reach"]])
        m.load_state_dict(s["net"])
        if sys.argv[2].endswith(".onnx"):
            onnx(m, sys.argv[2])
        else:
            print(listener(m, sys.argv[2], *facts), "bytes")
        sys.exit()
    m = Core(d=s["shape"]["d"], features=s["shape"]["features"], ahead=CORE_REACH[s["shape"]["reach"]])
    m.load_state_dict(s["net"])
    if sys.argv[2].endswith(".onnx"):
        onnx(m, sys.argv[2])
    else:
        print(core(m, sys.argv[2], *facts, finish=Finish.of(s["finish"], "cpu") if s.get("finish") else None), "bytes")
