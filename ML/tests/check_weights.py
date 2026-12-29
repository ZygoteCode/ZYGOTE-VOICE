"""The reader of published weights in the plug-in against PyTorch: every tensor of the official files, number by number (CRC-32).
   python -m tests.check_weights   (inside ML/)"""
import subprocess, time, zlib
import torch

from zvista import data
from zvista.vocoder import PRE, safetensors


def flat(v, name=""):
    if torch.is_tensor(v):
        yield name, v
    elif isinstance(v, dict):
        for k, x in v.items():
            yield from flat(x, f"{name}.{k}" if name else str(k))


for f in ("hubert_base/pytorch_model.bin", "bigvgan_44k_512/bigvgan_generator.pt", "rmvpe/rmvpe.pt", "contentvec/pytorch_model.bin", "pupu_small/model.safetensors"):
    t0 = time.time()
    p = subprocess.run([str(data.LAB), "tensors", str(PRE / f)], capture_output=True, text=True)
    t1 = time.time()
    got = {l.split("|")[0]: l.split("|")[1:] for l in p.stdout.splitlines()}
    want = dict(flat(safetensors(PRE / f) if f.endswith("safetensors") else torch.load(PRE / f, map_location="cpu", weights_only=True)))
    bad = [n for n, t in want.items() if n not in got or got[n] != [",".join(map(str, t.shape)), f"{zlib.crc32(t.float().contiguous().numpy().tobytes()):08x}"]]
    print("ok   " if not bad and len(got) == len(want) and p.returncode == 0 else "WRONG", f, len(want), "tensors,", sum(t.numel() for t in want.values()), "numbers, read in", round(t1 - t0, 1), "s", bad[:3], p.stderr.strip()[:200])
