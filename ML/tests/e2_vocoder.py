"""Copy synthesis with a frozen vocoder: the recording's own mel in, sound out. The ceiling of everything that goes through a mel."""
import sys, time
sys.path.insert(0, "ML"); sys.path.insert(0, "ML/tests")
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np, torch
from zvista import audio, measure, vocoder
import e1_ceiling

def read(c):
    kind, path, start = c
    x = audio.hum_free(audio.load(path, start=start, seconds=4))
    x = x / max(1e-6, np.abs(x).max()) * 0.5
    return kind, path.stem[:26], x[: len(x) // 512 * 512]

def judge(a):
    x, y = a
    return (*measure.pesq_estoi(x, y), measure.mel_distance(x, y))

if __name__ == "__main__":
    kinds = sys.argv[1:] or ["pupu"]
    torch.cuda.set_per_process_memory_fraction(0.6)
    with ThreadPoolExecutor(6) as ex:
        data = list(ex.map(read, e1_ceiling.cases()))
    mel = vocoder.Mel().cuda()
    for kind in kinds:
        m = vocoder.load(kind)
        print(kind, round(sum(p.numel() for p in m.parameters()) / 1e6, 2), "M weights")
        out, spent = [], 0.0
        with torch.inference_mode():
            m(mel(torch.tensor(data[0][2])[None].cuda()))
            for _, _, x in data:
                t0 = time.time()
                y = m(mel(torch.tensor(x)[None].cuda()))[0].cpu().numpy()
                spent += time.time() - t0
                out.append(y)
        with ProcessPoolExecutor(6) as ex:
            R = list(ex.map(judge, [(d[2], y) for d, y in zip(data, out)]))
        for k in ("speech", "italian", "singing"):
            a = np.mean([r for d, r in zip(data, R) if d[0] == k], axis=0)
            print(f"  {k:8s} PESQ {a[0]:.2f}  ESTOI {a[1]:.3f}  mel {a[2]:.2f} dB")
        print(f"  {sum(len(d[2]) for d in data) / 44100 / spent:.1f} x real time on the card, {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
