"""The caches for training: python -m zvista.prepare [pool ...]   (inside ML/)

vctk_same   the 24 sentences that every speaker of VCTK reads: real pairs for conversion
vctk        96 more sentences of each speaker
librivox    100 s of each of 719 readers in 17 languages, Italian included
aishell3    Mandarin; tsp: Harvard sentences (partly the same for several speakers); vocalset: singing exercises
gtsinger    songs in nine languages by 20 singers, with techniques and spoken versions (tools/gtsinger_get.py)
emozionalmente   Italian sentences with seven emotions by 417 grown-up actors (Zenodo 12616095, CC BY 4.0); up to 8 kHz only"""
import re, sys
import torch
from . import data

HELD = 96


def lists():
    out = {k: [] for k in ("vctk_same", "vctk", "librivox", "aishell3", "tsp", "vocalset", "gtsinger", "emozionalmente")}
    count = {}
    for r in data.recordings():
        if r["corpus"] == "vctk":
            if int(re.search(r"_(\d+)_mic", r["path"]).group(1)) <= 24:
                out["vctk_same"].append(r)
            else:
                k = r["speaker"]
                count[k] = count.get(k, 0) + 1
                if count[k] <= HELD:
                    out["vctk"].append(r)
        elif r["corpus"] == "librivox":
            out["librivox"].append(dict(r, start=15.0))
        else:
            out[r["corpus"]].append(r)
    return out


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.6)
    L = lists()
    for name in sys.argv[1:] or L:
        data.build(name, L[name], [("hubert_base", 12)], seconds=100 if name == "librivox" else None, project=True, mel_too=False)
