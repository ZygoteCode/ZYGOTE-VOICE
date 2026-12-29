"""A small cache for the checks before any training: VCTK speakers (with the sentences that all of them read) and LibriVox readers."""
import sys, random
sys.path.insert(0, "ML")
import torch
from zvista import data
torch.cuda.set_per_process_memory_fraction(0.6)
rng = random.Random(4)
R = list(data.recordings(("vctk", "librivox")))
by = {}
for r in R:
    by.setdefault((r["corpus"], r["speaker"]), []).append(r)
train, test = [], []
vt = [k for k in by if k[0] == "vctk" and data.split_of(*k) == "train"][:56]
lt = [k for k in by if k[0] == "librivox" and data.split_of(*k) == "train"]
rng.shuffle(lt)
for k in vt:
    train += by[k][24:54]
for k in lt[:150]:
    train += by[k][:1]
for k in [k for k in by if k[0] == "vctk" and data.split_of(*k) != "train"]:
    test += by[k][:24] + by[k][24:110]
C = [("contentvec", 9), ("contentvec", 12), ("hubert_base", 9), ("hubert_base", 12)]
data.build("quick_train", train, C, seconds=45)
data.build("quick_test", test, C)
