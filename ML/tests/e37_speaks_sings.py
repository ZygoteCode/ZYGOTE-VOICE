"""Who gives a spoken reference wants to sing with it, too. Singers kept aside, told in songs: known from their songs, from what they say, and
from both.   python -m tests.e37_speaks_sings <core> <ear> [seconds]   (inside ML/)"""
import sys
import numpy as np
import torch

from zvista import batches, judge, transport, train
from zvista.losses import level, pitch_of
from .e6_after import load


@torch.inference_mode()
def main(core, ear, seconds=30):
    torch.cuda.set_per_process_memory_fraction(0.4)
    m = load(core)
    T = torch.load(train.RUNS / core / "net.pt", map_location="cuda", weights_only=True).get("transport")
    rng = np.random.default_rng(3)
    rows = {}
    for split in ("valid", "test"):
        c = batches.Corpus(("gtsinger",), split, ear=ear)
        exam = judge.Exam(c, None)
        for name in c.names:
            songs = [i for i in c.speakers[name] if c.items[i]["kind"] == "singing" and c.items[i]["n"] > 200]
            said = [i for i in c.speakers[name] if c.items[i]["kind"] == "speech"]
            tests = [int(i) for i in rng.permutation(songs)[:16]]
            words = {c.items[i]["path"].replace("\\", "/").split("/")[-2] for i in tests}  # no line of a song that is asked for
            fold = lambda ids: [int(i) for i in rng.permutation(ids) if c.items[i]["path"].replace("\\", "/").split("/")[-2] not in words]
            sets = {"known from songs": fold(songs), "known from speech": fold(said), "from both": None}
            sets["from both"] = [x for p in zip(sets["known from songs"], sets["known from speech"]) for x in p]
            for k, ids in sets.items():
                exam.ref[name] = [(i, 0, min(c.items[i]["n"], 500)) for i in ids]
                exam.kept = {}
                r = exam.reference(name, float(seconds))
                for i in tests:
                    q = judge.tensors(c.cut(i, 0, min(700, c.items[i]["n"])), c.normal[name], c.items[i]["seen"], "cuda")
                    y = level(judge.of_network(m)(r, q).float(), pitch_of(q["perf"]))
                    rows.setdefault((k, "seconds"), []).append(float(r["wn"].sum()) / 86.13)
                    rows.setdefault((k, "error"), []).append(judge.Exam.error(y, q["y"], q["wh"], q["wn"], q["r"], q["seen"]))
    for k in ("known from songs", "known from speech", "from both"):
        e = rows[k, "error"]
        print(f"{core}: sings, {k:18s} {judge.Exam.mean(e, 0):.2f} / {judge.Exam.mean(e, 1):.2f} dB ({np.mean(rows[k, 'seconds']):.0f} s of voice, {len(e)} phrases)", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
