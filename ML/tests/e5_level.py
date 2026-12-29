"""Closed form, no network: the operator on the teacher's content as it is and with the mean of the speaker taken out. Tells what the
Listener should learn to hear, and what a network has to beat."""
import sys, time
sys.path.insert(0, "ML")
from zvista import batches, judge

POOLS = ("vctk_same", "vctk", "tsp", "vocalset")

from zvista.baseline import converter, learn

if __name__ == "__main__":
    for level in (False, True):
        t0 = time.time()
        train, valid = batches.Corpus(POOLS, "train", level=level), batches.Corpus(POOLS, "valid", level=level)
        P = batches.make_pairs(valid, 300, processes=4)
        e = judge.Exam(valid, P, conversions=120, sentences=6)
        maps = learn(train)
        for hold in (0.3, 1.0, 3.0):
            print(judge.show(f"level {level}, hold {hold}", e.run(converter(maps, hold), 30)), flush=True)
        if not level:
            print(judge.show("shift of the means", e.run(judge.shift_of_means, 30)))
        print(f"{time.time() - t0:.0f} s")
