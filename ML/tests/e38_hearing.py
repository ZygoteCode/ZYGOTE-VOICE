"""What would a perfect Listener be worth? The same core on the same questions, once with what the Listener hears, once with what its teacher
says (the original HuBERT, as the large engine will use it).   python -m tests.e38_hearing <core> <ear>   (inside ML/)"""
import sys
import torch

from zvista import batches, judge, train
from .e6_after import load


class Taught(batches.Corpus):
    """Everybody hears through the teacher."""
    def content(self, i, a, n, by_ear=None, other=False):
        return super().content(i, a, n, False)


def main(core, ear):
    torch.cuda.set_per_process_memory_fraction(0.4)
    m = load(core)
    for name, kind in (("Listener", batches.Corpus), ("HuBERT", Taught)):
        c = kind(train.POOLS, "valid", ear=ear)
        exam = judge.Exam(c, train.pairs_of(c, "valid", 1500))
        print(judge.show(f"{core}, {name}", exam.run(judge.of_network(m), 30, limit=130)), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
