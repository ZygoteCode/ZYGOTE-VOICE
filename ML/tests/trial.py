"""A short training without looks, for comparing ideas: 2200 steps unless told otherwise, then the score.
   python -m tests.trial <name> [arguments of zvista.train]   (inside ML/)"""
import json, subprocess, sys

import torch

from zvista import train


def main(name, *more):
    a = train.arguments(["--name", name, "--ear", "pilot-ear-studio", "--steps", "2200", "--muon", "1.2e-3", *more])  # what is given last counts
    t = train.Trainer(a)
    (t.dir / "arguments.json").write_text(json.dumps(vars(a), indent=1))
    t.run()
    t.s.close()
    return a.ear


if __name__ == "__main__":
    ear = main(*sys.argv[1:])
    torch.cuda.empty_cache()
    subprocess.run([sys.executable, "-B", "-W", "ignore", "-m", "tests.score", ear, sys.argv[1], "--words"])
