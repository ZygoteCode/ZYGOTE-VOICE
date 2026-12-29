"""How many neighbours, how far towards them, and with how much of a reference?   python -m tests.e58_accent <core with a Finish> <ear> [seconds]   (inside ML/)"""
import sys
import torch

from zvista import train, voice
from .bed import Bed


@torch.inference_mode()
def main(core, ear, seconds=30, *more):
    bed = Bed(core, ear, 24, float(seconds))
    F = voice.Finish.of(torch.load(train.RUNS / core / "net.pt", map_location="cpu", weights_only=True)["finish"])

    def trial(j):
        v, q, out = voice.Voice(bed.m, F, j["r"]), j["q"], {}
        c = q["content"][0]
        for k, s in ((4, 0.0), (4, 0.5), (6, 0.5), (8, 0.5), (12, 0.5), (8, 0.25), (8, 0.75), (8, 1.0)):
            x = voice.lean(c, q["perf"][0, :, 0], v.memory, s, k)[None]
            out[f"{k} neighbours, {s:.2f}" if s else "no accent"] = v(dict(content=x, perf=q["perf"]), 0.0)
        return out
    bed.run(trial, ends=False, quick="words" not in more)


if __name__ == "__main__":
    main(*sys.argv[1:])
