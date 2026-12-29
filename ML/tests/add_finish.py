"""Works out the Finish of a core that was trained without one, writes it into its net.pt and exports the core for the plug-in.
   python -m tests.add_finish <run> <ear>   (inside ML/)"""
import subprocess, sys, time
import torch

from zvista import batches, judge, train, voice
from .e6_after import load


def main(name, ear):
    t = time.time()
    torch.cuda.set_per_process_memory_fraction(0.4)
    m = load(name)
    exam = judge.Exam(batches.Corpus(train.POOLS, "valid", ear=ear), None)
    f = voice.of_network(m, exam)
    p = train.RUNS / name / "net.pt"
    s = torch.load(p, map_location="cpu", weights_only=True)
    s.pop("transport", None)
    s["net"], s["finish"] = {k: v.cpu() for k, v in m.state_dict().items()}, f.state()
    torch.save(s, p)
    d = train.RUNS / "pilot_models" / name
    d.mkdir(parents=True, exist_ok=True)
    print(subprocess.run([sys.executable, "-B", "-W", "ignore", "-m", "zvista.export", str(p), str(d / "core_high.zvn")], capture_output=True, text=True).stdout.strip(), f"{time.time() - t:.0f} s")
    pass


if __name__ == "__main__":
    main(*sys.argv[1:])
