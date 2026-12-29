"""A pilot of one core up to the finished sound before the judges. The weights are for looking at, not for keeping.

    python pilot.py <name> [arguments of zvista.train]      (inside ML/; 2200 steps, about ten minutes with all looks)

It hears through runs/pilot-ear-studio, a Listener of eight minutes:
    python -m zvista.train_listener --name pilot-ear-studio --reach studio --minutes 8;  the same with --fill;  python -m zvista.export"""
import subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(*a):
    t = time.time()
    print(f"\n=== {' '.join(a)}", flush=True)
    r = subprocess.run([sys.executable, "-B", "-W", "ignore", "-m", *a], cwd=HERE)
    print(f"=== {time.time() - t:.0f} s, exit {r.returncode}", flush=True)
    if r.returncode:
        sys.exit(r.returncode)


if __name__ == "__main__":
    name, more = sys.argv[1], sys.argv[2:]
    folder = HERE / "runs/pilot_models" / name
    folder.mkdir(parents=True, exist_ok=True)
    run("zvista.train", "--name", name, "--ear", "pilot-ear-studio", "--steps", "2200", "--muon", "1.2e-3", *more)
    run("zvista.export", f"runs/{name}/net.pt", str(folder / "core_high.zvn"))
    (folder / "listener_high.zvn").write_bytes((HERE / "runs/pilot_models/listener_high.zvn").read_bytes())
    run("zvista.hear", str(folder), "2")
