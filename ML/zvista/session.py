"""The trainings of the networks that the plug-in ships, one session for each, with their durations (docs/PLAN.md, part 3).

    python -m zvista.session                    the plan: what every network costs, what it needs, what is ready
    python -m zvista.session --time             measures them on this card, about two minutes each; the card has to be free
    python -m zvista.session <network> --go     ONE network with everything that belongs to it, down to its .zvn in Models/
    python -m zvista.session --rehearse         all sessions in small, about ten minutes: does the whole way work?

A session that is cut off goes on where it was when it is started again. Nothing here starts by itself: the owner says when.   (inside ML/)"""
import json, os, shutil, subprocess, sys, time

from . import audio, data
from .train import RUNS

# Voices that lend their bodies to the words while a Listener learns: a core, and the Listener that it was trained with.
CROWD, CROWD_EAR = "t-ear1", "ear1"
QUALITY = dict(high="studio", balanced="balanced", live="live")
# Steps of a whole training, and of one that begins from the network with more patience (net.shortened; docs/validation/results.md).
STEPS = dict(listener=(24000, 8000), core=(34000, 12000), mender=(30000, 10000))
NAMES = [f"{kind}-{q}" for q in QUALITY for kind in ("listener", "core", "mender")]
TIMES = RUNS / "times.json"
SMALL = bool(os.environ.get("ZV_REHEARSAL"))
OWN = "try-" if SMALL else ""  # what is only rehearsed has names of its own
MODELS = RUNS / "rehearsed" if SMALL else audio.ROOT / "Models"
if SMALL:
    STEPS = {k: (60, 40) for k in STEPS}


def needs(name):
    """Networks that have to be ready before this one."""
    kind, q = name.split("-")
    return ([] if q == "high" else [f"{kind}-high"]) + ([f"listener-{q}"] if kind == "core" else [])


def command(name, steps=None, run=None):
    kind, q = name.split("-")
    n = steps or STEPS[kind][q != "high"]
    start = [] if q == "high" or steps else ["--start", f"{OWN}{kind}-high"]
    base = ["--name", run or OWN + name, "--reach", QUALITY[q], "--steps", str(n), "--resume"]
    if kind == "listener":
        return ["zvista.train_listener", *base, *start, "--crowd", CROWD, "--ear", CROWD_EAR, "--muon", "1.2e-3"]
    if kind == "core":
        return ["zvista.train", *base, *start, "--ear", CROWD_EAR if steps else f"{OWN}listener-{q}", "--muon", "1.2e-3"]
    return ["zvista.restore", *base, *start, "--ear", CROWD_EAR] + (["--pools", "vctk_same,tsp,vocalset"] if SMALL else [])


def python(*a, **k):
    return subprocess.run([sys.executable, "-B", "-W", "ignore", "-m", *a], **k)


def hearing(name):
    """Files with what a Listener hears in every recording: 11 GB."""
    return [f for x in ("", "_other") for f in data.CACHE.glob(f"*/ear_{name}{x}.npy")]


def ready(name):
    return (RUNS / (OWN + name) / "done.json").exists()


def minutes(name, t):
    """Learning, and everything around it, in minutes. None as long as nothing has been measured."""
    kind, q = name.split("-")
    if name not in t:
        return None
    learn = STEPS[kind][q != "high"] * t[name]["step"] / 60
    # What a new Listener hears is written into the caches; its core has to work out the voices anew from that.
    return learn, (t[name]["around"] + (t.get("fill", 0.0) if kind == "listener" else t.get("afresh", 0.0) if kind == "core" else 0.0) + (t.get("surface", 0.0) if name == "core-high" else 0.0)) / 60


def plan():
    t = json.loads(TIMES.read_text()) if TIMES.exists() else {}
    whole = 0.0
    print(f"{'network':20s} {'steps':>7s} {'ms a step':>10s} {'learning':>10s} {'around it':>10s} {'session':>10s}   needs")
    for n in NAMES:
        m = minutes(n, t)
        kind, q = n.split("-")
        if m:
            whole += sum(m)
        row = f"{1000 * t[n]['step']:10.0f} {m[0]:6.0f} min {m[1]:6.0f} min {sum(m):6.0f} min" if m else f"{'not measured yet':>43s}"
        print(f"{n:20s} {STEPS[kind][q != 'high']:7d} {row}   {', '.join(needs(n)) or '-'}{'   READY' if ready(n) else ''}")
    if whole:
        print(f"all together {whole / 60:.1f} hours, measured on {t.get('when', '?')} with the card free")


def clock():
    """A short run of every network: seconds for a step once it runs, and for everything that a session does once."""
    t = json.loads(TIMES.read_text()) if TIMES.exists() else {}
    for n in NAMES:
        run, steps = f"time-{n}", 400
        shutil.rmtree(RUNS / run, ignore_errors=True)  # or it would go on where an earlier one ended
        t0 = time.time()
        p = python(*command(n, steps, run), "--looks", "1", capture_output=True, text=True)
        whole = time.time() - t0
        if p.returncode:
            raise RuntimeError(p.stderr[-1500:])
        ms = [float(x.split(" ms")[0].split()[-1]) for x in p.stdout.splitlines() if " ms," in x]
        if not ms:  # the core writes a table, a line for every 50 steps; the first ones wait for the loader
            rows = [json.loads(x)["ms"] for x in (RUNS / run / "log.jsonl").read_text().splitlines()][2:]
            ms = [sum(rows) / len(rows)]
        t[n] = dict(step=ms[-1] / 1000, around=max(0.0, whole - steps * ms[-1] / 1000))
        t["when"] = time.strftime("%Y-%m-%d %H:%M")
        TIMES.write_text(json.dumps(t, indent=1))
        print(f"{n}: {ms[-1]:.0f} ms a step, {t[n]['around']:.0f} s around it", flush=True)
    # the hearing of a Listener in the caches: one pool, scaled to all of them
    from . import train, train_listener
    t0 = time.time()
    train_listener.fill("time-listener-high", CROWD, CROWD_EAR, pools=("vctk_same",))
    one = len(data.Pool("vctk_same").perf)
    t["fill"] = (time.time() - t0) * sum(len(data.Pool(p).perf) for p in train.POOLS) / one
    for x in ("", "_other"):
        (data.CACHE / "vctk_same" / f"ear_time-listener-high{x}.npy").unlink(missing_ok=True)
    from .batches import Corpus
    for k in (data.CACHE / "made").glob(f"*_{CROWD_EAR}_*/key.txt"):
        k.unlink()
    t0 = time.time()
    for split in ("train", "valid"):
        c = Corpus(train.POOLS, split, ear=CROWD_EAR)
    t["afresh"] = time.time() - t0
    t0 = time.time()
    if python("zvista.surface", "time-core-high", CROWD_EAR, stdout=subprocess.DEVNULL).returncode:
        raise RuntimeError("the surface could not be measured")
    t["surface"] = time.time() - t0
    TIMES.write_text(json.dumps(t, indent=1))
    for n in NAMES:
        shutil.rmtree(RUNS / f"time-{n}", ignore_errors=True)
    print(f"what a Listener hears, written for all recordings: {t['fill']:.0f} s; the voices anew {t['afresh']:.0f} s; the surface {t['surface']:.0f} s")
    plan()


def go(name):
    kind, q = name.split("-")
    run, folder = OWN + name, RUNS / (OWN + name)
    missing = [n for n in needs(name) if not ready(n)]
    if missing:
        sys.exit(f"{name} needs {', '.join(missing)} first")
    if ready(name):
        sys.exit(f"{name} is ready; delete {folder / 'done.json'} to train it again")
    t0 = time.time()
    if kind == "listener" and not SMALL and not hearing(run) and shutil.disk_usage(data.CACHE).free < 13e9:
        sys.exit(f"{name} will write 11 GB of what it hears; there are {shutil.disk_usage(data.CACHE).free / 1e9:.0f} GB free")
    if not (folder / "learnt.json").exists():
        if python(*command(name)).returncode:
            sys.exit(f"{name} was cut off: the same command goes on where it was")
        (folder / "learnt.json").write_text(json.dumps(dict(minutes=(time.time() - t0) / 60)))
    if kind == "listener" and python("zvista.train_listener", "--name", run, "--fill", "--crowd", CROWD, "--ear", CROWD_EAR).returncode:
        sys.exit("its hearing could not be written into the caches: start it again")
    if name == "core-high" and python("zvista.surface", run, f"{OWN}listener-{q}").returncode:
        sys.exit("the surface of the voices could not be measured: start it again")
    MODELS.mkdir(parents=True, exist_ok=True)
    if python("zvista.export", str(folder / "net.pt"), str(MODELS / f"{kind}_{q}.zvn")).returncode:
        sys.exit("the export failed")
    if kind == "core":  # what its Listener heard was only written down for this
        for f in hearing(f"{OWN}listener-{q}"):
            f.unlink()
    (folder / "done.json").write_text(json.dumps(dict(when=time.strftime("%Y-%m-%d %H:%M"), minutes=(time.time() - t0) / 60)))
    print(f"{name} is ready after {(time.time() - t0) / 60:.0f} minutes", flush=True)


def rehearse():
    """All nine in small, one of them cut off on the way; then the engine of the plug-in reads what came out."""
    env = os.environ | dict(ZV_REHEARSAL="1")
    for n in NAMES:
        shutil.rmtree(RUNS / ("try-" + n), ignore_errors=True)
    shutil.rmtree(RUNS / "rehearsed", ignore_errors=True)
    for n in NAMES:
        t0 = time.time()
        if n.endswith("-high"):
            p = subprocess.run([sys.executable, "-B", "-W", "ignore", "-m", "zvista.session", n, "--go"], env=env | dict(ZV_CUT="35"), capture_output=True, text=True)
            assert p.returncode and "cut off" in p.stderr + p.stdout, p.stdout[-800:] + p.stderr[-2000:]
        p = subprocess.run([sys.executable, "-B", "-W", "ignore", "-m", "zvista.session", n, "--go"], env=env, capture_output=True, text=True)
        assert not n.endswith("-high") or p.returncode or "goes on at step 35" in p.stdout, p.stdout[-1500:]
        print(f"{n}: {'fine' if p.returncode == 0 else 'WRONG'}, {time.time() - t0:.0f} s", flush=True)
        if p.returncode:
            sys.exit(p.stdout[-1500:] + p.stderr[-3000:])
    p = subprocess.run([str(data.LAB), "latency", str(RUNS / "rehearsed")], capture_output=True, text=True)
    print(p.stdout + p.stderr)
    left = [f for n in NAMES for f in hearing("try-" + n)]
    print("files:", sorted(f.name for f in (RUNS / "rehearsed").iterdir()), "left in the caches:", left)
    assert p.returncode == 0 and "no networks" not in p.stdout and not left and len(list((RUNS / "rehearsed").iterdir())) == 9
    for n in NAMES:
        shutil.rmtree(RUNS / ("try-" + n), ignore_errors=True)
    print("THE WHOLE WAY WORKS")


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        plan()
    elif a == ["--time"]:
        clock()
    elif a == ["--rehearse"]:
        rehearse()
    elif a[0] in NAMES and a[1:] == ["--go"]:
        go(a[0])
    elif a[0] in NAMES:
        print("This would train", a[0], "with:  python -m", " ".join(command(a[0])), "\nAdd --go to start it.")
    else:
        sys.exit(__doc__)
