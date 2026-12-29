"""Downloads a slice of GTSinger (CC BY-NC-SA 4.0): all 20 singers, at most 1 GB of the Italian and English ones and 0.5 GB of each other one.
Songs that several singers sing come first, then all songs and techniques in turn. Every file is checked against its SHA-256; an
interrupted download goes on where it was.   python ML/tools/gtsinger_get.py [--dry]"""
import hashlib, http.client, json, random, re, ssl, sys, threading, time, urllib.parse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data/gtsinger"
HOST, FOLDER = "huggingface.co", "/datasets/GTSinger/GTSinger/resolve/main/"
wait, lock = [0.0], threading.Lock()
# One context for all: reading the certificates of Windows takes half a second of processor every time. Connections stay open.
context, mine = ssl.create_default_context(), threading.local()


def ask(host, path):
    """GET on a connection of this thread that stays open; the whole body is read, so that the next question can use it again."""
    lines = mine.__dict__.setdefault("lines", {})
    if host not in lines:
        lines[host] = http.client.HTTPSConnection(host, context=context, timeout=60)
    try:
        lines[host].request("GET", path, headers={"User-Agent": "python-http"})
        r = lines[host].getresponse()
        return r, r.read()
    except Exception:
        lines.pop(host).close()
        raise


def slug(s):
    t = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:40]
    return f"{t}_{hashlib.sha1(s.encode()).hexdigest()[:6]}"


def choose(files):
    rng = random.Random(4)
    singers, song = defaultdict(list), defaultdict(set)
    for f in files:
        language, singer, technique, name, group, number = f["path"].split("/")
        f.update(language=language, singer=singer, technique=technique, song=name, group=group, n=int(number[:-4]) if number[:-4].isdigit() else 0)
        singers[singer].append(f); song[language, name].add(singer)
    out = []
    for singer, F in sorted(singers.items()):
        budget = 1.0e9 if F[0]["language"] in ("Italian", "English") else 0.5e9
        used, taken = 0, set()

        def take(f):
            nonlocal used
            if f["path"] not in taken and used + f["size"] <= budget:
                taken.add(f["path"]); used += f["size"]; out.append(f)
        shared = [f for f in F if len(song[f["language"], f["song"]]) > 1 and f["group"] == "Control_Group"]
        for f in sorted(shared, key=lambda f: (f["song"], f["technique"], f["n"])):
            if used < 0.45 * budget:
                take(f)
        cells = defaultdict(list)
        for f in F:
            cells[f["song"], f["technique"], f["group"]].append(f)
        for c in cells.values():
            c.sort(key=lambda f: f["n"])
        # three neighbouring phrases of one cell at a time, the cells in a shuffled order that gives every kind of group its turn
        kinds = defaultdict(list)
        for k in sorted(cells):
            kinds[k[2]].append(k)
        for k in kinds.values():
            rng.shuffle(k)
        turn, idle = 0, 0
        order = sorted(kinds)
        while used < budget - 3e6 and idle < len(order):
            kind = order[turn % len(order)]; turn += 1
            while kinds[kind] and not cells[kinds[kind][0]]:
                kinds[kind].pop(0)
            if not kinds[kind]:
                idle += 1
                continue
            idle = 0
            key = kinds[kind].pop(0)
            for f in cells[key][:3]:
                take(f)
            del cells[key][:3]
            kinds[kind].append(key)
    return out


def get(f):
    to = ROOT / f["singer"] / slug(f["song"]) / f"{f['technique']}.{f['group']}.{f['n']:04d}.wav"
    f["file"] = to.relative_to(ROOT).as_posix()
    if to.exists() and to.stat().st_size == f["size"]:
        return 0
    to.parent.mkdir(parents=True, exist_ok=True)
    for t in range(12):
        pause = wait[0] - time.time()
        if pause > 0:
            time.sleep(pause)
        try:
            r, b = ask(HOST, FOLDER + urllib.parse.quote(f["path"]))
            left = re.search(r"r=(\d+);t=(\d+)", r.getheader("RateLimit") or "")
            if r.status == 429 or (left and int(left[1]) < 20):  # 3000 questions in five minutes are allowed: wait for the next ones
                with lock:
                    wait[0] = max(wait[0], time.time() + float(r.getheader("Retry-After") or (left and left[2]) or 60) + 1)
            if r.status in (301, 302, 303, 307, 308):
                u = urllib.parse.urlsplit(r.getheader("Location"))
                r, b = ask(u.netloc or HOST, u.path + ("?" + u.query if u.query else ""))
            if r.status == 429:
                continue
            if r.status != 200 or len(b) != f["size"] or hashlib.sha256(b).hexdigest() != f["sha256"]:
                raise IOError(f"status {r.status}, {len(b)} bytes")
            part = to.with_suffix(".part"); part.write_bytes(b); part.replace(to)
            return len(b)
        except Exception:
            time.sleep(1 + t)
    print("not received:", f["path"], flush=True)
    f["file"] = None
    return 0


if __name__ == "__main__":
    files = json.loads((ROOT / "list.json").read_text(encoding="utf-8"))
    chosen = choose(files)
    by = defaultdict(lambda: defaultdict(float))
    for f in chosen:
        by[f["singer"]][f["group"]] += f["size"] / 144000 / 60
    for s, g in by.items():
        print(f"{s:14s}{sum(g.values()):5.0f} min  " + ", ".join(f"{k.replace('_Group', '')} {v:.0f}" for k, v in sorted(g.items())), flush=True)
    total = sum(f["size"] for f in chosen)
    print(f"{len(chosen)} recordings, {total / 1e9:.2f} GB", flush=True)
    if "--dry" in sys.argv:
        sys.exit()
    t0, got, said = time.time(), 0, 0
    with ThreadPoolExecutor(10) as ex:
        for k, n in enumerate(ex.map(get, chosen), 1):
            got += n
            if time.time() - said > 30:
                said = time.time()
                print(f"  {k}/{len(chosen)}, {got / 1e9:.2f} GB, {got / 1e6 / (time.time() - t0):.0f} MB/s", flush=True)
    (ROOT / "index.json").write_text(json.dumps([{k: f[k] for k in ("file", "language", "singer", "technique", "song", "group", "n", "sha256")} for f in chosen if f.get("file")], ensure_ascii=False), encoding="utf-8")
    print(f"done: {sum(bool(f.get('file')) for f in chosen)} of {len(chosen)} recordings in {(time.time() - t0) / 60:.1f} min", flush=True)
