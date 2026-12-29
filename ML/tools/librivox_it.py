"""Italian readings for the engine for files: pieces of three minutes of LibriVox audiobooks (public domain, https://librivox.org), from archive.org.

    python tools/librivox_it.py plan --hours 20     what would be fetched: hours, readers, size. Fetches nothing
    python tools/librivox_it.py get --hours 20      fetches the pieces that are not there yet, eight at a time        (inside ML/)

Every reader counts the same as far as his chapters reach, and no piece is taken from the announcements at the beginning and the end of a chapter."""
import argparse, concurrent.futures as cf, hashlib, json, random, time, urllib.parse, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "data/corpora/librivox_it"
PIECE, RATE = 3_000_000, 16000  # bytes; bytes a second of an MP3 of 128 kbit/s


def fetch(url, first=None, last=None, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"} if last else {}), timeout=60) as r: return r.read()
        except Exception:
            if k + 1 == tries: raise
            time.sleep(3 * (k + 1))


def catalogue():
    """Which chapter is read by whom (sections.json) was asked of librivox.org on 25 December 2026. Its robots.txt says ai-train=no for what is taken from there, which had not been read
    then: it is not asked again. The recordings themselves are in the public domain and come from archive.org."""
    raise SystemExit("librivox.org does not want to be asked for this purpose (robots.txt: ai-train=no). See docs/datasets/dataset_registry.md.")


def plan(hours):
    """Round after round one piece of every reader, always from the book and the chapter that has given least."""
    rng, by, jobs, used = random.Random(7), {}, [], {}
    for r in json.loads((HERE / "sections.json").read_text()):
        if r["bytes"] > PIECE + 900_000: by.setdefault(r["reader"], []).append(r)
    for v in by.values(): rng.shuffle(v)
    want = round(hours * 3600 / (PIECE / RATE)); left = True
    while len(jobs) < want and left:
        left = False
        for who in sorted(by):
            v = [r for r in by[who] if used.get(r["file"], 0) < r["bytes"] // (3 * PIECE) + 1 and used.get(r["file"], 0) < 3]
            if v and len(jobs) < want:
                r = min(v, key=lambda r: (used.get(r["file"], 0), used.get((who, r["book"]), 0))); k = used.get(r["file"], 0); used[r["file"]] = k + 1; used[who, r["book"]] = used.get((who, r["book"]), 0) + 1; left = True
                room = r["bytes"] - 900_000 - PIECE; parts = r["bytes"] // (3 * PIECE) + 1; a = 480_000 + int(room * (k + rng.random()) / parts) if room > 480_000 else 480_000; jobs.append((r, min(a, r["bytes"] - PIECE - 400_000)))
    return jobs


def get(jobs):
    out = HERE / "files"; out.mkdir(parents=True, exist_ok=True); t0, done, size = time.time(), 0, 0
    def one(job):
        r, a = job; key = hashlib.md5("{book}/{file}/{}".format(a, **r).encode()).hexdigest()[:8]; p = out / f"{r['reader']}_{key}.mp3"
        if p.exists(): return 0
        d = fetch("https://archive.org/download/" + urllib.parse.quote(f"{r['book']}/{r['file']}"), a, a + PIECE - 1); t = p.with_suffix(".part"); t.write_bytes(d); t.replace(p); return len(d)
    jobs = sorted(jobs, key=lambda j: int(hashlib.sha256(f"librivox/{j[0]['reader']}".encode()).hexdigest()[:8], 16) % 100)  # the readers of the exam first (zvista/data.py, split_of)
    with cf.ThreadPoolExecutor(8) as ex:
        for f in cf.as_completed([ex.submit(one, j) for j in jobs]):
            try: size += f.result(); done += 1
            except Exception as e: print("left out:", str(e)[:90], flush=True)
            if done % 50 == 0: print(f"{done} of {len(jobs)}, {size / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)
    (HERE / "SOURCE.txt").write_text("Pieces of LibriVox recordings (https://librivox.org), public domain, from archive.org.\n"); print(f"complete: {done} pieces, {size / 1e6:.0f} MB in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("what", choices=("list", "plan", "get")); a.add_argument("--hours", type=float, default=20); a = a.parse_args()
    if a.what == "list": catalogue()
    else:
        jobs = plan(a.hours); by = {}; [by.__setitem__(r["name"], by.get(r["name"], 0) + 1) for r, _ in jobs]; print(f"{len(jobs)} pieces of {len(by)} readers, {len(jobs) * PIECE / RATE / 3600:.1f} h, {len(jobs) * PIECE / 1e9:.2f} GB; most: {sorted(by.values())[-3:]}, least: {sorted(by.values())[:3]}")
        if a.what == "get": get(jobs)
