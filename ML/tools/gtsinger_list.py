"""The public file list of GTSinger (Hugging Face): path, size and checksum of every recording, into ML/data/gtsinger/list.json."""
import json, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://huggingface.co/api/datasets/GTSinger/GTSinger/tree/main/"
OUT = Path(__file__).resolve().parents[1] / "data/gtsinger/list.json"
LANGUAGES = ("Italian", "English", "Spanish", "French", "German", "Japanese", "Korean", "Russian", "Chinese")


def page(u):
    for t in range(5):
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib"}), timeout=30)
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", "") or "")
            return json.load(r), (m.group(1) if m else None)
        except Exception as e:
            error = e
            time.sleep(2 * (t + 1))
    raise error


def folder(language):
    u, files = BASE + language + "?recursive=true&limit=1000", []
    while u:
        d, u = page(u)
        files += [dict(path=f["path"], size=f["size"], sha256=(f.get("lfs") or {}).get("oid")) for f in d if f["type"] == "file" and f["path"].endswith(".wav")]
    return files


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as ex:
        files = [f for part in ex.map(folder, LANGUAGES) for f in part]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(files), encoding="utf-8")
    print(len(files), "recordings,", round(sum(f["size"] for f in files) / 1e9, 1), "GB;", sum(f["sha256"] is not None for f in files), "with checksum")
