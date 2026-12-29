"""Free recordings of people who sing words, for the lessons of zvista/tune.py. All of it may be published on (docs/datasets/registry.md):

  ursing    65 songs, English and Chinese, students of the University of Rochester in a sound booth         CC BY 4.0      zenodo.org/records/6404999
  n20em     157 English songs, about 30 singers of the National University of Singapore, 16 kHz              CC BY-SA 4.0   zenodo.org/records/10814703
  lmssd     12 songs, 4 singers, each four times without the guitar on the microphone                        CC BY 4.0      zenodo.org/records/20287765
  jingju    arias of the Peking opera by grown-up actors in a studio                                         CC BY 4.0      zenodo.org/records/6536490

Only the voices are fetched, by asking for their place inside the archives (HTTP ranges); videos, mixtures and guitars stay where they are. Every file is checked against the CRC-32
of its archive.

    python -I tools/free_singing.py <folder of data/corpora> [set ..]"""
import concurrent.futures as cf, csv, io, struct, sys, time, urllib.request, zipfile, zlib
from pathlib import Path

HOME = "https://zenodo.org/records/{}/files/{}"
ask = lambda url, **h: urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8", **h}), timeout=120)


class Far(io.RawIOBase):
    """A file on a server, read where one looks."""
    def __init__(self, url): self.url, self.at = url, 0; self.n = int(ask(url, Range="bytes=0-0").headers["Content-Range"].split("/")[1])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.at
    def seek(self, o, w=0): self.at = o if w == 0 else self.at + o if w == 1 else self.n + o; return self.at
    def readinto(self, b):
        k = min(len(b), self.n - self.at)
        if k <= 0: return 0
        d = ask(self.url, Range=f"bytes={self.at}-{self.at + k - 1}").read(); b[: len(d)] = d; self.at += len(d); return len(d)


def member(url, i, to):
    if to.exists() and to.stat().st_size == i.file_size: return 0
    for tries in range(4):
        try:
            d = ask(url, Range=f"bytes={i.header_offset}-{i.header_offset + 30 + len(i.filename.encode()) + 1024 + i.compress_size - 1}").read(); n, e = struct.unpack("<HH", d[26:30]); d = d[30 + n + e:][: i.compress_size]
            x = d if i.compress_type == 0 else zlib.decompressobj(-15).decompress(d)
            if zlib.crc32(x) != i.CRC: raise IOError("other sum than the archive says")
            to.parent.mkdir(parents=True, exist_ok=True); to.write_bytes(x); return len(d)
        except Exception as e:
            if tries == 3: print(to.name, repr(e)[:200], flush=True); return 0
            time.sleep(3)


def wanted(name):
    """(address, member, where to) of everything that is a voice alone"""
    if name == "ursing": Z = [("6404999", "data.zip")]; keep = lambda f: f.endswith("/Vocal.wav") and not f.startswith("__"); to = lambda f: f"{f.split('/')[-2]}.wav"
    if name == "n20em": Z = [("10814703", f"data_sub{k}.zip") for k in range(1, 11)]; keep = lambda f: f.endswith("/vocals.wav") and not f.startswith("__"); to = lambda f: f"{f.split('/')[-2]}.wav"
    if name == "lmssd": Z = [("20287765", "lm-ssd_v1.zip")]; keep = lambda f: "_CM_C0_" in f and f.endswith(".wav"); to = lambda f: f.split("/")[-1]
    if name == "jingju":  # grown-ups who have learnt it, in a studio
        rows = csv.DictReader(io.StringIO(ask(HOME.format("6536490", "JaCRC-recordings-info.csv")).read().decode("utf-8-sig")), delimiter=";"); who = {r["file name"]: r["artist"] for r in rows if r["recording setting"] == "IACAS studio" and r["level"] != "amateur"}
        order = {a: k for k, a in enumerate(sorted(set(who.values())))}; Z = [("6536490", "JaCRC-recordings.zip")]; keep = lambda f: f.split("/")[-1] in who; to = lambda f: f"actor{order[who[f.split('/')[-1]]]:02d}/{f.split('/')[-1]}"
    for r, z in Z:
        u = HOME.format(r, z)
        for i in zipfile.ZipFile(io.BufferedReader(Far(u), 1 << 20)).infolist():
            if keep(i.filename): yield u, i, to(i.filename)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for name in sys.argv[2:] or ("lmssd", "ursing", "n20em", "jingju"):
        t0, W = time.time(), list(wanted(name)); print(name, len(W), "files,", round(sum(i.compress_size for _, i, _ in W) / 1e9, 2), "GB", flush=True)
        with cf.ThreadPoolExecutor(6) as ex: got = sum(ex.map(lambda w: member(w[0], w[1], root / name / w[2]), W))
        print(f"  {got / 1e9:.2f} GB in {time.time() - t0:.0f} s", flush=True)
