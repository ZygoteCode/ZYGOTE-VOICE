"""What Applio itself makes of a recording, for comparisons with Source/Large/Rvc: its own code, untouched, with its own Python, and with numbers of a formula in place of chance, so that both can be held against each other.

    cd C:/Applio; env/python.exe -B <here>/applio_says.py <jobs.txt> [cpu]
        every line: out.npy|voice.pth|in.wav|name=value,..      names as convert_audio has them; live=1: its live engine, block by block (chunk, crossfade in seconds)"""
import os, sys
os.chdir("C:/Applio"); sys.path.insert(0, "C:/Applio")
import numpy as np
import torch

cpu = sys.argv[2:3] == ["cpu"]
if cpu: torch.cuda.is_available = lambda: False
formula = lambda n: np.sqrt(2) * np.sin(12.9898 * np.arange(n) + 78.233 * np.sin(0.37 * np.arange(n)))
real = torch.randn_like, torch.rand


def fixed(on):
    def numbers(x, **k):  # rows of 192 lie frame after frame, so that a recording that is a little longer gets the same ones
        n = torch.from_numpy(formula(x.numel()).astype(np.float32)); return (n.reshape(x.shape[2], x.shape[1]).T[None] if x.ndim == 3 and x.shape[1] == 192 else n.reshape(x.shape)).to(x)
    torch.randn_like = numbers if on else real[0]
    torch.rand = (lambda *s, **k: torch.zeros(*s, device=k.get("device"))) if on else real[1]


def value(v):
    for f in (int, float):
        try: return f(v)
        except ValueError: pass
    return {"True": True, "False": False}.get(v, v)


import rvc.infer.infer as I
import soundfile as sf
made = {}
I.sf.write = lambda path, data, rate, **k: made.update(y=np.array(data), rate=rate)
I.VoiceConverter.convert_audio_format = staticmethod(lambda a, b, c: a)
vc = I.VoiceConverter()
for line in open(sys.argv[1], encoding="utf-8").read().split("\n"):
    if not line.strip(): continue
    out, voice, wav, how = line.split("|"); how = {k: value(v) for k, v in (a.split("=", 1) for a in how.split(",") if a)}; chance = how.pop("chance", False)
    if how.pop("live", 0):
        from rvc.realtime.core import VoiceChanger
        import soxr
        x, r = sf.read(wav, dtype="float32"); x = x if x.ndim == 1 else x.mean(1); x = soxr.resample(x, r, 48000).astype(np.float32); block = int(how.pop("chunk", 0.25) * 48000); fade = how.pop("crossfade", 0.05); extra = how.pop("extra", 2.5)
        c = VoiceChanger(block, fade, extra, model_path=voice, index_path=how.pop("index_path", ""), f0_method=how.pop("f0_method", "fcpe"), embedder_model="contentvec", silent_threshold=how.pop("silent_threshold", -60), vad_enabled=how.pop("vad", True), vad_sensitivity=3, sid=how.pop("sid", 0))
        c.warmup(index_rate=how.get("index_rate", 0)); fixed(not chance); y = [c.on_request(x[k: k + block], **how)[0] for k in range(0, len(x) - block + 1, block)]; fixed(False); np.save(out, np.concatenate(y).astype(np.float32)); print(out, "live", len(y), flush=True); continue
    fixed(not chance); vc.convert_audio(audio_input_path=wav, audio_output_path="nothing.wav", model_path=voice, index_path=how.pop("index_path", ""), **how); fixed(False)
    np.save(out, made["y"].astype(np.float32)); print(out, made["rate"], len(made["y"]), flush=True)
