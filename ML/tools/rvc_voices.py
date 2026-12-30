"""Finished voices to try the plug-in with, as Applio and RVC write them: the published base networks (hundred and more speakers), and for the kinds of which there is none any numbers at all.
    python -m tools.rvc_voices        (inside ML/; writes exports/rvc/voices/*.pth and *.index)"""
import collections, sys
import torch
from zvista import audio, rvc

THERE = audio.ROOT / "ML/exports/rvc/voices"


def main():
    THERE.mkdir(parents=True, exist_ok=True); own = lambda f: torch.load(rvc.APPLIO / f"rvc/models/pretraineds/{f}.pth", map_location="cpu", weights_only=True)["model"]
    V = {"v2_hifi_48": ("v2", True, "HiFi-GAN", "48", own("hifi-gan/f0G48k")), "v2_hifi_40": ("v2", True, "HiFi-GAN", "40", own("hifi-gan/f0G40k")), "v2_hifi_32": ("v2", True, "HiFi-GAN", "32", own("hifi-gan/f0G32k")), "v2_refine_24": ("v2", True, "RefineGAN", "24", own("refinegan/f0G24k")), "v2_refine_32": ("v2", True, "RefineGAN", "32", own("refinegan/f0G32k")),
         "v1_hifi_40": ("v1", True, "HiFi-GAN", "40", None), "v1_hifi_32a": ("v1", True, "HiFi-GAN", "32a", None), "v1_hifi_48a": ("v1", True, "HiFi-GAN", "48a", None), "v1_plain_40": ("v1", False, "HiFi-GAN", "40", None), "v2_plain_48": ("v2", False, "HiFi-GAN", "48", None), "v2_mrf_32": ("v2", True, "MRF HiFi-GAN", "32", None)}
    for name, (version, f0, vocoder, rates, tensors) in V.items():
        _, t, config = rvc.theirs(version, f0, vocoder, rates, tensors); o = collections.OrderedDict(weight=collections.OrderedDict((k, v.clone().half()) for k, v in t.items()), config=config)
        if version == "v1": o |= dict(info="100epoch", sr=f"{config[-1] // 1000}k", f0=int(f0), version=version)  # as RVC writes them
        else: o |= dict(epoch=100, step=2000, sr=config[-1], f0=f0, version=version, creation_date="2026-12-30T00:00:00", model_hash="0" * 64, dataset_length="00:10:00", model_name=name, author=None, embedder_model="contentvec", speakers_id=1, vocoder=vocoder)
        torch.save(o, THERE / f"{name}.pth"); print(name, (THERE / f"{name}.pth").stat().st_size, flush=True)


if __name__ == "__main__": main()
