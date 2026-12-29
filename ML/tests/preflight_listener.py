"""The same for the Listener: speed, numbers, one batch by heart.   python -m tests.preflight_listener   (inside ML/)"""
import time
import torch

from zvista import batches, train_listener as tl
from zvista.net import EAR_REACH, Listener


def main(seconds=15):
    torch.manual_seed(1)
    torch.cuda.set_per_process_memory_fraction(0.85)
    c = batches.Corpus(("vctk_same", "tsp", "vocalset"), "train")
    s = tl.Crops(c, 40, 360, 1)
    [s.next() for _ in range(6)]
    t0 = time.time(); B = [s.next() for _ in range(10)]; load = (time.time() - t0) / 10
    s.stop = True
    w = tl.importance().cuda()
    for reach in ("live", "studio"):
        m = Listener(320, EAR_REACH[reach]).cuda()
        opt = torch.optim.AdamW(m.parameters(), 1.5e-3, betas=(0.9, 0.98), weight_decay=0.02, fused=True)
        scale = torch.amp.GradScaler("cuda", 2.0 ** 13)
        gen = torch.Generator("cuda"); gen.manual_seed(1)
        env, perf, y, mask, top = B[0]
        print(reach, "content", round(float(y[mask > 0.5].std()), 2), "mean", round(float(y[mask > 0.5].mean()), 2), "look-ahead", m.lookahead)
        first, n, t0 = None, 0, time.time()
        while time.time() - t0 < seconds:
            e = tl.disturb(env, perf, top, gen)
            with torch.autocast("cuda", torch.float16):
                p = m(Listener.see(*e))
            d, cos = tl.loss_of(p, y, mask, w)
            opt.zero_grad(set_to_none=True); scale.scale(d + cos).backward(); scale.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0); scale.step(opt); scale.update(); n += 1
            if n == 5: first = float(d)
        last = float(d); step = (time.time() - t0) / n
        print(f"  a batch {load * 1000:.0f} ms, a step {step * 1000:.0f} ms, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB; one batch by heart {first:.3f} -> {last:.3f} in {n} steps", "ok" if last < 0.6 * first and torch.isfinite(p).all() else "WRONG", flush=True)


if __name__ == "__main__":
    main()
