"""Training of the core by the clock. Started by hand and only on the owner's order; pilots carry their name.

    python -m zvista.train --name pilot --minutes 10 [--resume]        (inside ML/)"""
import argparse, copy, json, math, os, sys, time
import numpy as np
import torch

from . import baseline, data, judge, voice
from .keep import cut
from .batches import Corpus, Sampler, make_pairs, signature
from .losses import contrast, envelope_loss
from .muon import Muon
from .net import CORE_REACH, Core, shortened, weights

RUNS = data.audio.ROOT / "ML/runs"
POOLS = ("vctk_same", "vctk", "librivox", "aishell3", "tsp", "vocalset", "gtsinger")
if os.environ.get("ZV_REHEARSAL"):  # session.py: every session in small, to find what is wrong with the way before the way is long
    POOLS = ("vctk_same", "tsp", "vocalset")


def pairs_of(corpus, split, count):
    f = data.CACHE / (f"pairs_{split}.npz" if len(corpus.pools) > 3 else f"pairs_{split}_small.npz")
    if f.exists():
        P = dict(np.load(f))
        if "sign" in P and str(P["sign"]) == str(signature(corpus)):
            return P
    return make_pairs(corpus, count, file=f)


class Trainer:
    def __init__(self, a, corpus=None, pairs=None):
        self.a = a
        torch.manual_seed(a.seed)
        sys.setswitchinterval(2e-4)  # the threads that make the batches must not keep the one that feeds the card waiting
        torch.backends.cudnn.benchmark = True
        torch.cuda.set_per_process_memory_fraction(a.memory)
        self.dir = RUNS / a.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.m = Core(d=a.width, blocks=8, features=a.features, ahead=CORE_REACH[a.reach]).cuda()
        if a.start:
            z = torch.load(RUNS / a.start / "net.pt", map_location="cuda", weights_only=True)
            self.m.load_state_dict(shortened(z["net"], CORE_REACH[z["shape"]["reach"]], CORE_REACH[a.reach]))
        self.ema = copy.deepcopy(self.m).eval().requires_grad_(False)
        special, other, matrices = [], [], []
        for n, p in self.m.named_parameters():
            if p.ndim < 2 or "hold" in n or n.startswith(("features", "base")):
                special.append(p)
            elif a.muon and p.ndim == 2 and n.startswith(("blocks", "identity.blocks")) and min(p.shape) > 16:
                matrices.append((n, p))
            else:
                other.append(p)
        self.opt = torch.optim.AdamW([dict(params=other, weight_decay=0.02), dict(params=special, weight_decay=0.0)], a.lr, betas=(0.9, 0.98), fused=True)
        self.muon = Muon(matrices, a.muon, weight_decay=0.01) if matrices else None
        self.scale = torch.amp.GradScaler("cuda", 2.0 ** 13)
        self.step, self.spent, self.log = 0, 0.0, open(self.dir / "log.jsonl", "a")
        self.finish = None
        if a.resume and (self.dir / "last.pt").exists():
            s = torch.load(self.dir / "last.pt", map_location="cuda", weights_only=True)
            for k in self.kept():
                getattr(self, k).load_state_dict(s[k])
            self.step, self.spent = s["step"], s["spent"]
            print(f"goes on at step {self.step}, {self.spent / 60:.1f} minutes", flush=True)
        self.corpus = corpus or Corpus(POOLS, "train", ear=a.ear)
        self.pairs = pairs or pairs_of(self.corpus, "train", a.pairs)
        self.s = Sampler(self.corpus, self.pairs, a.voices, a.each, a.query, a.seed + self.step, a.swap, a.parallel, ears=a.ears, natural=not a.stretched)

    def kept(self):
        return ("m", "ema", "opt", "scale") + (("muon",) if self.muon else ())

    def rate(self, x):
        warm = 0.03
        return x / warm if x < warm else 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (x - warm) / (1 - warm))))

    @torch.no_grad()
    def borrow(self, r, q):
        """Half of the voices are asked as the plug-in asks them: with the words moved towards the sounds of their own reference (voice.lean)."""
        each = self.a.each
        for v in torch.nonzero(torch.rand(len(r["y"])) < 0.5)[:, 0].tolist():
            k = torch.nonzero(r["wn"][v] > 0.05)[:, 0]
            how = torch.where(r["perf"][v, k, 0] > 0.5, 1.0, -1.0) * r["wn"][v, k]
            s = slice(v * each, (v + 1) * each)
            c = q["content"][s]
            q["content"][s] = voice.lean(c.flatten(0, 1), q["perf"][s, :, 0].flatten(), (voice.steps(r["content"][v, k]), None, how), self.a.lean).view_as(c).to(c.dtype)

    def one(self, x, batch=None):
        """One step at the point x of the time (0..1). Returns the parts of the loss as tensors."""
        a, b = self.a, batch or self.s.next()
        r, q = b["ref"], b["query"]
        r["wh"], r["wn"], _ = weights(r["loud"], r["top"], r["perf"][..., 0], r["y"])
        r["wh"], r["wn"] = r["wh"] * r["mask"], r["wn"] * r["mask"]
        if a.lean:
            self.borrow(r, q)
        for g in self.opt.param_groups:
            g["lr"] = a.lr * self.rate(x)
        if self.muon:
            self.muon.param_groups[0]["lr"] = a.muon * self.rate(x)
        with torch.autocast("cuda", torch.float16):
            m = self.m
            g = m.identity(r["y"], r["perf"], r["content"], r["mask"])
            pr, pq = m.phi(r["content"], r["perf"], g), m.phi(q["content"], q["perf"], g.repeat_interleave(a.each, 0))
            y, y0 = m.answer(pq, m.adapt(pr, r["y"], r["wh"], r["wn"], r["seen"]).repeat_interleave(a.each, 0)), m.answer(pq)
            one = slice(None, None, a.each)  # one sentence of every voice is enough to compare the voices
            g2 = m.identity(q["y"][one], q["perf"][one], q["content"][one], (q["fit"][one] > 0).float())
        each, move = envelope_loss(y, q)
        first, _ = envelope_loss(y0, q)
        real = q["real"]
        own = 1 - real
        # The changes from frame to frame are compared where they are known to the frame: in what the voice itself has said. Where two
        # sentences were laid over each other the best answer to doubtful timing is a flat one.
        if not a.stretched:  # real pairs lie in the time of the target: the movement is his own there too
            own = torch.ones_like(real)
        loss = each.mean() + 0.5 * (move * own).sum() / own.sum().clamp(min=1) + 0.3 * first.mean()
        own = 1 - real
        # the voice in the answer has to be the voice of the reference, whoever spoke the words
        c = contrast(g, g2, 1)
        loss = loss + 0.05 * c
        parts = dict(own=(each * own).sum() / own.sum().clamp(min=1), pair=(each * real).sum() / real.sum().clamp(min=1), move=(move * own).sum() / own.sum().clamp(min=1), prior=first.mean(), voice=c)
        self.m.zero_grad(set_to_none=True)
        self.scale.scale(loss).backward()
        self.scale.unscale_(self.opt)
        if self.muon:
            self.scale.unscale_(self.muon)
        n = torch.nn.utils.clip_grad_norm_(self.m.parameters(), a.clip)
        self.scale.step(self.opt)
        if self.muon:
            self.scale.step(self.muon)
        self.scale.update()
        self.step += 1
        with torch.no_grad():
            k = min(a.ema, (1 + self.step) / (10 + self.step))
            torch._foreach_lerp_(list(self.ema.parameters()), list(self.m.parameters()), 1 - k)
            for u, v in zip(self.ema.buffers(), self.m.buffers()):
                u.copy_(v)
        parts.update(loss=loss.detach(), slope=n)
        return {k: v.detach() for k, v in parts.items()}

    def save(self):
        s = {k: getattr(self, k).state_dict() for k in self.kept()}
        s.update(step=self.step, spent=self.spent)
        torch.save(s, self.dir / "new.pt")
        (self.dir / "new.pt").replace(self.dir / "last.pt")
        torch.save(dict(net=self.ema.state_dict(), shape=dict(d=self.a.width, features=self.a.features, reach=self.a.reach), step=self.step, minutes=self.spent / 60, finish=self.finish.state() if self.finish else None), self.dir / "net.pt")

    def run(self, exam=None):
        a, t0, total = self.a, time.time() - self.spent, self.a.minutes * 60
        # By the clock, or by the number of steps: comparisons on a card that others use too are only fair by steps.
        x = lambda: self.step / a.steps if a.steps else (time.time() - t0) / total
        mean, next_look = {}, x() + 1 / a.looks
        said = kept = time.time()
        while x() < 1:
            p = self.one(x())
            for k, v in p.items():
                mean.setdefault(k, []).append(v)
            if self.step % 50 == 0:
                r = {k: round(float(torch.stack([x.float() for x in v]).nanmean()), 3) for k, v in mean.items()}
                r.update(step=self.step, minutes=round((time.time() - t0) / 60, 2), ms=round((time.time() - said) / 50 * 1000), scale=self.scale.get_scale())
                said, mean = time.time(), {}
                self.log.write(json.dumps(r) + "\n"); self.log.flush()
                if self.step % 250 == 0:
                    print(r, flush=True)
                if not math.isfinite(r["loss"]):
                    raise FloatingPointError("the loss is no number any more")
            self.spent = time.time() - t0
            if time.time() - kept > 300 or cut(self.step):
                self.save(); kept = time.time()
                if cut(self.step):
                    os._exit(3)
            if exam is not None and x() > next_look:
                next_look += 1 / a.looks
                self.save()
                print(judge.show(f"step {self.step}", exam.run(judge.of_network(self.ema), limit=60)), flush=True)
                said = time.time()
        self.spent = time.time() - t0
        self.save()
        self.s.close()


def arguments(extra=()):
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True); p.add_argument("--minutes", type=float, default=0); p.add_argument("--steps", type=int, default=0, help="instead of minutes")
    p.add_argument("--reach", default="studio"); p.add_argument("--width", type=int, default=256); p.add_argument("--features", type=int, default=160)
    p.add_argument("--voices", type=int, default=16); p.add_argument("--each", type=int, default=3); p.add_argument("--query", type=int, default=344)
    p.add_argument("--ear", default=None, help="Listener whose hearing is in the caches (train_listener.fill)"); p.add_argument("--ears", type=float, default=0.85, help="share of the episodes that hear through it")
    p.add_argument("--muon", type=float, default=0.0, help="rate of the orthogonal steps for the matrices of the blocks; 0: AdamW for all")
    p.add_argument("--lr", type=float, default=1.2e-3); p.add_argument("--clip", type=float, default=3.0); p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--swap", type=float, default=0.6); p.add_argument("--parallel", type=float, default=0.7); p.add_argument("--pairs", type=int, default=16000)
    p.add_argument("--memory", type=float, default=0.75); p.add_argument("--looks", type=int, default=5); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--stretched", action="store_true", help="real pairs in the time of the source, as before 25 December")
    p.add_argument("--lean", type=float, default=0.0, help="half of the voices are asked in their own accent, so far (voice.ACCENT)")
    p.add_argument("--resume", action="store_true"); p.add_argument("--start", default=None, help="trained run with more patience to begin from")
    return p.parse_args(extra or None)


if __name__ == "__main__":
    a = arguments()
    valid = Corpus(POOLS, "valid", ear=a.ear)
    exam = judge.Exam(valid, pairs_of(valid, "valid", 1500))
    t = Trainer(a)
    (t.dir / "arguments.json").write_text(json.dumps(vars(a), indent=1))
    print(f"{len(t.corpus.names)} voices, {sum(i['n'] for i in t.corpus.items) * 512 / 44100 / 3600:.1f} hours, {len(t.pairs['a'])} pairs", flush=True)
    t.run(exam)
    t.finish = voice.of_network(t.ema, exam)
    t.save()
    for sec in (3, 10, 30, 90):
        print(judge.show(f"{a.name}, {sec} s", exam.run(judge.of_network(t.ema), sec)))
    print(judge.show("without the operator", exam.run(judge.of_network(t.ema, False), 30)))
    print(judge.show("operator, no network", exam.run(baseline.converter(baseline.learn(t.corpus), 1.0), 30)))
    print(judge.show("shift of the means", exam.run(judge.shift_of_means, 30)))
