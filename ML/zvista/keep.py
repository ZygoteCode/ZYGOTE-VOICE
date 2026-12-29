"""A training that is cut off (power, an update, another program that needs the card) goes on where it was."""
import os, time

import torch


def cut(step):
    """The rehearsal of the sessions pulls the plug at this step (session.py)."""
    return step == int(os.environ.get("ZV_CUT", -1))


class Keep:
    """parts: {name: module, optimiser or scaler}. Every five minutes everything is written beside the run, then the old file goes."""
    def __init__(self, folder, parts, every=300.0):
        self.file, self.parts, self.every, self.last = folder / "last.pt", parts, every, time.time()

    def load(self):
        """(steps done, seconds spent); (0, 0) when there is nothing to go on with."""
        if not self.file.exists():
            return 0, 0.0
        s = torch.load(self.file, map_location="cuda", weights_only=True)
        for k, p in self.parts.items():
            p.load_state_dict(s[k])
        print(f"goes on at step {s['step']}, {s['spent'] / 60:.1f} minutes", flush=True)
        return s["step"], s["spent"]

    def save(self, step, spent, now=False):
        now = now or cut(step)
        if not now and time.time() - self.last < self.every:
            return
        self.last = time.time()
        new = self.file.with_suffix(".new")
        torch.save({k: p.state_dict() for k, p in self.parts.items()} | dict(step=step, spent=spent), new)
        os.replace(new, self.file)
        if cut(step):
            os._exit(3)

    def done(self):
        self.file.unlink(missing_ok=True)
