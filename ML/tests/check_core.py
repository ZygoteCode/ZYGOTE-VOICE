"""The closed form against a slow reference, streaming against whole, memory and speed of one training step."""
import sys, time
sys.path.insert(0, "ML")
import torch
from zvista import net
torch.manual_seed(1)
torch.cuda.set_per_process_memory_fraction(0.7)
m = net.Core().cuda()
print("weights", round(sum(p.numel() for p in m.parameters()) / 1e6, 2), "M, of them identity", round(sum(p.numel() for p in m.identity.parameters()) / 1e6, 2), "M; look-ahead", m.lookahead, "frames")
def rnd(B, T): return dict(content=torch.randn(B, T, 256).cuda(), perf=torch.randn(B, T, 8).cuda(), y=torch.randn(B, T, 160).cuda() * 8 - 30, wh=torch.rand(B, T).cuda().round(), wn=torch.rand(B, T).cuda())
r, q = rnd(2, 700), rnd(2, 200)
with torch.no_grad():
    g = m.identity(r["y"], r["perf"], r["content"], r["wn"])
    phi = m.phi(r["content"], r["perf"], g)
    op = m.adapt(phi, r["y"], r["wh"], r["wn"])
    x = m.extend(phi).double(); y = (r["y"] - m.base(phi)).double()
    for part, w in ((0, r["wh"]), (1, r["wn"])):  # least squares with the prior as extra rows
        L = torch.cat([x[0] * w[0, :, None].double().sqrt(), torch.diag((m.hold[part].double().exp()).sqrt())])
        R = torch.cat([y[0, :, 80 * part:80 * part + 80] * w[0, :, None].double().sqrt(), torch.zeros(161, 80, dtype=torch.float64).cuda()])
        ref = torch.linalg.lstsq(L, R).solution
        print("closed form against least squares, largest difference", float((op[0, :, 80 * part:80 * part + 80].double() - ref).abs().max()))
    whole = m.phi(q["content"], q["perf"], g)
    # the answer at frame t must not depend on what comes later than the look-ahead
    c2 = q["content"].clone(); c2[:, 100 + m.lookahead + 1:] += 5
    print("frames beyond the look-ahead change", float((m.phi(c2, q["perf"], g)[:, :101] - whole[:, :101]).abs().max()))
opt = torch.optim.AdamW(m.parameters(), 1e-3, fused=True)
scaler = torch.amp.GradScaler("cuda")
for B in (12, 24):
    r, q = rnd(B, 1200), rnd(B, 344)
    torch.cuda.reset_peak_memory_stats()
    for i in range(12):
        if i == 4: torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", torch.float16):
            a, b, g = m(r, q)
        loss = (a - q["y"]).abs().mean() + 0.3 * (b - q["y"]).abs().mean()
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    torch.cuda.synchronize()
    print(f"batch {B}: {(time.time() - t) / 8 * 1000:.0f} ms per step, {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, loss {float(loss):.2f}")
