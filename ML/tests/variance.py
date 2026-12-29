import sys; sys.path.insert(0,"ML")
import numpy as np, torch
from zvista import data
P=data.Pool("quick_train")
for f in ("hubert_base12","contentvec12"):
    a=getattr(P,"content_"+f); x=torch.from_numpy(np.asarray(a[::23],np.float32)).cuda().double()
    c=torch.cov(x.T); v=torch.linalg.eigvalsh(c).flip(0); print(f, len(x), {k: round(float(v[:k].sum()/v.sum()),4) for k in (64,128,192,256,384,512)})
