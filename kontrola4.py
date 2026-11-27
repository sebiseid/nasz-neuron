# Test kontrolny ROBAK4: ten sam wytrenowany robak z wylaczonym zapachem (wzm[0]=wzm[1]=0).
import torch, sys
from robak4 import Robak4, test, dev
for s in [1, 2, 3]:
    r = Robak4().to(dev); r.load_state_dict(torch.load(f'robak4_seed{s}.pt', map_location=dev))
    z = test(r)
    with torch.no_grad(): r.wzm[0] = 0; r.wzm[1] = 0
    b = test(r)
    print(f"seed {s} | z zapachem: {z[0]:5.1f} / {z[1]:5.1f} / {z[2]:5.1f}% | BEZ zapachu: {b[0]:5.1f} / {b[1]:5.1f} / {b[2]:5.1f}%  (normalna/sciana/jeden nos)", flush=True)
