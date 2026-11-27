# Test "rowne synapsy": STARY (~480x12), DRZEWO (~160x36), ROBAK4 (~5800) w TYM SAMYM srodowisku co ROBAK4.
# STARY i DRZEWO dostaja te same informacje co czuciowe ROBAK4: wzrost/spadek zapachu z jednego punktu + faze glowy.
# Uruchom: python3 -u rowne.py stary|drzewo|robak4 [seedy] [iteracje]
import torch, torch.nn as nn, sys, time, math
import robak4 as R
from robak import Stary, Drzewo
dev = R.dev

class Zwykly(nn.Module):
    def __init__(self, rodzaj, n):
        super().__init__(); self.neurony = rodzaj(6, n); self.ster = nn.Linear(n, 2)
    def ruch(self, we):
        o = self.ster(self.neurony(we)); return 0.5 * torch.tanh(o[:, 0]), torch.sigmoid(o[:, 1] - 4)

def plywaj_zw(r, jx, jy, kat0, sciana, nos):
    B = jx.shape[0]; x = torch.zeros(B, device=dev); y = torch.zeros(B, device=dev); kat = kat0.clone(); poprz = None; odl = []
    for t in range(R.KROKI_CZASU):
        faza = 0.6 * math.sin(0.8 * t); glowa = kat + faza + nos
        s = R.zapach(x + 0.05 * torch.cos(glowa), y + 0.05 * torch.sin(glowa), jx, jy)
        ds = torch.zeros_like(s) if poprz is None else s - poprz; poprz = s
        jed = torch.ones_like(s)
        we = torch.stack([40 * ds.clamp(min=0), 40 * (-ds).clamp(min=0), s, jed * math.sin(0.8 * t), jed * math.cos(0.8 * t), jed], 1)
        skret, cof = r.ruch(we)
        kat = kat + skret; v = R.PREDKOSC * (1 - 2 * cof)
        x = x + v * torch.cos(kat); y = y + v * torch.sin(kat)
        rr = torch.sqrt(x ** 2 + y ** 2 + 1e-9); sk = torch.where(sciana, (1 / rr).clamp(max=1), torch.ones_like(rr)); x, y = x * sk, y * sk
        odl.append(torch.sqrt((x - jx) ** 2 + (y - jy) ** 2))
    return None, torch.stack(odl)

def ile_synaps(nazwa, r):
    if nazwa == 'robak4': return len(R.chem) + len(R.el)
    if nazwa == 'drzewo': return int(r.neurony.maska.sum())
    return r.neurony.w.numel()

def ucz(nazwa, seed, iteracje):
    torch.manual_seed(seed)
    if nazwa == 'robak4': r = R.Robak4().to(dev); pl = R.plywaj; lr = R.LR
    else: r = Zwykly(Stary if nazwa == 'stary' else Drzewo, 480 if nazwa == 'stary' else 160).to(dev); pl = plywaj_zw; lr = 3e-3
    opt = torch.optim.Adam(r.parameters(), lr=lr); t0 = time.time()
    def test():
        w = []
        with torch.no_grad():
            for rodz in range(3):
                jx, jy, k, sc, nos = R.zestaw(200, 999 + rodz, rodz); o = pl(r, jx, jy, k, sc, nos)[1]
                d = o < 0.05; w.append(d.any(0).float().mean().item() * 100)
        return w
    pierwszy100 = None
    for it in range(iteracje + 1):
        if it > 0:
            strata = pl(r, *R.zestaw(R.BATCH, seed * 100000 + it))[1].mean()
            opt.zero_grad(); strata.backward(); nn.utils.clip_grad_norm_(r.parameters(), 1.0); opt.step()
        if it % 50 == 0:
            w = test()
            if pierwszy100 is None and min(w) >= 99: pierwszy100 = it
            print(f"{nazwa} seed {seed} | krok {it:3d} | normalna {w[0]:5.1f}% | sciana {w[1]:5.1f}% | jeden nos {w[2]:5.1f}% | {time.time()-t0:4.0f} s", flush=True)
    print(f"{nazwa} seed {seed} | synapsy {ile_synaps(nazwa, r)} | parametry {sum(p.numel() for p in r.parameters())} | pierwsze >=99% wszedzie: krok {pierwszy100}", flush=True)
    return w + [pierwszy100 if pierwszy100 is not None else float('nan')]

if __name__ == '__main__':
    nazwa = sys.argv[1]; seedy = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else '1,2,3').split(',')]
    it = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    w = torch.tensor([ucz(nazwa, s, it) for s in seedy])
    sr, sd = w.mean(0), w.std(0)
    print(f"ROWNE {nazwa.upper()} {len(seedy)} seedy | normalna {sr[0]:.1f}±{sd[0]:.1f} | sciana {sr[1]:.1f}±{sd[1]:.1f} | jeden nos {sr[2]:.1f}±{sd[2]:.1f} | krok do 99%: {w[:,3].tolist()}", flush=True)
