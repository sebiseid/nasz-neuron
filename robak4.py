# ROBAK4: caly robak na prawdziwej mapie polaczen (Fenyves i in. 2020, dane/data.csv).
# Odtworzony z opisu w PRZEKAZANIE.md (sekcja 6) + plan naprawy:
#   g_chem ograniczone z gory (G_MAX), mniejszy start, mniejszy lr, kilka seedow.
# Uruchom:  python3 -u robak4.py [seedy] [iteracje]     np. python3 -u robak4.py 1,2,3 400
import torch, torch.nn as nn, csv, sys, time, math

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
KROKI_CZASU, PREDKOSC, BATCH = 120, 0.02, 64
LR, G_START, G_MAX = 3e-3, -2.0, -0.7          # naprawa: bylo lr 1e-2, start -1.4, bez limitu

# ---------- mapa polaczen ----------
wiersze = [w for w in csv.DictReader(open('data/data.csv'), delimiter=';') if w['Type']]
nazwy = sorted({w['Source'] for w in wiersze} | {w['Target'] for w in wiersze})
idx = {n: i for i, n in enumerate(nazwy)}; NN = len(nazwy)
chem = [w for w in wiersze if w['Type'] == 'chemical']
el = [w for w in wiersze if w['Type'] == 'electrical']
cel = torch.tensor([idx[w['Target']] for w in chem]); zrodlo = torch.tensor([idx[w['Source']] for w in chem])
liczba = torch.tensor([float(w['Synapses']) for w in chem])
plus = torch.tensor([float(w['Pred_pol'] == '+') for w in chem])
minus = torch.tensor([float(w['Pred_pol'] == '-') for w in chem])
wolny = 1 - plus - minus                        # zlozone + brak przewidywania
gap = torch.zeros(NN, NN)
for w in el: gap[idx[w['Target']], idx[w['Source']]] += float(w['Synapses'])
gap = torch.maximum(gap, gap.T)                 # elektryczne sa symetryczne
def grupa(*przedr): return torch.tensor([i for n, i in idx.items() if n.startswith(przedr)])
CZUCIE = [idx[n] for n in ('ASEL', 'ASER', 'AWCL', 'AWCR')]
DOR, WEN, AVA = grupa('SMDD', 'RMDD'), grupa('SMDV', 'RMDV'), grupa('AVAL', 'AVAR')

class Robak4(nn.Module):
    def __init__(self):
        super().__init__()
        for n, t in dict(cel=cel, zrodlo=zrodlo, ln=torch.log1p(liczba), plus=plus, minus=minus,
                         wolny=wolny, gap=gap, dor=DOR, wen=WEN, ava=AVA, czucie=torch.tensor(CZUCIE)).items():
            self.register_buffer(n, t)
        self.sila = nn.Parameter(torch.zeros(len(chem)))
        self.znak_wolny = nn.Parameter(torch.randn(len(chem)) * 0.1)
        self.g_chem = nn.Parameter(torch.tensor(G_START))
        self.g_gap = nn.Parameter(torch.tensor(0.0))
        self.prog = nn.Parameter(torch.zeros(NN))
        self.wzm = nn.Parameter(torch.tensor([6., 6., 4., -4.]))
    def macierze(self):
        g = self.g_chem.clamp(max=G_MAX)
        w = torch.exp(self.sila.clamp(-1.4, 1.4)) * self.ln * (self.plus - self.minus + self.wolny * torch.tanh(self.znak_wolny)) * torch.exp(g)
        W = torch.zeros(NN, NN, device=w.device).index_put((self.cel, self.zrodlo), w, accumulate=True)
        W = W / (1 + 0.02 * W.abs().sum(1, keepdim=True))
        G = self.gap * torch.exp(self.g_gap); G = G / (1 + G.sum(1, keepdim=True))
        return W, G
    def krok(self, V, prad, W, G):
        for _ in range(2):                      # 2 kroki Eulera po 0.5 na ruch
            a = torch.tanh(V - self.prog)
            V = V + 0.5 * (-V + a @ W.T + V @ G.T - V * G.sum(1) + prad)
        a = torch.tanh(V - self.prog)
        skret = 0.5 * torch.tanh(self.wzm[2] * (a[:, self.dor].mean(1) - a[:, self.wen].mean(1)))
        cofanie = torch.sigmoid(6 * a[:, self.ava].mean(1) + self.wzm[3])
        return V, skret, cofanie

def zapach(px, py, jx, jy): return 1 / (1 + 5 * torch.sqrt((px - jx) ** 2 + (py - jy) ** 2 + 1e-6))

def plywaj(r, jx, jy, kat0, sciana, nos):
    B = jx.shape[0]; W, G = r.macierze()
    x = torch.zeros(B, device=dev); y = torch.zeros(B, device=dev); kat = kat0.clone()
    V = torch.zeros(B, NN, device=dev); poprz = None; odl, tor = [], []
    for t in range(KROKI_CZASU):
        glowa = kat + 0.6 * math.sin(0.8 * t) + nos   # jeden punkt czucia, kolysanie glowy
        s = zapach(x + 0.05 * torch.cos(glowa), y + 0.05 * torch.sin(glowa), jx, jy)
        ds = torch.zeros_like(s) if poprz is None else s - poprz; poprz = s
        prad = torch.zeros(B, NN, device=dev)
        wzrost, spadek = 40 * ds.clamp(min=0), 40 * (-ds).clamp(min=0)
        prad[:, r.czucie[0]] = r.wzm[0] / 6 * wzrost
        prad[:, r.czucie[1]] = prad[:, r.czucie[2]] = prad[:, r.czucie[3]] = r.wzm[1] / 6 * spadek
        V, skret, cof = r.krok(V, prad, W, G)
        kat = kat + skret; v = PREDKOSC * (1 - 2 * cof)
        x = x + v * torch.cos(kat); y = y + v * torch.sin(kat)
        rr = torch.sqrt(x ** 2 + y ** 2 + 1e-9)          # sciana: okragla arena r <= 1
        sk = torch.where(sciana, (1 / rr).clamp(max=1), torch.ones_like(rr)); x, y = x * sk, y * sk
        odl.append(torch.sqrt((x - jx) ** 2 + (y - jy) ** 2)); tor.append(torch.stack([x, y], 1))
    return torch.stack(tor), torch.stack(odl)

def zestaw(B, ziarno, rodzaj=None):
    """rodzaj: 0 normalna, 1 sciana (jedzenie przy brzegu areny), 2 jeden nos (czucie z boku). None = mieszanka."""
    g = torch.Generator().manual_seed(ziarno)
    rodz = torch.randint(0, 3, (B,), generator=g) if rodzaj is None else torch.full((B,), rodzaj)
    r = torch.where(rodz == 1, 0.8 + 0.15 * torch.rand(B, generator=g), 0.5 + 0.4 * torch.rand(B, generator=g))
    a = 2 * math.pi * torch.rand(B, generator=g); k = 2 * math.pi * torch.rand(B, generator=g)
    nos = torch.where(rodz == 2, torch.full((B,), 0.5), torch.zeros(B))
    return [t.to(dev) for t in ((r * torch.cos(a)), (r * torch.sin(a)), k, rodz == 1, nos)]

def test(r):
    wynik = []
    with torch.no_grad():
        for rodz in range(3):
            jx, jy, k, sc, nos = zestaw(200, 999 + rodz, rodz)
            _, o = plywaj(r, jx, jy, k, sc, nos)
            wynik.append((o < 0.05).any(0).float().mean().item() * 100)
    return wynik

def ucz(seed, iteracje):
    torch.manual_seed(seed); r = Robak4().to(dev)
    opt = torch.optim.Adam(r.parameters(), lr=LR); t0 = time.time()
    for it in range(iteracje + 1):
        if it > 0:
            _, odl = plywaj(r, *zestaw(BATCH, seed * 100000 + it))
            strata = odl.mean()
            if not torch.isfinite(strata): print('  NaN!', flush=True); break
            opt.zero_grad(); strata.backward(); nn.utils.clip_grad_norm_(r.parameters(), 1.0); opt.step()
        if it % 50 == 0:
            n, s, j = test(r)
            print(f"seed {seed} | krok {it:3d} | normalna {n:5.1f}% | sciana {s:5.1f}% | jeden nos {j:5.1f}% | g_chem {r.g_chem.item():+.2f} | {time.time()-t0:4.0f} s", flush=True)
    torch.save(r.state_dict(), f'robak4_seed{seed}.pt')
    return test(r)

if __name__ == '__main__':
    print('licze na:', torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU', '| neurony:', NN,
          '| chem:', len(chem), '| elektr.:', len(el), '| DOR/WEN/AVA:', len(DOR), len(WEN), len(AVA), flush=True)
    seedy = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else '1,2,3').split(',')]
    iteracje = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    wyniki = torch.tensor([ucz(s, iteracje) for s in seedy])
    sr, rozrzut = wyniki.mean(0), (wyniki.std(0) if len(seedy) > 1 else torch.zeros(3))
    print(f"ROBAK4 {len(seedy)} seedy | normalna {sr[0]:.1f}±{rozrzut[0]:.1f}% | sciana {sr[1]:.1f}±{rozrzut[1]:.1f}% | jeden nos {sr[2]:.1f}±{rozrzut[2]:.1f}%", flush=True)
