# Neuron z drzewem dendrytycznym (blizej C. elegans niz nasz_neuron.py).
#   - galezie (4), kazda z odcinkow (3): daleki -> srodkowy -> bliski -> cialo
#   - kazdy odcinek ma wlasne synapsy (tylko 6 z 24 wejsc, jak skupiska synaps)
#   - kazdy odcinek ma wlasne napiecie, wyciek i "kolec dendrytyczny" (lokalny skok napiecia po progu)
#   - napiecie plynie po kablu miedzy sasiednimi odcinkami az do ciala (tlumi sie po drodze)
#   - cialo zbiera galezie i daje plynny sygnal (tanh), bez impulsow
# Uruchom: python3 -u drzewo.py 97 32 64 128
import torch, torch.nn as nn, sys, time

P = int(sys.argv[1]) if len(sys.argv) > 1 else 97
ROZMIARY = [int(x) for x in sys.argv[2:]] or [32, 64, 128]
KROKI_UCZENIA = 30000
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('licze na:', torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU', flush=True)

class Drzewo(nn.Module):
    def __init__(self, wejscia, n, galezie=4, odcinki=3, synapsy_na_odcinek=6, czas=6):
        super().__init__()
        self.G, self.S, self.czas = galezie, odcinki, czas
        g = torch.Generator().manual_seed(123)
        maska = torch.zeros(n, galezie, odcinki, wejscia)
        for i in range(n):
            for j in range(galezie):
                for k in range(odcinki):
                    maska[i, j, k, torch.randperm(wejscia, generator=g)[:synapsy_na_odcinek]] = 1
        self.register_buffer('maska', maska)
        self.w = nn.Parameter(torch.randn(n, galezie, odcinki, wejscia) * synapsy_na_odcinek ** -0.5)
        self.prog = nn.Parameter(torch.zeros(n, galezie, odcinki))          # prog kolca dendrytycznego
        self.kolec = nn.Parameter(torch.full((n, galezie, odcinki), -1.0))  # sila kolca
        self.wyciek = nn.Parameter(torch.zeros(n, galezie, odcinki))        # wyciek kazdego odcinka
        self.kabel = nn.Parameter(torch.zeros(n, galezie))                  # przewodzenie wzdluz galezi
        self.wyciek_ciala = nn.Parameter(torch.zeros(n))
        self.dt = 0.5

    def forward(self, x):                                   # x: [B, wejscia]
        n, G, S, I = self.w.shape                            # (szybsza wersja: te same rachunki, mniej malych operacji)
        prad = (x @ (self.w * self.maska).reshape(-1, I).T).view(-1, n, G, S)
        l = torch.sigmoid(self.wyciek); k = torch.sigmoid(self.kabel)[..., None]
        ls = torch.sigmoid(self.wyciek_ciala); amp = nn.functional.softplus(self.kolec)
        dt = self.dt; a = 1 - dt * l - 2 * dt * k; dk = dt * k; dprad = dt * prad; kc = k[..., 0]
        v = torch.zeros_like(prad)                          # napiecie odcinkow [B,n,G,S]
        c = prad.new_zeros(prad.shape[:2])                  # napiecie ciala [B,n]
        for _ in range(self.czas):
            u = v + amp * torch.sigmoid(4 * (v - self.prog))            # odcinek po kolcu
            sasiedzi = torch.cat([u[..., :1], u[..., :-1]], -1) + torch.cat([u[..., 1:], c[:, :, None, None].expand(-1, -1, G, 1)], -1)
            v_nowe = a * v + dprad + dk * sasiedzi
            c = c + dt * (-ls * c + (kc * (u[..., -1] - c[..., None])).mean(-1))
            v = v_nowe
        return torch.tanh(c)

class Model(nn.Module):
    def __init__(self, n, d=12):
        super().__init__()
        self.emb = nn.Embedding(P, d)
        self.neurony = Drzewo(2 * d, n)
        self.wyjscie = nn.Linear(n, P)
    def forward(self, a, b):
        return self.wyjscie(self.neurony(torch.cat([self.emb(a), self.emb(b)], -1)))

torch.manual_seed(0)
a = torch.arange(P).repeat_interleave(P); b = torch.arange(P).repeat(P); y = (a + b) % P
a, b, y = a.to(dev), b.to(dev), y.to(dev)
idx = torch.randperm(P * P, device=dev); n_tr = int(0.4 * P * P)
tr, te = idx[:n_tr], idx[n_tr:]

for n in ROZMIARY:
    torch.manual_seed(1)
    m = Model(n).to(dev)
    try:                                                   # sklejanie operacji (torch.compile) - jesli sie da
        m.neurony.forward = torch.compile(m.neurony.forward)
    except Exception as e: print('bez kompilacji:', e)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1.0)
    acc = lambda i: (m(a[i], b[i]).argmax(-1) == y[i]).float().mean().item() * 100
    synapsy = int(m.neurony.maska.sum().item())
    t0 = time.time(); skok = None
    for step in range(1, KROKI_UCZENIA + 1):
        loss = nn.functional.cross_entropy(m(a[tr], b[tr]), y[tr])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0:
            with torch.no_grad():
                at = acc(te)
                if skok is None and at > 50: skok = step
                print(f"   krok {step:5d} | widziane {acc(tr):5.1f}% | NIEwidziane {at:5.1f}% | strata {loss.item():.4f}", flush=True)
    with torch.no_grad():
        F = torch.fft.rfft(m.emb.weight.float().cpu(), dim=0).abs().pow(2).sum(1)[1:]
        top = sorted((F.argsort(descending=True)[:5] + 1).tolist())
        udzial = (F.sort(descending=True).values[:5].sum() / F.sum() * 100).item()
        print(f"DRZEWO neuronow: {n:4d} | synaps: {synapsy:6d} | widziane: {acc(tr):5.1f}% | NIEwidziane: {acc(te):5.1f}%"
              f" | skok: {skok} | fale {top} ({udzial:.0f}%) | czas {time.time()-t0:5.0f} s", flush=True)
