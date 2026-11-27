# Robak szuka jedzenia po zapachu. Dwa robaki naraz: STARY neuron i DRZEWO.
#   - robak ma 2 nosy (lewy, prawy) i czuje zapach jedzenia (im blizej, tym mocniej)
#   - plynie stale do przodu, a neurony decyduja tylko, jak skrecic
#   - uczymy oba na tych samych planszach, potem ogladasz je obok siebie
# Uruchom oba naraz, a potem pokaz:
#   python3 -u robak.py ucz stary & python3 -u robak.py ucz drzewo & wait; python3 robak.py pokaz
import torch, torch.nn as nn, sys, time, math

N = 16
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('licze na:', torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU', flush=True)
WEJSCIA, KROKI_CZASU, PREDKOSC, ITERACJE = 6, 120, 0.02, 400

class Stary(nn.Module):                       # jak w nasz_neuron.py
    def __init__(self, wejscia, n, galezie=2, kroki=3):
        super().__init__()
        self.kroki = kroki
        self.w = nn.Parameter(torch.randn(n, galezie, wejscia) * wejscia ** -0.5)
        self.b = nn.Parameter(torch.zeros(n, galezie))
        self.laczenie = nn.Parameter(torch.ones(n, galezie) / galezie)
        self.wyciek = nn.Parameter(torch.zeros(n))
    def forward(self, x):
        g = torch.tanh(torch.einsum("bi,ngi->bng", x, self.w) + self.b)
        we = (g * self.laczenie).sum(-1); z = torch.sigmoid(self.wyciek)
        v = torch.zeros_like(we)
        for _ in range(self.kroki): v = z * v + (1 - z) * we
        return torch.tanh(v)

class Drzewo(nn.Module):                      # jak w drzewo.py
    def __init__(self, wejscia, n, galezie=4, odcinki=3, synapsy_na_odcinek=3, czas=6):
        super().__init__()
        g = torch.Generator().manual_seed(123)
        maska = torch.zeros(n, galezie, odcinki, wejscia)
        for i in range(n):
            for j in range(galezie):
                for k in range(odcinki):
                    maska[i, j, k, torch.randperm(wejscia, generator=g)[:synapsy_na_odcinek]] = 1
        self.register_buffer('maska', maska); self.czas = czas; self.dt = 0.5
        self.w = nn.Parameter(torch.randn(n, galezie, odcinki, wejscia) * synapsy_na_odcinek ** -0.5)
        self.prog = nn.Parameter(torch.zeros(n, galezie, odcinki))
        self.kolec = nn.Parameter(torch.full((n, galezie, odcinki), -1.0))
        self.wyciek = nn.Parameter(torch.zeros(n, galezie, odcinki))
        self.kabel = nn.Parameter(torch.zeros(n, galezie))
        self.wyciek_ciala = nn.Parameter(torch.zeros(n))
    def forward(self, x):
        prad = torch.einsum('bi,ngsi->bngs', x, self.w * self.maska)
        l = torch.sigmoid(self.wyciek); k = torch.sigmoid(self.kabel)[..., None]
        ls = torch.sigmoid(self.wyciek_ciala); amp = nn.functional.softplus(self.kolec)
        v = torch.zeros_like(prad); c = prad.new_zeros(prad.shape[:2])
        for _ in range(self.czas):
            u = v + amp * torch.sigmoid(4 * (v - self.prog))
            dalej = torch.cat([u[..., :1], u[..., :-1]], -1)
            blizej = torch.cat([u[..., 1:], c[:, :, None, None].expand_as(u[..., :1])], -1)
            v = v + self.dt * (-l * v + prad + k * (dalej + blizej - 2 * v))
            c = c + self.dt * (-ls * c + (k[..., 0] * (u[..., -1] - c[..., None])).mean(-1))
        return torch.tanh(c)

class Robak(nn.Module):
    def __init__(self, rodzaj, n):
        super().__init__()
        self.neurony = rodzaj(WEJSCIA, n)
        self.ster = nn.Linear(n, 1)            # neurony ruchowe -> skret
    def skret(self, x): return 0.5 * torch.tanh(self.ster(self.neurony(x)))[:, 0]

def zapach(px, py, jx, jy): return 1 / (1 + 5 * torch.sqrt((px - jx) ** 2 + (py - jy) ** 2 + 1e-6))

def plywaj(robak, jx, jy, kat0):
    """Zwraca tory robakow [czas, B, 2] i odleglosci [czas, B]."""
    B = jx.shape[0]
    x = torch.zeros(B, device=dev); y = torch.zeros(B, device=dev); kat = kat0.clone()
    poprz = torch.zeros(B, device=dev); tor, odl = [], []
    for _ in range(KROKI_CZASU):
        lx, ly = x + 0.05 * torch.cos(kat + 0.5), y + 0.05 * torch.sin(kat + 0.5)
        rx, ry = x + 0.05 * torch.cos(kat - 0.5), y + 0.05 * torch.sin(kat - 0.5)
        sl, sr = zapach(lx, ly, jx, jy), zapach(rx, ry, jx, jy); s = (sl + sr) / 2
        we = torch.stack([sl, sr, 20 * (sl - sr), 20 * (s - poprz), s, torch.ones_like(s)], 1)
        kat = kat + robak.skret(we); poprz = s
        x = x + PREDKOSC * torch.cos(kat); y = y + PREDKOSC * torch.sin(kat)
        tor.append(torch.stack([x, y], 1)); odl.append(torch.sqrt((x - jx) ** 2 + (y - jy) ** 2))
    return torch.stack(tor), torch.stack(odl)

def plansze(B, ziarno):
    g = torch.Generator().manual_seed(ziarno)
    r = 0.5 + 0.4 * torch.rand(B, generator=g); a = 2 * math.pi * torch.rand(B, generator=g)
    k = 2 * math.pi * torch.rand(B, generator=g)
    return (r * torch.cos(a)).to(dev), (r * torch.sin(a)).to(dev), k.to(dev)

def ucz(nazwa, rodzaj):
    torch.manual_seed(1)
    robak = Robak(rodzaj, N).to(dev)
    opt = torch.optim.Adam(robak.parameters(), lr=3e-3)
    tx, ty, tk = plansze(200, 999)            # plansze testowe, NIE do uczenia
    t0 = time.time()
    for it in range(0, ITERACJE + 1):
        if it > 0:
            jx, jy, k = plansze(128, it)
            _, odl = plywaj(robak, jx, jy, k)
            strata = odl.mean()
            opt.zero_grad(); strata.backward()
            nn.utils.clip_grad_norm_(robak.parameters(), 1.0); opt.step()
        if it % 50 == 0:
            with torch.no_grad():
                _, o = plywaj(robak, tx, ty, tk)
                dotarl = o < 0.05
                trafione = dotarl.any(0).float().mean().item() * 100
                kiedy = torch.where(dotarl.any(0), dotarl.float().argmax(0).float(), torch.tensor(float(KROKI_CZASU), device=dev)).mean().item()
            print(f"{nazwa:6s} | krok {it:3d} | dociera do jedzenia: {trafione:5.1f}% | srednio po {kiedy:5.1f} ruchach | czas {time.time()-t0:4.0f} s", flush=True)
    return robak

RODZAJE = {'STARY': Stary, 'DRZEWO': Drzewo}
if __name__ == '__main__':
    tryb = sys.argv[1] if len(sys.argv) > 1 else 'pokaz'
    if tryb == 'ucz':
        nazwa = sys.argv[2].upper()
        torch.save(ucz(nazwa, RODZAJE[nazwa]).state_dict(), f'robak_{nazwa.lower()}.pt')
        print(f"{nazwa} gotowy, zapisany w robak_{nazwa.lower()}.pt", flush=True); sys.exit()
    roboty = {}
    for nazwa, rodzaj in RODZAJE.items():
        r = Robak(rodzaj, N).to(dev); r.load_state_dict(torch.load(f'robak_{nazwa.lower()}.pt', map_location=dev)); roboty[nazwa] = r
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    jx, jy, k = plansze(6, 2026)              # 6 nowych plansz, te same dla obu
    with torch.no_grad():
        tory = {n: plywaj(r, jx, jy, k)[0].cpu() for n, r in roboty.items()}
    fig, osie = plt.subplots(1, 2, figsize=(11, 5.5))
    elementy = []
    for os_, (nazwa, tor) in zip(osie, tory.items()):
        os_.set_xlim(-1.2, 1.2); os_.set_ylim(-1.2, 1.2); os_.set_aspect('equal'); os_.set_title(nazwa)
        jedzenie, = os_.plot([], [], 'o', color='green', ms=14)
        slad, = os_.plot([], [], '-', color='gray', lw=1)
        glowa, = os_.plot([], [], 'o', color='red', ms=7)
        elementy.append((tor, jedzenie, slad, glowa))
    def klatka(i):
        p, t = divmod(i, KROKI_CZASU)
        p %= 6
        for tor, jedzenie, slad, glowa in elementy:
            jedzenie.set_data([jx[p].item()], [jy[p].item()])
            slad.set_data(tor[:t + 1, p, 0], tor[:t + 1, p, 1])
            glowa.set_data([tor[t, p, 0]], [tor[t, p, 1]])
        fig.suptitle(f"plansza {p + 1}/6   (zielone = jedzenie, czerwone = robak)")
        return []
    anim = FuncAnimation(fig, klatka, frames=6 * KROKI_CZASU, interval=30)
    import matplotlib, subprocess
    if matplotlib.get_backend().lower() in ('agg', 'pdf', 'svg', 'ps', 'cairo'):
        print('brak okna - zapisuje film robaki.gif (chwile potrwa)...', flush=True)
        anim.save('robaki.gif', fps=30)
        print('gotowe: robaki.gif', flush=True)
        subprocess.Popen(['xdg-open', 'robaki.gif'])
    else:
        plt.show()
