# Nasz neuron (wzor: neuron nicienia C. elegans) uczy sie (a + b) mod 10.
#   - 25 wejsc (synapsy)            -> 25 wag
#   - 2 galezie (wypustki)          -> kazda sumuje swoja czesc wejsc
#   - plynne napiecie, bez impulsow -> wyjscie to liczba ciagla (tanh)
#   - pamiec napiecia               -> czesc starego napiecia zostaje (wyciek)
import torch, torch.nn as nn, sys

P = int(sys.argv[1]) if len(sys.argv) > 1 else 10   # python3 nasz_neuron.py 97
torch.manual_seed(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('licze na:', torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU')

class Neurony(nn.Module):
    """N neuronow naraz (liczone macierzowo, wiec szybko)."""
    def __init__(self, wejscia, n, galezie=2, kroki=3):
        super().__init__()
        self.kroki = kroki
        self.w = nn.Parameter(torch.randn(n, galezie, wejscia) * wejscia ** -0.5)  # synapsy
        self.b = nn.Parameter(torch.zeros(n, galezie))
        self.laczenie = nn.Parameter(torch.ones(n, galezie) / galezie)            # jak galezie sie lacza
        self.wyciek = nn.Parameter(torch.zeros(n))                                # ile napiecia zostaje

    def forward(self, x):                        # x: [batch, wejscia]
        galezie = torch.tanh(torch.einsum("bi,ngi->bng", x, self.w) + self.b)
        wejscie = (galezie * self.laczenie).sum(-1)            # [batch, n]
        zostaje = torch.sigmoid(self.wyciek)
        v = torch.zeros_like(wejscie)
        for _ in range(self.kroki):                             # napiecie narasta w czasie
            v = zostaje * v + (1 - zostaje) * wejscie
        return torch.tanh(v)

class Model(nn.Module):
    def __init__(self, n_neuronow=8, d=12):
        super().__init__()
        self.emb = nn.Embedding(P, d)            # 2 liczby x 12 cech = 24 wejscia (+1 bias = 25)
        self.neurony = Neurony(2 * d, n_neuronow)
        self.wyjscie = nn.Linear(n_neuronow, P)
    def forward(self, a, b):
        return self.wyjscie(self.neurony(torch.cat([self.emb(a), self.emb(b)], -1)))

a = torch.arange(P).repeat_interleave(P)
b = torch.arange(P).repeat(P)
y = (a + b) % P
a, b, y = a.to(dev), b.to(dev), y.to(dev)
idx = torch.randperm(P * P, device=dev)
n_tr = int((0.6 if P <= 10 else 0.4) * P * P)
tr, te = idx[:n_tr], idx[n_tr:]

ROZMIARY = [int(x) for x in sys.argv[2:]] or [8, 32]   # python3 nasz_neuron.py 97 128 256 512
for n in ROZMIARY:
    torch.manual_seed(1)
    m = Model(n).to(dev)
    if dev == 'cuda': torch.cuda.reset_peak_memory_stats()
    import time; t0 = time.time()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1.0)
    acc = lambda i: (m(a[i], b[i]).argmax(-1) == y[i]).float().mean().item() * 100
    for step in range(1, 30001):
        loss = nn.functional.cross_entropy(m(a[tr], b[tr]), y[tr])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 1000 == 0:
            with torch.no_grad():
                print(f"   krok {step:5d} | widziane {acc(tr):5.1f}% | NIEwidziane {acc(te):5.1f}%")
    with torch.no_grad():
        vram = f" | VRAM {torch.cuda.max_memory_allocated()/2**20:5.0f} MB" if dev == "cuda" else ""
        print(f"neuronow: {n:4d} | liczb w neuronach: {sum(p.numel() for p in m.neurony.parameters()):6d}"
              f" | widziane: {acc(tr):5.1f}% | NIEwidziane: {acc(te):5.1f}%{vram} | czas {time.time()-t0:5.0f} s")

print(f"\nTest 7+5 mod {P} =", m(torch.tensor([7], device=dev), torch.tensor([5], device=dev)).argmax().item(), f"(poprawnie: {(7+5)%P})")
