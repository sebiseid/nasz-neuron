# Nasz neuron v2: dwa typy - pobudzajacy (80%) i hamujacy (20%), kazdy robi jedno.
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
        return (torch.tanh(v) + 1) / 2          # aktywnosc 0..1 (jak czestosc strzalow), nigdy ujemna

class Model(nn.Module):
    def __init__(self, n_neuronow=8, d=12):
        super().__init__()
        self.emb = nn.Embedding(P, d)            # 2 liczby x 12 cech = 24 wejscia (+1 bias = 25)
        self.neurony = Neurony(2 * d, n_neuronow)
        # prawo Dale'a: 80% neuronow pobudzajacych (+), 20% hamujacych (-)
        n_ham = max(1, round(0.2 * n_neuronow))
        znak = torch.ones(n_neuronow); znak[-n_ham:] = -1
        self.register_buffer("znak", znak)
        self.sila = nn.Parameter(torch.rand(P, n_neuronow) * n_neuronow ** -0.5)  # sila polaczen (zawsze >= 0)
        self.bias = nn.Parameter(torch.zeros(P))
    def forward(self, a, b):
        akt = self.neurony(torch.cat([self.emb(a), self.emb(b)], -1))
        w = self.sila.abs() * self.znak            # pobudzajacy zawsze +, hamujacy zawsze -
        return akt @ w.T + self.bias

a = torch.arange(P).repeat_interleave(P)
b = torch.arange(P).repeat(P)
y = (a + b) % P
a, b, y = a.to(dev), b.to(dev), y.to(dev)
idx = torch.randperm(P * P, device=dev)
n_tr = int((0.6 if P <= 10 else 0.4) * P * P)
tr, te = idx[:n_tr], idx[n_tr:]

for n in [32, 64]:
    torch.manual_seed(1)
    m = Model(n).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1.0)
    acc = lambda i: (m(a[i], b[i]).argmax(-1) == y[i]).float().mean().item() * 100
    for step in range(1, 30001):
        loss = nn.functional.cross_entropy(m(a[tr], b[tr]), y[tr])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 3000 == 0:
            with torch.no_grad():
                print(f"   krok {step:5d} | widziane {acc(tr):5.1f}% | NIEwidziane {acc(te):5.1f}%")
    with torch.no_grad():
        print(f"neuronow: {n:3d} (hamujacych {round(0.2*n)}) | widziane: {acc(tr):5.1f}% | NIEwidziane: {acc(te):5.1f}%")

print(f"\nTest 7+5 mod {P} =", m(torch.tensor([7], device=dev), torch.tensor([5], device=dev)).argmax().item(), f"(poprawnie: {(7+5)%P})")
