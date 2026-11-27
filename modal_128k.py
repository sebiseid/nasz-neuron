import os
# 128K neuronow na Modalu (karta A100 40 GB), 60 000 krokow, wyniki na ntfy i w chmurze Modala.
# Uruchom (liczy w chmurze NIEZALEZNIE od komputera - mozna od razu wylaczyc laptopa):
#   modal deploy modal_128k.py && modal run modal_128k.py::start
import modal
app = modal.App("nasz-neuron-128k")
obraz = modal.Image.debian_slim().pip_install("torch")
wyniki = modal.Volume.from_name("nasz-neuron-wyniki", create_if_missing=True)
KOD = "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"
NTFY = os.environ.get("NTFY_URL", "")  # optional: your own ntfy.sh channel

@app.function(gpu="A100-40GB", image=obraz, timeout=5 * 3600, volumes={"/wyniki": wyniki})
def licz(n: int = 131072):
    import base64, zlib, subprocess, urllib.request
    def ntfy(t, m):
        if not NTFY: return
        try: urllib.request.urlopen(urllib.request.Request(NTFY, data=m.encode(), headers={"Title": t, "User-Agent": "curl/8.5"}), timeout=20)
        except Exception as e: print("NTFY BLAD:", repr(e), flush=True)
    open("/nn.py", "wb").write(zlib.decompress(base64.b64decode(KOD)))
    ntfy("Modal start", f"{n} neuronow na A100, 60 000 krokow")
    out = ""
    p = subprocess.Popen(["python3", "-u", "/nn.py", "97", str(n)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True); out += line
        if "krok" in line and ("10000 |" in line or "30000 |" in line or "50000 |" in line): ntfy(f"Modal {n} postep", line.strip())
    open(f"/wyniki/n_{n}.txt", "w").write(out); wyniki.commit()
    wazne = [l for l in out.splitlines() if l.startswith(("neuronow", "fale", "skok")) or "Error" in l]
    ntfy(f"Modal wynik {n}", "\n".join(wazne[-4:]) or out[-300:])
    return out

@app.local_entrypoint()
def start(n: int = 131072):
    f = modal.Function.from_name("nasz-neuron-128k", "licz")    # funkcja z wdrozonej aplikacji
    c = f.spawn(n)                                               # startuje i NIE czeka - dziala bez komputera
    print("Wystartowalo w chmurze, id:", c.object_id, "- mozesz wylaczyc komputer.")
