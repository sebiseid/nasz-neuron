# nasz-neuron

Independent research project: **how the structure of a single neuron and of the whole network affects learning.**

Code comments and log files are in Polish; this README is in English.

## Models

| Model | Description | File |
| --- | --- | --- |
| Simple ("stary") | point neuron with 2 branches and a leaky membrane | `stary.py`, `nasz_neuron.py` |
| Dendritic tree ("drzewo") | 4 branches × 3 segments, 6 synapses per segment, local dendritic spikes, cable conduction | `drzewo.py` |
| Dale | network obeying Dale's law (each neuron only excites or only inhibits) | `nasz_neuron2.py` |
| ROBAK4 | whole worm on the real *C. elegans* connectome (Fenyves et al. 2020): 300 graded neurons, 3638 chemical + 2167 electrical connections, predicted synapse signs | `robak4.py` |

## Task 1: grokking (a + b) mod 97

*Jump* = first step where accuracy on unseen pairs exceeds 50%. *Waves* = share of the 5 largest Fourier components in the embedding.

| Model | Size | Unseen acc. | Jump (step) | Waves |
| --- | --- | --- | --- | --- |
| Dendritic tree | 32 | 96.4% | 2 000 | 90% |
| Simple | 32 | 93.1% | 9 000 | – |
| Simple | 131 072 | 98.1% | 21 000 | 21% |
| Dale | 4 096 | 89.2% | ~18 000 | – |
| Dale | 1 024 | 5.7% | none | – |

* With the same number of neurons, the dendritic tree finds the rule **4.5× earlier** than the simple neuron.
* Dale's law only works in large networks (≥ 4096 neurons here).
* A weight-norm drop preceded the jump in every run.
* These are single runs (one seed each).

## Task 2: chemotaxis (worm looking for food in 2D)

Three boards: normal, wall (food near the arena edge), one nose (sensing point shifted sideways). Success = reaching the food within 120 moves, 200 test boards per type.

**ROBAK4, 3 seeds, 400 iterations** (`results/robak4.txt`):

| | Normal | Wall | One nose |
| --- | --- | --- | --- |
| ROBAK4 | 100 ± 0% | 100 ± 0% | 100 ± 0% |
| ROBAK4, smell switched off (control) | 0% | 0% | 0% |

The control (`kontrola4.py`) shows the worm really uses smell. Training is still fragile mid-run (one seed dropped to 0% at step 150 before recovering).

**Equal synapses (~5800 each), same environment, 3 seeds, 400 iterations** (`rowne.py`):

| Model | Synapses | Normal | Wall | One nose |
| --- | --- | --- | --- | --- |
| ROBAK4 (real connectome) | 5 805 | **100 ± 0%** | **100 ± 0%** | **100 ± 0%** |
| Dendritic tree, 160 neurons | 5 760 | 36 ± 31% | 16 ± 14% | 47 ± 46% |
| Simple, 480 neurons | 5 760 | 24 ± 29% | 5 ± 9% | 24 ± 41% |

Caveat: ROBAK4's learning rate and gain were tuned; the simple and tree models used lr 3e-3 without tuning, and the tree was still improving at step 400. A fairer comparison (learning-rate sweep, longer training) is the next step.

## Running

```bash
python3 -m venv venv && . venv/bin/activate && pip install torch matplotlib
./get_data.sh                         # connectome for ROBAK4
python3 -u robak4.py 1,2,3 400        # ROBAK4, 3 seeds
python3 -u rowne.py drzewo 1,2,3 400  # equal-synapse test: stary | drzewo | robak4
```

Hardware used: GTX 1650 Ti (4 GB) laptop; the 131 072-neuron run used a Modal A100-40GB (`modal_128k.py`).

## Data

Connectome and synapse-sign predictions: Fenyves B. G., Szilágyi G. S., Vassy Z., Sőti C., Csermely P. (2020), *Synaptic polarity and sign-balance prediction using gene expression data in the Caenorhabditis elegans chemical synapse neuronal connectome network*, PLoS Comput Biol. Data: https://github.com/bank-fenyves/CeConn-SignPrediction

## License

* **Code:** [PolyForm Noncommercial 1.0.0](LICENSE). Free for research, education and personal non-commercial use; any commercial use is not permitted.
* **Results and logs** (`results/`): [CC BY-NC 4.0](results/LICENSE). Share and adapt with attribution, non-commercial only.

For commercial use, contact the author.
