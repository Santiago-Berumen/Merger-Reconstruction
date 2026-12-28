# Black Hole Merger Reconstruction

When two black holes merge, the new one can merge again. This project simulates chains of repeated mergers, then works backward from the final signal to estimate what the original black holes were like.

> **Work in progress.** This is an earlier snapshot of ongoing research. A cleaned-up version is coming.

## How it works

1. **Simulate a family tree.** Start with 300 black holes and merge them generation by generation. A black hole leaves the simulation if the merger kicks it out of its cluster.
2. **Simulate the signal.** Estimate how precisely future detectors could measure the final merger.
3. **Work backward.** Use Bayesian nested sampling to infer the masses and spins of the parents, with uncertainty.
4. **Check the answer.** The true values are known because the data is simulated, so every estimate can be compared with the truth.

![True and recovered mass](https://github.com/user-attachments/assets/0bcd0a8d-bfae-4631-9330-e69f7806bd55)

## Where to look

| File | What it does |
|---|---|
| `start_finish.ipynb` | The full pipeline with plots, step by step |
| `start_finish_full.py` | The same pipeline as one script |
| `Packages/functions2.py` | Builds the merger family trees |
| `Packages/ancestral.py` | Infers the parents from the final black hole |

## Setup

```bash
pip install numpy scipy pandas matplotlib seaborn tqdm p_tqdm scikit-learn bilby dynesty lalsuite precession
pip install git+https://github.com/janosch314/GWFish.git
```

Change `base_dir` at the top of `start_finish_full.py` to your own folder before running it.

## Credit

This is joint work with my graduate supervisor, Viviana Caceres, in B.S. Sathyaprakash's group at Penn State. It builds on the group's existing genealogy code, which we modified. Viviana wrote the original merger functions, and we developed the pipeline together. The signal step uses [GWFish](https://github.com/janosch314/GWFish).

## Contact

Santiago Berumen, santiagoberumen65@gmail.com
