# Black Hole Merger Reconstruction

When two black holes merge, the remnant can merge again in chains; these mergers are called hierarchical mergers. This project simulates chains of hierarchical mergers, then works backward from the final signal to estimate what the original black holes were like as seen by different detector networks.

> **Work in progress.** This is an earlier snapshot of ongoing research. A cleaned-up version is coming, and results will follow with the paper.

## Why it matters

Some black holes seen by LIGO, Virgo and KAGRA are heavier than a collapsing star is expected to make, and they spin faster too. One explanation is that they were built up by earlier mergers. If we can work out what a black hole's parents were like, we learn about the kind of place it formed in. However, LIGO is sensitive to a frequency that is effective for black hole mergers of masses in the range of ~5-100 $M_\odot$, yet hierarchical mergers can reach masses heavier than that range. We therefore wish to test the potential capabilities of proposed next-generation gravitational wave detectors.

The catch is that for a real event, nobody knows the true parents, so there is no way to check the answer. That is why this project uses simulated mergers: the truth is known, so the method can be tested.

## How it works

```mermaid
flowchart LR
    A[Simulate a<br/>family tree] --> B[Simulate how well<br/>detectors measure<br/>the final merger]
    B --> C[Infer the<br/>parents]
    C --> D[Compare with<br/>the truth]
```

**1. Simulate a family tree.** Start with 300 black holes and merge them generation by generation. Black holes of similar mass are more likely to pair up. Each merger gives the new black hole a kick, and if the kick is faster than the cluster's escape speed (500 km/s here), it is thrown out and the chain ends.

**2. Simulate the measurement.** A Fisher matrix estimates how precisely two planned detectors, Cosmic Explorer and the Einstein Telescope, would measure the 15 parameters of the final merger, including the masses, spins, distance and sky position.

**3. Infer the parents.** Bayesian nested sampling searches for pairs of parents that would leave behind the black hole that was measured. It returns a full range of likely masses and spins, not one best guess.

**4. Compare with the truth.** Every estimate is checked against the parents that were actually simulated.

## Example

This is the output of `start_finish_full.py` as it is in this repo.



| Parent property | True value | 90% range |
|---|---|---|
| Heavier parent, mass (Suns) | 37.8 | 27.8 to 43.4 |
| Lighter parent, mass (Suns) | 14.9 | 8.9 to 24.9 |
| Heavier parent, spin (0 to 1) | 0.50 | 0.04 to 0.90 |
| Lighter parent, spin (0 to 1) | 0.65 | 0.05 to 0.94 |

All four true values fall inside the 90% range. The masses are narrowed down much better than the spins, which stay close to unconstrained in this run. This is one example, not a measure of how accurate the method is overall.

## Where to look

| File | What it does |
|---|---|
| `start_finish_full.py` | The full pipeline as one script. Run this one |
| `start_finish.ipynb` | An earlier step-by-step version with plots. Good for reading, but its paths are set to our cluster |
| `Packages/functions2.py` | Builds the merger family trees |
| `Packages/ancestral.py` | Infers the parents from the final black hole |

## Setup

Tested on Python 3.11.

```bash
pip install "numpy>=2,<2.4" scipy pandas matplotlib tqdm p_tqdm scikit-learn astropy sympy corner bilby dynesty lalsuite precession
pip install --no-deps git+https://github.com/janosch314/GWFish.git@5a19d3b
```

Then run it from the main folder:

```bash
python start_finish_full.py
```

It takes a few minutes and saves the plots and results in the same folder.

## Credit

I built the pipeline end to end: pairing the black holes, the merger kicks and escapes, the detector step and the analysis.

Viviana Caceres wrote the first version of the merger functions, sped up the parent inference step, and reviewed the code. The parent inference is a modified version of `ancestral`, from [Mahapatra et al. (2024)](https://arxiv.org/abs/2406.06390). This work is part of B.S. Sathyaprakash's group at Penn State, and a paper is in preparation.

The signal step uses [GWFish](https://github.com/janosch314/GWFish).

## Contact

Santiago Berumen, santiagoberumen65@gmail.com
