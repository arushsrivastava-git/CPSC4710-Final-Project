# Environment

## Setting up

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # Linux without a GPU: add --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/download_data.py
./reproduce.sh check
```

`requirements.txt` pins exact versions (PyTorch 2.15.0, NumPy 2.4.6, pandas 3.0.6, scikit-learn
1.9.1, SciPy 1.17.1, Matplotlib 3.10.9, PyYAML 6.0.5, lime 0.2.0.1, pytest 9.0.3). Python 3.11 is
recommended; pandas 3 and NumPy 2.4 need Python ≥ 3.11. No GPU is needed: all training and
evaluation uses the CPU (at these model and data sizes the CPU is as fast as Apple MPS and avoids
MPS non-determinism).

## Machines the results were produced on

The experiments were run by three people on Apple-silicon laptops, so the committed run records
come from three software environments. Each run's exact environment is saved in
`runs/<run>/environment.json` (Python, PyTorch, NumPy, scikit-learn, git commit, a dirty-tree
flag, config hash).

| runs | machine | Python | PyTorch | NumPy | scikit-learn |
|---|---|---|---|---|---|
| GELU ResNet targets, local linearity, baselines, surrogate tuning, final surrogate scoring (Nov 3–22) | Apple M4, 16 GB, macOS 26 | 3.14.7 | 2.11.0 | 2.4.4 | 1.8.0 |
| surrogate explainers, clean timing, seed-1/2 surrogates, ReLU / small-MLP targets (Nov 27–28) | Apple silicon, macOS 27 | 3.11.16 | 2.15.0 | 2.4.6 | 1.9.1 |
| exact subsets, Shapley (Dec 11–12) | Apple silicon, macOS 26 | 3.13.5 | 2.15.0 | 2.5.5 | 1.10.0 |

The pinned `requirements.txt` follows the second environment, the most recent one that covers
the main surrogate-explainer results.

## Reproducibility checks done with the pinned environment

The pinned requirements were installed into a fresh virtual environment on Linux (x86-64,
Python 3.11, CPU-only PyTorch 2.15.0, 2 cores), on a clean clone with the data downloaded and
checksummed, and:

* `pytest`: all 60 tests pass.
* Retraining the Breast Cancer targets (`train_target.py`, 3 seeds) gave the same test accuracy
  (94.19% for every seed), the same best epochs (14, 80, 9) and test AUC/log-loss within 2e-4 of
  the committed checkpoints' metrics. The difference is floating-point summation order between
  macOS-ARM and Linux-x86 kernels.
* `./reproduce.sh check tables` (level 1), run on a fresh clone, regenerated every table and
  `scripts/compare_outputs.py` found all of them equal to the committed ones within rtol 1e-3 /
  atol 1e-4 (most within 1e-6).
* From level 2, `analyze_surrogate_explainers.py` and `test_covertype_path_fix.py` (which
  retrains 20 V1 surrogates) also matched every committed table. `run_sigma_size_and_lime.py` and
  `run_target_arch_contrast.py` were started but not run to completion in this check because of
  their runtime on a 2-core machine.

Timing columns (`train_seconds`, the cost table) depend on the machine and its load and are not
expected to reproduce; see `docs/SURROGATE_REPORT.md` §8 for the cost measurement.

## Determinism

All randomness is seeded: `seed_everything` sets Python, NumPy and PyTorch seeds, mini-batch order
uses its own seeded generator, the data split seed is independent of the model seeds, and every
neighborhood, test-point draw and surrogate initialization uses a generator seeded from the
run config. On one machine with fixed library versions, re-running a config reproduces its outputs
exactly (checked by the checkpoint round-trip test and by re-running a surrogate stage-3 task,
D50). Across operating systems and CPU architectures, results agree to floating-point precision
rather than bit for bit, which is why `scripts/compare_outputs.py` uses a tolerance. Refitting a
surrogate is the most sensitive step: in a spot check (2 Breast Cancer test points × V0–V3,
refitted on Linux with `./reproduce.sh surrogates0`'s config and compared with the committed macOS
fits), R² and gradient cosine agreed within 1e-4, RMSE-type metrics within 4e-4, and weights within
2e-2, but early stopping moved by up to 75 epochs (V3). After refit stages, `reproduce.sh`
therefore compares with `--atol 1e-3 --rtol 5e-2` and ignores epoch counts.

## Runtimes (single laptop CPU)

| step | time |
|---|---|
| unit tests | ~20 s |
| train one target (3 seeds) | 5 s (Breast Cancer) to a few minutes (Covertype) |
| level 1 (`./reproduce.sh tables`) | ~5 min, mostly `analyze_baselines.py` |
| level 2 (`./reproduce.sh explainers`) | ~30–60 min on an 8–10-core laptop (refits ~550 surrogates); several hours on 2 cores |
| fitting one surrogate | median 3 s (V0), 17 s (V1), 13 s (V2), 37 s (V3) on an idle core |
| all surrogate fitting (`./reproduce.sh surrogates`) | about a day |
