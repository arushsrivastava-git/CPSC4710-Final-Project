# Can a Nonlinear Surrogate Model Provide More Faithful Explanations of a White-Box Model?

CPSC 4710 (Trustworthy Deep Learning, Yale, Fall 2026) final project:
Arush Srivastava, Anay Seth, Lucas Papamitsakis.

LIME explains a model by fitting a *linear* surrogate around one input. We replace it with a small
**MLP surrogate trained to match both the target's outputs and its input gradients (Sobolev
training)**, run Integrated Gradients and SmoothGrad on the surrogate, and test whether those
explanations are more faithful (fid⁺, fid⁻, infidelity, rank agreement) to a Tabular ResNet than
(a) a LIME-style linear surrogate and (b) the same explainer applied to the ResNet directly. Four
UCI datasets: Breast Cancer and Spambase (near-linear controls), MAGIC and binary Covertype
(locally nonlinear).

**Result in one paragraph.** On the nonlinear datasets the linear surrogate fails the fidelity gate
on 99–100% of points, while every MLP surrogate passes; Sobolev training (V1) beats output-only
distillation (V0) on gradient fidelity in 100% of 626 paired fits. Explanations from the V1
surrogate beat LIME-linear clearly on MAGIC (fid⁻ 0.54 vs 0.94, 4× lower infidelity, input-free
rank agreement with Direct IG 0.91 vs 0.58) and on Covertype rank agreement (0.75 vs 0.42), but they
**match rather than beat Direct IG** on the smooth ResNet. Full answers to the research questions:
[`report/FINAL_REPORT.md`](report/FINAL_REPORT.md).

---

## Contents

1. [Quickstart](#quickstart)
2. [Reproducing the results](#reproducing-the-results)
3. [Which script produces which result](#which-script-produces-which-result)
4. [Repository layout](#repository-layout)
5. [Environment, determinism and runtimes](#environment-determinism-and-runtimes)
6. [Documentation index](#documentation-index)
7. [Project status](#project-status)

---

## Quickstart

Requires Python 3.11 (3.11–3.13 work), about 1 GB of disk, and no GPU. Everything runs on CPU.

```bash
git clone https://github.com/arushsrivastava-git/CPSC4710-Final-Project.git
cd CPSC4710-Final-Project

python3.11 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt           # Linux without a GPU: add
                                          #   --extra-index-url https://download.pytorch.org/whl/cpu

python scripts/download_data.py           # 3 UCI datasets into data/, SHA-256 verified (~13 MB)
./reproduce.sh check                      # data checksums + 60 unit tests (~30 s)
./reproduce.sh tables                     # rebuild report tables/figures and compare (~5 min)
```

The last command should end with a line like
`… file(s) match within rtol=0.001, atol=0.0001; 0 differ; … binary file(s) regenerated`.
Restore the committed outputs at any time with `git checkout -- runs report docs`.

`reproduce.sh` is a bash script (macOS, Linux, WSL). On plain Windows, run the `python …` commands
it lists one by one; each stage is a short list of commands (see the next section).

---

## Reproducing the results

The project has an expensive part (fitting thousands of per-point surrogates, about a day of
laptop CPU) and a cheap part (everything computed from those fits). All intermediate results needed
by the cheap part are committed, so it can be checked quickly, and every expensive step can also be re-run.

| level | what it re-runs | needs | time (laptop CPU) | command |
|---|---|---|---|---|
| 0 | data checksums and unit tests | data | ~30 s | `./reproduce.sh check` |
| 1 | every table and figure that is computed from committed run outputs: EDA, logistic reference, baseline report, surrogate fidelity/cost report, surrogate tuning summaries, exact-subset and Shapley benchmarks | data | ~5 min | `./reproduce.sh tables` |
| 2 | refit the 1,544 surrogates the explainer study uses, then the surrogate-explainer analyses: explainer report, Covertype path fix, σ/size ablation and `lime` cross-check, ReLU/small-MLP target contrast | data | ~1.5–2 h on an 8–10-core laptop | `./reproduce.sh surrogates0 explainers` |
| 3 | everything from scratch: retrain all targets, baselines, fit and save all surrogates, re-score them, 3-seed replication, then level 1 | data | ~1–2 days | `./reproduce.sh full` (or stage by stage, below) |

**Checking the outcome.** Every script overwrites its own committed outputs in `runs/` and
`report/`. After each `reproduce.sh` run (or by hand at any time),
[`scripts/compare_outputs.py`](scripts/compare_outputs.py) compares every regenerated CSV, JSON and
Markdown table with the committed version (relative tolerance 1e-3, absolute 1e-4; timing columns
and git provenance are ignored) and exits non-zero if anything differs beyond that. Figures (PNG)
are regenerated but not compared byte-for-byte; the numbers they plot are in the compared tables.

**Saved surrogates (level 2).** The 1,544 surrogates explained in the main experiment (V0–V3 ×
ResNet seed 0 × 86–100 test points × 4 datasets, 326 MB) are not stored in git; they are rebuilt
from code. `./reproduce.sh surrogates0` refits them with the frozen configs and the same seeds
(`configs/surrogates_final_ck0.yaml`), saves them to `artifacts/surrogates/`, and rewrites
`runs/surrogates_final_ck0/`, so the comparison also checks the refitted surrogates against the
committed scores. It takes about 7–8 CPU-hours, i.e. about an hour on an
8–10-core laptop (`WORKERS=<n>` sets the number of processes).

**Stages of the full run** (`./reproduce.sh <stage> [<stage> …]`, in dependency order):

| stage | commands it runs | writes |
|---|---|---|
| `targets` | `train_target.py` on the 8 `configs/target_*.yaml` (4 GELU ResNets used throughout + ReLU ResNet and small MLP on MAGIC/Covertype for the architecture contrast), `reference_logreg.py` | `runs/target_*/`, `runs/reference_logreg/` |
| `baselines` | `local_linearity_check.py` and `run_baselines.py`, each on the seed 0/1/2 configs | `runs/local_linearity_check*/`, `runs/baselines*/` |
| `surrogates0` | `run_surrogate_ablation.py` on `surrogates_final_ck0` only: the seed-0 surrogates the explainer stages need | `runs/surrogates_final_ck0/`, `artifacts/surrogates/*/ck0/` |
| `surrogates` | `run_surrogate_ablation.py` on `surrogates_final_ck{0,1,2}`, `surrogates_nonlinear_ck{1,2}`, `surrogates_timing_clean` (frozen V0–V3 configs `configs/surrogate_v{0,1,2,3}.yaml`) | `runs/surrogates_*/`, `artifacts/surrogates/` |
| `rescore` | `run_surrogate_explainers.py` (IG, SmoothGrad, SG×input, grad×input on every saved surrogate, scored against the ResNet), then `explainers` | `runs/surrogate_explainers/` |
| `explainers` | `analyze_surrogate_explainers.py`, `test_covertype_path_fix.py`, `run_sigma_size_and_lime.py`, `run_target_arch_contrast.py` | `report/tables/surrogate_exp_*`, `covertype_path_*`, `sigma_size_ablation*`, `lime_crosscheck*`, `target_arch_*` |
| `multiseed` | `run_multiseed_explainers.py` (V0/V1 on ResNet seeds 0–2), then the exact-subset and Shapley analyses that read it | `runs/surrogate_explainers_multiseed/`, `report/tables/multiseed_*` |
| `tables` | level 1 above | `report/`, run summaries |
| `tuning` | *optional*: the V0 ablation and V1–V3 tuning searches that chose the frozen surrogate configs (their summaries are rebuilt by `tables`) | `runs/surrogate_v0_ablation_*`, `runs/surrogate_tune_*` |

Set `WORKERS=<n>` to cap the processes the surrogate stages use, and `PYTHON=<path>` to choose
the interpreter. Hyperparameters were chosen on validation points only and frozen before the test
points were scored; see [`docs/SURROGATE_V0.md`](docs/SURROGATE_V0.md) and
[`docs/SURROGATE_V1_V3.md`](docs/SURROGATE_V1_V3.md).

---

## Which script produces which result

| report / doc | tables and figures | produced by | stage |
|---|---|---|---|
| [`report/FINAL_REPORT.md`](report/FINAL_REPORT.md) | synthesis; every number comes from the rows below | written by hand | — |
| [`docs/TARGET_MODELS_REPORT.md`](docs/TARGET_MODELS_REPORT.md) | `runs/target_*/summary.md`, `runs/reference_logreg/results.json` | `train_target.py`, `reference_logreg.py` | targets, tables |
| [`docs/EDA_REPORT.md`](docs/EDA_REPORT.md) | `report/tables/eda_*`, `report/figures/eda_fig*` | `run_eda.py` | tables |
| [`docs/LOCAL_LINEARITY_REPORT.md`](docs/LOCAL_LINEARITY_REPORT.md) | `runs/local_linearity_check*/` | `local_linearity_check.py` | baselines |
| [`report/BASELINE_REPORT.md`](report/BASELINE_REPORT.md) | `report/figures/fig1–fig7`, `faithfulness_main`, `agreement_with_ig`, `paired_tests_vs_ig`, `sanity_checks`, … | `run_baselines.py` → `analyze_baselines.py` → `build_report.py` | baselines, tables |
| [`docs/SURROGATE_V0.md`](docs/SURROGATE_V0.md), [`docs/SURROGATE_V1_V3.md`](docs/SURROGATE_V1_V3.md) | `runs/surrogate_v0_ablation_*/`, `runs/surrogate_tune_*/` summaries | `run_surrogate_ablation.py` → `analyze_surrogate_ablation.py` / `analyze_surrogate_tuning.py` | tuning, tables |
| [`docs/SURROGATE_REPORT.md`](docs/SURROGATE_REPORT.md) | `report/tables/surrogate_{headline,by_dataset,by_seed,paired,pass_rates,cost,…}`, `report/figures/surrogate_fig1–6` | `run_surrogate_ablation.py` → `analyze_surrogates.py` | surrogates, tables |
| [`docs/SURROGATE_EXPLAINERS_REPORT.md`](docs/SURROGATE_EXPLAINERS_REPORT.md) | `report/tables/surrogate_exp_*`, `report/figures/surrogate_exp_fig1–5` | `run_surrogate_explainers.py` → `analyze_surrogate_explainers.py` | rescore, explainers |
| [`docs/COVERTYPE_PATH_DIAGNOSIS.md`](docs/COVERTYPE_PATH_DIAGNOSIS.md) | `report/tables/covertype_path_*`, `report/figures/covertype_path_fix.png` | `test_covertype_path_fix.py` | explainers |
| [`docs/OPTION2_REPORT.md`](docs/OPTION2_REPORT.md) | `multiseed_*` / `option2_fig1`; `target_arch_*` / `option2_fig2`; `sigma_size_ablation`, `lime_crosscheck` / `option2_fig3` | `run_multiseed_explainers.py`; `run_target_arch_contrast.py`; `run_sigma_size_and_lime.py` | multiseed; explainers |
| [`docs/EXACT_SUBSETS.md`](docs/EXACT_SUBSETS.md) | `report/tables/exact_subsets*`, `report/figures/exact_subsets.png` | `analyze_exact_subsets.py` | tables |
| [`docs/SHAPLEY_SUFFICIENCY.md`](docs/SHAPLEY_SUFFICIENCY.md) | `report/tables/shapley_*`, `report/figures/shapley_sufficiency.png` | `analyze_shapley.py` | tables |

Every run directory `runs/<run>/` holds the resolved `config.yaml`, an `environment.json`
(library versions, git commit, config hash) and its per-point results, so any number can be traced
to the configuration that produced it.

---

## Repository layout

```
.
├── README.md, LICENSE, requirements.txt
├── reproduce.sh              # one entry point for every stage (see above)
├── configs/                  # one YAML per run: targets, baselines, surrogates, explainers
├── data/                     # raw UCI files (git-ignored; scripts/download_data.py fetches them)
├── artifacts/                # saved per-point surrogates (git-ignored; built by ./reproduce.sh surrogates0)
├── runs/                     # committed run outputs: configs, environment, metrics, target checkpoints
├── report/                   # FINAL_REPORT.md, BASELINE_REPORT.md, generated tables/ and figures/
├── docs/                     # stage reports, design decisions, experiment log, data and environment notes
├── src/
│   ├── data/                 # loading, stratified splits, train-only standardization
│   ├── models/               # Tabular ResNet target (and checkpoint loader)
│   ├── training/             # target training loop
│   ├── neighborhoods.py      # Gaussian neighborhoods and batched teacher signals
│   ├── surrogates/           # LIME-style linear, MLP V0–V3 (Sobolev), saved-surrogate store
│   ├── explainers/           # IG, SmoothGrad, gradient × input, exact Baseline Shapley
│   ├── metrics/              # fid⁺/fid⁻, infidelity, sensitivity, agreement, exact subsets
│   └── utils/                # seeding, config hashing, run records
├── scripts/                  # runners (run_*, train_target, ...), analyses (analyze_*), and
│                             # download_data, compare_outputs
└── tests/                    # pytest unit tests (60)
```

---

## Environment, determinism and runtimes

* **Software.** `requirements.txt` pins every package. The experiments were run on Apple M-series
  laptops with Python 3.11/3.13/3.14 and PyTorch 2.11/2.15; each run's exact versions are in its
  `runs/<run>/environment.json`. The pinned set was installed from scratch on Linux (x86-64,
  Python 3.11, CPU-only PyTorch 2.15.0) and checked against the committed results, as below.
  Details: [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md).
* **Determinism.** All randomness is seeded (Python, NumPy, PyTorch, per-batch generators; split
  seed separate from model seeds) and everything runs on CPU. On the same machine and versions,
  re-runs are identical. Across platforms, results agree to floating-point precision. Retraining
  the Breast Cancer targets on Linux gave the same test accuracy (94.19%), the same best epochs,
  and AUC/log-loss within 2e-4. Refitting surrogates on another platform is close but not
  bit-identical: in a spot check (2 Breast Cancer points × V0–V3, Linux vs the committed macOS
  fits) R² and gradient cosine agreed within 1e-4 and RMSE-type metrics within 4e-4, while early
  stopping moved by up to 75 epochs. So after a refit stage, `reproduce.sh` compares with
  `--atol 1e-3 --rtol 5e-2` and ignores the epoch counts; the report tables round to 2–4 decimals, so
  differences this small are not expected to change them (a full refit was not re-run to confirm). All level-1 outputs re-run on Linux from a fresh clone match the
  committed tables within the tolerance above (most to better than 1e-6), as do the level-2
  surrogate-explainer analysis and the Covertype path fix (which retrains 20 V1 surrogates).
* **Runtimes** (single laptop CPU): unit tests ~20 s; level 1 ~5 min (most of it in
  `analyze_baselines.py`); level 2 roughly 30–60 min on an 8–10-core laptop (it refits about 550 surrogates for the σ/size and target-architecture studies; several hours on 2 cores). Surrogate fitting is the expensive step:
  median 3 s (V0) to 37 s (V3) per surrogate on an idle core (`report/tables/surrogate_cost.md`),
  so the `surrogates` stage needs roughly a day.
* **Data.** Breast Cancer comes with scikit-learn; Spambase, MAGIC and Covertype come from the UCI
  repository and are checked against fixed SHA-256 sums. Label conventions, preprocessing, the
  Covertype binarization/subsample, and splits: [`docs/DATA.md`](docs/DATA.md).

---

## Documentation index

| document | contents |
|---|---|
| [`report/FINAL_REPORT.md`](report/FINAL_REPORT.md) | final synthesis: answers to RQ1–RQ6 and the proposal's success criteria |
| [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) | original design document: motivation, research questions, method, metrics, plan |
| [`docs/DESIGN_DECISIONS.md`](docs/DESIGN_DECISIONS.md) | every design choice (D1–D62), its reason, and open items |
| [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) | chronological log of runs and what was learned |
| [`docs/DATA.md`](docs/DATA.md), [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) | datasets, splits, checksums; software, hardware and reproducibility checks |
| [`docs/SURROGATE_MODELS.md`](docs/SURROGATE_MODELS.md) | how to load and use the saved surrogates |
| stage reports | see the table in [Which script produces which result](#which-script-produces-which-result) |

---

## Project status

| Area | Where | Status |
|---|---|---|
| Environment, requirements, seeding, config hashing, run records | `requirements.txt`, `src/utils/repro.py`, `docs/ENVIRONMENT.md` | done |
| Data loading, stratified splits, train-only scaling | `src/data/datasets.py`, `docs/DATA.md` | done (all four datasets) |
| Tabular ResNet targets, 3 seeds each | `src/models/tab_resnet.py`, `runs/target_*_resnet/` | done: test accuracy Breast Cancer 94.2%, Spambase 95.0%, MAGIC 87.6%, Covertype 85.5% |
| Logistic-regression reference | `scripts/reference_logreg.py`, `runs/reference_logreg/` | done: linear matches the ResNet on Breast Cancer and Spambase, trails by 9–10 points on MAGIC and Covertype (D15, D16) |
| Hyperparameter search for the targets | | **skipped** (fixed architecture, D9) |
| Local linearity check | `scripts/local_linearity_check.py`, `docs/LOCAL_LINEARITY_REPORT.md` | done: linear surrogate R² ≈ 0.6 on MAGIC/Covertype, ≥ 0.96 on the controls (D20) |
| Baseline explainers, fid⁺/fid⁻, sanity checks, 3 seeds | `scripts/run_baselines.py`, `report/BASELINE_REPORT.md` | done |
| Nonlinear surrogates V0–V3, tuned on validation points and frozen | `src/surrogates/mlp.py`, `configs/surrogate_v*.yaml`, `docs/SURROGATE_V0.md`, `docs/SURROGATE_V1_V3.md` | done (V3 definition needs group sign-off, D41) |
| Surrogate fidelity and cost on test points, 3 seeds | `docs/SURROGATE_REPORT.md` | done: V1/V2/V3 tie and beat V0 by +0.015 gradient cosine (+0.047 on Covertype) |
| Explainers on all 1,544 saved surrogates | `scripts/run_surrogate_explainers.py`, `docs/SURROGATE_EXPLAINERS_REPORT.md` | done |
| EDA | `scripts/run_eda.py`, `docs/EDA_REPORT.md` | done |
| Covertype IG-path diagnosis and path-augmented fix | `scripts/test_covertype_path_fix.py`, `docs/COVERTYPE_PATH_DIAGNOSIS.md` | done |
| Extended studies: 3-seed replication, ReLU / small-MLP targets, σ and size ablation, `lime` cross-check | `docs/OPTION2_REPORT.md` | done |
| Exact feature-subset benchmarks; exact Baseline Shapley and absolute sufficiency | `docs/EXACT_SUBSETS.md`, `docs/SHAPLEY_SUFFICIENCY.md` | done |
| Final synthesis | `report/FINAL_REPORT.md` | done |
| Not done | | TabM secondary target; target hyperparameter tuning (D9); group sign-off on D16, D33, D41 |

---

## License

MIT; see [`LICENSE`](LICENSE).
