# RNG Source Classification: Reproducible ML Experiments

**Course:** CPE 486/586 — Machine Learning for Engineers  
**Author:** Israt Jahan Bushra, University of Alabama in Huntsville  
**Paper:** [`paper/final_paper.pdf`](paper/final_paper.pdf) (IEEE two-column; LaTeX source in `paper/main.tex`)

## Project overview

This project studies whether 100-bit binary sequences can be classified by their dataset-provided source labels (1, 2, or 3). It compares a majority-class baseline, Logistic Regression (LR), Random Forest (RF), and a scikit-learn Multilayer Perceptron (MLP). It then reproduces the three-class PyTorch classifier in the public `NoiseVsRandomness` notebook and compares it with LR on an identical saved test split. Training-only follow-up analyses test *why* raw bits work (position-shuffle control, LR weights, odd/even structure) and whether more data or stronger models would help (learning curve, additional models).

This is **source classification**, not a demonstration of next-bit predictability, cryptographic insecurity, or certified entropy. The public dataset's exact label-to-platform mapping and acquisition-session identifiers were not independently verified.

## Dataset and attribution

- **Source repository:** https://github.com/hubertkolcz/NoiseVsRandomness (MIT License; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md))
- **Source file:** `AI_2qubits_training_data.txt`, identical to the upstream file at commit `dc7b6ac21681d101b4b7fd7ce9edf0858f5e715c`
- **Source notebook:** `notebooks/ML_solution.ipynb` in the source repository
- **Reference paper:** Kołcz, Pandey, and Shah (2026), *Machine Learning-Driven Quantum Hacking of CHSH-Based QKD: Exploiting Entropy Vulnerabilities in Self-testing Protocols*, DOI [10.1007/978-3-032-13855-2_13](https://doi.org/10.1007/978-3-032-13855-2_13)
- **Local copy:** `data/raw/AI_2qubits_training_data.txt`
- **Integrity:** 6,000 unique sequences × 100 binary digits; 2,000 per label; no malformed rows or duplicates (`scripts/dataset_audit.py` checks all of this)
- **SHA-256:** `7ac4a8c21214ecc2878a8863c7e57f28bfd889341302db2e73335a9b1c49539b`

## Environment

- Python 3.11, managed with [`uv`](https://docs.astral.sh/uv/); exact versions are pinned in `uv.lock`
- Main packages: NumPy, pandas, SciPy, scikit-learn 1.9.1, Matplotlib, PyTorch 2.15.0 (CPU)

```bash
git clone https://github.com/buttercookiegh/rng-entropy-ml.git
cd rng-entropy-ml
uv sync --locked
```

**PyTorch speed note.** The reference network is tiny (3,713 parameters, batch size 8), so multithreading only adds overhead. Set one thread before the R1/R2 runs:

```bash
export OMP_NUM_THREADS=1
```

On a 4-core Linux machine, R1 finished in about 8 minutes with one thread and was on pace for about 6.5 hours with the default setting.

## Fixed train/test split

- 4,800 stratified training samples (1,600 per class) and 1,200 held-out test samples (400 per class)
- `random_state=42`; exact row indices saved in `data/processed/split_indices.npz`
- Three-fold stratified CV on the training set only, with the same folds for every comparison
- StandardScaler fitted inside each CV training fold for LR and MLP

Do not change the source file's row order or regenerate the split with different settings.

## Reproducing the results

Run all commands from the repository root. Every output is already committed in `results/` and `paper/figures/`, so a rerun can be compared with the saved files.

### A. Data audit, split, and features

```bash
uv run python scripts/dataset_audit.py      # Tables I-II -> results/dataset_audit.csv
uv run python scripts/make_split.py         # data/processed/split_indices.npz
uv run python scripts/make_features.py      # data/processed/features.npz
```

`features.npz` contains `X_raw` (6000×100), `X_basic` (6000×3), `X_expanded` (6000×8), and `y` (6000,).

### B. Baselines, tuning, ablation (training CV only)

```bash
uv run python scripts/train_models.py       # results/cv_baselines.csv
uv run python scripts/tune_models.py        # results/tuning_raw.csv
uv run python scripts/run_ablation.py       # results/ablation_results.csv
```

### C. Final held-out evaluation and seed variability

```bash
uv run python scripts/final_evaluation.py   # results/final_test_results.csv, results/final_predictions.csv
uv run python scripts/repeated_seeds.py     # results/repeated_seeds*.csv
```

`final_evaluation.py` is the **only** script that uses the held-out test labels to assess a selected model (R2 below reuses its saved predictions).

### D. Follow-up analyses (training CV only; test set not used)

```bash
uv run python scripts/shuffle_control.py    # results/shuffle_control*.csv
uv run python scripts/learning_curve.py     # results/learning_curve.csv, paper/figures/learning_curve.pdf
uv run python scripts/lr_weights.py         # results/lr_weights*.csv, paper/figures/lr_weights.pdf
uv run python scripts/extra_models.py       # results/extra_models.csv
```

### E. Reference network: historical reproduction (R1)

A 1,000-epoch reproduction of the upstream notebook protocol, on its own unstratified random split (not the project split).

```bash
export OMP_NUM_THREADS=1
uv run python scripts/reproduce_original.py --epochs 2 --output-dir results/reproduction/smoke   # quick smoke test
uv run python scripts/reproduce_original.py                                                      # full run
```

Outputs: `results/reproduction/original_run.json`, `historical_split_indices.npz`, `original_predictions.csv`, `training_history.csv`, `reference_training_curve.pdf`.

Faithfulness notes: the upstream notebook calls dropout modules but discards their outputs, and the reproduction keeps that behavior. Logged losses are last-mini-batch values, as in the notebook.

### F. Reference network on the project split (R2)

Retrains the same 100→30→20→3 network on the project's 4,800 training rows and compares it with the saved LR predictions on the same 1,200 test rows. Requires section C first.

```bash
uv run python scripts/compare_reference.py
uv run python scripts/plot_reference_paired_ci.py   # paper/figures/reference_paired_ci.pdf
```

Outputs: `results/reproduction/matched/` (summary JSON, comparison and prediction CSVs, training history, figures).

R2 was added **after** the LR test results had been inspected, so it is reported as a post-hoc exploratory comparison.

### G. Figures

```bash
uv run python scripts/create_figures.py   # dataset_distribution, feature_ablation, repeated_seeds -> results/figures/
uv run python scripts/paper_figures.py    # workflow, positional_fingerprint, confusion_matrix, seed_variability -> paper/figures/
```

`paper/figures/dataset_distribution.pdf` and `feature_ablation.pdf` are restyled versions of the `create_figures.py` plots, using the same data.

### Platform note

On a clean Linux rerun from `uv.lock`, the LR results, the confidence intervals, R1, and R2 reproduce exactly. Random Forest scores can differ slightly between platforms (for example 0.5197 vs 0.5199 CV macro-F1), because tree splits are sensitive to floating-point ties. The committed classical-model CSVs come from the original macOS run; the committed R1/R2 outputs come from the Linux rerun and match the paper.

## Measured results

| Experiment | Model | Accuracy | Macro-F1 | Notes |
| --- | --- | ---: | ---: | --- |
| Training CV, raw 100 bits | Dummy | 0.3331 | 0.1666 | 3 folds |
| Training CV, raw 100 bits | Logistic Regression | 0.5565 | 0.5507 | `C=1` |
| Training CV, raw 100 bits | Random Forest | 0.5313 | 0.5199 | Depth 8 |
| Training CV, raw 100 bits | Tuned MLP | — | 0.5362 | Hidden size 64 |
| Final fixed test | Logistic Regression | **0.5617** | **0.5550** | 1,200 rows |
| Historical R1 | Reference PyTorch MLP | **0.5683** | **0.5534** | Original-style split; 1,000 epochs |
| Matched R2 | Reference PyTorch MLP | **0.5400** | **0.5213** | Same test rows as LR |

The upstream notebook's saved **58.67%** accuracy is a reference number, not a matched evaluation on this project's split.

### Feature ablation (three-fold CV macro-F1)

| Model | Raw 100 bits | Basic 3 | Expanded 8 |
| --- | ---: | ---: | ---: |
| LR | 0.5507 | 0.5043 | 0.5044 |
| RF | 0.5199 | 0.4875 | 0.4971 |
| MLP (64) | 0.5362 | 0.4973 | 0.4972 |

Compact features use hyperparameters selected on raw bits.

### Uncertainty and repeated seeds

- LR test accuracy **0.5617**, 95% bootstrap CI **[0.5317, 0.5867]**; macro-F1 **0.5550**, CI **[0.5262, 0.5802]**.
- Five training seeds: RF CV macro-F1 **0.5112 ± 0.0076**, MLP **0.5299 ± 0.0048** (sample SD).
- R2 paired difference (reference MLP − LR): accuracy **−0.0217**, CI **[−0.0450, 0.0034]**; macro-F1 **−0.0337**, CI **[−0.0583, −0.0073]**.

### Follow-up analyses (training CV macro-F1; test set not used)

| Analysis | Result |
| --- | --- |
| Position-shuffle control (LR) | Original order 0.5507; same column permutation 0.5507; odd/even kept but positions shuffled 0.5419; fully shuffled within each row 0.4852 (5 shuffle seeds) |
| Learning curve (LR) | 800 → 1,600 → 2,400 → 3,200 training rows: 0.502 → 0.531 → 0.542 → 0.551, still rising |
| LR weights | Per-class coefficients correlate 0.97–0.98 with training-set positional frequency differences and alternate between odd and even positions |
| Odd/even features | Two features (fraction of ones at odd and at even positions) reach 0.5613; four pair-pattern frequencies reach 0.5622 |
| Stronger models on raw bits | RBF SVM 0.5494; gradient boosting 0.5265; soft-vote LR+MLP+RF 0.5442; LR on raw + n-grams 0.5515 (all within about one fold SD of LR) |

The odd/even pattern is consistent with each line holding two interleaved bit streams (the file name refers to two qubits), but the upstream data format does not document this, so it remains a hypothesis. These follow-up models were compared by training CV only and were not evaluated on the held-out test set.

## Feature definitions

- **Raw (100):** one input per ordered bit position.
- **Basic (3):** fraction of ones; adjacent transition rate; longest identical-bit run.
- **Expanded (8):** basic three plus lag-2 agreement rate and fraction of ones in each of four 25-bit blocks (the overall fraction equals the mean of the four blocks, so the set is deliberately redundant).
- **Odd/even (2) and pair patterns (4)** (`extra_models.py`): fraction of ones at odd and at even positions; frequency of 00/01/10/11 over the 50 (odd, even) position pairs.

## Repository layout

```text
rng-entropy-ml/
├── data/raw/AI_2qubits_training_data.txt
├── data/processed/{features.npz, split_indices.npz}
├── scripts/             # one script per step above; reference_model.py holds the upstream Net class
├── results/             # CSV/JSON outputs behind the paper's tables
├── paper/{main.tex, final_paper.pdf, figures/}
├── reports/             # earlier tentative-model proposal (course milestone)
├── THIRD_PARTY_NOTICES.md
├── pyproject.toml
├── uv.lock
└── README.md
```

## Compiling the paper

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
cp main.pdf final_paper.pdf
```

Or upload `paper/main.tex` and `paper/figures/` to Overleaf.

## Interpretation and limitations

- The models learn statistical differences associated with *source labels*; they do not prove a physical mechanism or an entropy defect.
- Label-to-platform mapping and acquisition-session information are not available in the data file.
- R1 differs from the notebook's saved result; software and split differences are possible explanations, not confirmed causes.
- R2 is paired on identical test rows but was added after the LR test result was examined.
- Bootstrap intervals and seed repeats do not account for possible dependence between sequences from the same acquisition session.
- Parameter counts are not measurements of training speed or cost.
