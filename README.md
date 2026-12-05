# RNG Source Classification: Reproducible ML Experiments

**Course:** CPE 486/586 — Machine Learning for Engineers  
**Author:** Israt Jahan Bushra, University of Alabama in Huntsville  
**Code repository:** https://github.com/buttercookiegh/rng-entropy-ml

## Project overview

This project studies whether 100-bit binary sequences can be classified by their dataset-provided source labels (1, 2, or 3). It compares a majority-class baseline, Logistic Regression (LR), Random Forest (RF), and scikit-learn Multilayer Perceptron (MLP). It then reproduces the specific three-class PyTorch classifier in the public `NoiseVsRandomness` notebook and compares the reproduced reference architecture with LR on an identical saved test split.

This is **source classification**, not a demonstration of next-bit predictability, cryptographic insecurity, or certified entropy. The public dataset's exact label-to-platform mapping and sample acquisition-session identifiers were not independently verified.

## Dataset and attribution

- **Source repository:** https://github.com/hubertkolcz/NoiseVsRandomness
- **Source notebook:** `notebooks/ML_solution.ipynb` in the source repository
- **Reference paper:** Kołcz, Pandey, and Shah (2026), *Machine Learning-Driven Quantum Hacking of CHSH-Based QKD: Exploiting Entropy Vulnerabilities in Self-testing Protocols*, DOI [10.1007/978-3-032-13855-2_13](https://doi.org/10.1007/978-3-032-13855-2_13)
- **Original file:** `data/raw/AI_2qubits_training_data.txt`
- **Integrity check:** 6,000 unique sequences × 100 binary digits; 2,000 sequences per label 1, 2, and 3; zero malformed rows or exact duplicate bitstrings.
- **SHA-256:** `7ac4a8c21214ecc2878a8863c7e57f28bfd889341302db2e73335a9b1c49539b`

For a version-specific upstream reference, run `git -C ~/Downloads/NoiseVsRandomness_reference rev-parse HEAD` and record that output in this README before final submission. This is the **upstream notebook snapshot commit**, not your project commit.

The upstream repository includes an MIT license. Preserve its attribution and licensing information when redistributing original code or data. If the dataset itself is absent from this repository, obtain the same named file from the upstream project and verify the checksum *before* using the saved indices.

On macOS, verify the local copy with:

```bash
shasum -a 256 data/raw/AI_2qubits_training_data.txt
```

## Environment

- Python environment managed with [`uv`](https://docs.astral.sh/uv/)
- Dependencies in `pyproject.toml` and `uv.lock`; the reference-network runs in this project used **PyTorch 2.15.0**
- Other major packages: NumPy, pandas, SciPy, scikit-learn, Matplotlib
- R1/R2 reference runs were executed on CPU; OS, package versions, and numerical differences may affect exact repeatability

From a clean checkout, run:

```bash
git clone https://github.com/buttercookiegh/rng-entropy-ml.git
cd rng-entropy-ml
uv sync --locked
uv run python -c "import torch, sklearn, numpy; print('torch', torch.__version__, 'sklearn', sklearn.__version__, 'numpy', numpy.__version__)"
```

`uv sync --locked` requires the submitted `uv.lock`. If the lockfile has not been committed, create/update it locally with `uv lock` and commit it before declaring the repository reproducible.

## Fixed train/test split

- 4,800 stratified training samples (1,600/class)
- 1,200 held-out test samples (400/class)
- `random_state=42`, exact saved row indices in `data/processed/split_indices.npz`
- Three-fold stratified CV on the training set only; same folds for all baseline comparisons
- StandardScaler fitted inside each CV training fold for LR and scikit-learn MLP

**Do not change the source file's row order or regenerate the published split after seeing test results.** If the processed files are absent, reproduce them with the commands below using the original unmodified file. Compare their contents and checksums to the archived versions if available.

## Experiment reproduction: recommended execution order

All commands below assume the repository root is the working directory. Do not mix this workflow with scripts from the separate upstream clone.

### A. Prepare data and features

```bash
uv run python scripts/make_split.py
uv run python scripts/make_features.py
```

Expected files:

- `data/processed/split_indices.npz` — train/test row indices
- `data/processed/features.npz` — `X_raw` (6000×100), `X_basic` (6000×3), `X_expanded` (6000×8), and `y` (6000,)

### B. Classical baseline, tuning, and ablation

```bash
uv run python scripts/train_models.py
uv run python scripts/tune_models.py
uv run python scripts/run_ablation.py
```

Expected files:

- `results/cv_baselines.csv`
- `results/tuning_raw.csv`
- `results/ablation_results.csv`

### C. Final fixed-split LR and uncertainty

```bash
uv run python scripts/final_evaluation.py
uv run python scripts/repeated_seeds.py
uv run python scripts/create_figures.py
```

Expected files:

- `results/final_predictions.csv` (includes `Original Row`, `Actual`, `Predicted`)
- `results/final_test_results.csv`
- `results/repeated_seeds.csv` and `results/repeated_seeds_summary.csv`
- `results/figures/` with evaluation figures

### D. Historical neural-network reproduction (R1)

This is a **1,000-epoch reproduction of the upstream notebook-style protocol**, *not* a rerun of the project's fixed split.

```bash
uv run python scripts/reproduce_original.py --epochs 2 --output-dir results/reproduction/smoke
uv run python scripts/reproduce_original.py
```

The two-epoch command is only a smoke test. The full result is saved in:

- `results/reproduction/original_run.json`
- `results/reproduction/historical_split_indices.npz`
- `results/reproduction/original_predictions.csv`
- `results/reproduction/training_history.csv`
- `results/reproduction/reference_training_curve.pdf`

**Faithfulness note:** The upstream notebook calls dropout modules but discards their outputs, so the reference implementation retains that behavior. It also reports *last-mini-batch* loss at logged epochs, not epoch-mean loss.

### E. Matched original-architecture comparison (R2)

R2 fits the reference 100→30→20→3 neural architecture with the *same saved project training indices* and evaluates on the *same test rows* as the earlier LR. It reads `results/final_predictions.csv`; therefore run section C first.

```bash
uv run python scripts/compare_reference.py --epochs 2 --output-dir results/reproduction/matched_smoke
uv run python scripts/compare_reference.py
uv run python scripts/plot_reference_paired_ci.py
```

Outputs:

- `results/reproduction/matched/matched_summary.json`
- `results/reproduction/matched/matched_comparison.csv`
- `results/reproduction/matched/matched_predictions.csv`
- `results/reproduction/matched/matched_training_history.csv`
- `results/reproduction/matched/matched_training_curve.pdf`
- `results/reproduction/matched/matched_reference_confusion_matrix.pdf`
- `paper/figures/reference_paired_ci.pdf` (if the supplied plotting helper is installed)

**Test-set note:** R2 was added after the LR test results had already been inspected. Report this matched test as a **post-hoc exploratory comparison**, not a new untouched confirmatory evaluation.

## Measured results (this project)

| Experiment | Model | Accuracy | Macro-F1 | Notes |
| --- | --- | ---: | ---: | --- |
| Training CV, raw 100 bits | Dummy | 0.3331 | 0.1666 | 3 folds |
| Training CV, raw 100 bits | Logistic Regression | 0.5565 | 0.5507 | `C=1` |
| Training CV, raw 100 bits | Random Forest | 0.5313 | 0.5199 | Depth 8 |
| Training CV, raw 100 bits | Tuned MLP | — | 0.5362 | Hidden size 64; best CV macro-F1 |
| Final fixed test | Logistic Regression | **0.5617** | **0.5550** | 1,200 rows |
| Historical R1 | Reference PyTorch MLP | **0.5683** | **0.5534** | Different original-style split; 1,000 epochs |
| Matched R2 | Reference PyTorch MLP | **0.5400** | **0.5213** | Same test rows as LR |

The upstream notebook's saved **58.67%** accuracy is a *reference number*; it is **not** an exact matched evaluation against this project's saved split.

### Feature ablation: three-fold CV macro-F1

| Model | Raw 100 bits | Basic 3 | Expanded 8 |
| --- | ---: | ---: | ---: |
| LR | 0.5507 | 0.5043 | 0.5044 |
| RF | 0.5199 | 0.4875 | 0.4971 |
| MLP (64) | 0.5362 | 0.4973 | 0.4972 |

The compact features were evaluated at hyperparameters selected on raw bits, not tuned independently for each representation.

### Uncertainty and repeated seeds

- Selected LR test accuracy: **0.5617**, 95% bootstrap CI **[0.5317, 0.5867]**.
- Selected LR test macro-F1: **0.5550**, 95% bootstrap CI **[0.5262, 0.5802]**.
- Five fixed training seeds: RF CV macro-F1 **0.5112 ± 0.0076**, MLP CV macro-F1 **0.5299 ± 0.0048** (sample SD across seed-level CV means).
- R2 paired difference **reference MLP − LR**: accuracy **−0.0217**, 95% paired CI **[−0.0450, 0.00335]**; macro-F1 **−0.0337**, 95% paired CI **[−0.05825, −0.00725]**.
- The paired accuracy interval includes zero; the macro-F1 interval excludes zero for this fixed pair of models. The intervals assume sufficient independence of the original sequences and do not capture model-selection or training-seed uncertainty.

## Feature definitions

- **Raw (100):** one numerical input for each ordered bit position.
- **Basic (3):** frequency of ones; adjacent transition rate; longest identical-bit run.
- **Expanded (8):** the basic three plus lag-2 equality rate and the frequency of ones in each of four consecutive 25-bit blocks.

The overall fraction of ones equals the mean of the four block fractions, so the expanded set contains deliberate redundancy. These statistics do not constitute entropy certification.

## Suggested repository organization

```text
rng-entropy-ml/
├── data/raw/AI_2qubits_training_data.txt
├── data/processed/features.npz
├── data/processed/split_indices.npz
├── scripts/
│   ├── make_split.py
│   ├── make_features.py
│   ├── train_models.py
│   ├── tune_models.py
│   ├── run_ablation.py
│   ├── final_evaluation.py
│   ├── repeated_seeds.py
│   ├── create_figures.py
│   ├── reference_model.py
│   ├── reproduce_original.py
│   ├── compare_reference.py
│   └── plot_reference_paired_ci.py
├── results/
│   ├── cv_baselines.csv
│   ├── tuning_raw.csv
│   ├── ablation_results.csv
│   ├── final_predictions.csv
│   ├── final_test_results.csv
│   ├── repeated_seeds.csv
│   ├── repeated_seeds_summary.csv
│   ├── reproduction/original_run.json
│   └── reproduction/matched/matched_summary.json
├── paper/
│   ├── main.tex
│   ├── final_paper.pdf
│   └── figures/
├── references/
│   └── original_ML_solution.ipynb   # Optional attributed archive
├── pyproject.toml
├── uv.lock
└── README.md
```

This is the *target* structure. Verify file existence after copying the report and script additions; do not claim uncreated files are present.

## Compiling the IEEE paper

With a LaTeX distribution and the included `paper/figures/`:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
cd ..
```

Alternatively, upload the supplied IEEE Overleaf ZIP to Overleaf and set `main.tex` as the main file.

## Interpretation and limitations

- The model learns statistical distinctions associated with *source labels*; it does not prove a physical mechanism or a defect in RNG entropy.
- Original platform label mapping and acquisition-session information remain uncertain from the inspected file.
- R1 differs numerically from the saved notebook result; software and split-realization differences are possible explanations, not confirmed causes.
- R2 is paired on identical test rows but was added **after** the LR test result was examined.
- Repeated seeds measure training randomness; bootstrap intervals measure conditional sampling uncertainty. Neither accounts for potential dependence from shared acquisition sessions.
- Model parameter counts are not direct measurements of training speed or computational cost.

## Version control and verification

Before submitting, confirm that all relevant files are included and no local environment or secrets are accidentally committed:

```bash
git status --short
git remote -v
git ls-files | grep -E '^(scripts/|results/|paper/|data/processed/|pyproject.toml|uv.lock|README.md)'
git rev-parse HEAD
```

After pushing, inspect the *remote* GitHub repository in a browser, check the PDF, and verify that the final commit hash in the submission matches the committed paper and code.
