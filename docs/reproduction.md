# Reproduction guide

Run commands from the root of the repository. The distribution is a research checkout with a locked Python environment and a script entry point.

## One command

~~~bash
./run.sh            # macOS / Linux   (Windows: run.bat;  VS Code: Ctrl+Shift+B)
./run.sh --quick    # reuse the original study's saved CSVs
~~~

The launchers call `uv run --locked python run_project.py` when uv is installed and fall back to a pip-built `.venv` from `requirements.txt` otherwise.

`run_project.py` writes `results/report.html`, rebuilds `paper/final_paper.pdf` when `latexmk` and IEEEtran are available, and logs every step to `results/logs/`. The sections below describe the individual stages.

## Build the IEEE paper

The checkout includes every figure the paper uses in [paper/figures/](../paper/figures/). With TeX Live and IEEEtran available, run these commands from the repository root.

~~~bash
paper_build_dir="$(mktemp -d "${TMPDIR:-/tmp}/rng-paper.XXXXXX")" &&
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir="$paper_build_dir" paper/main.tex &&
cp "$paper_build_dir/main.pdf" paper/final_paper.pdf
~~~

The build writes intermediate files to the temporary directory. The last command replaces the tracked PDF after a successful build. For Overleaf, upload the LaTeX source and its figures directory together.

## Run the figures or the full study

| Command | What it runs |
| --- | --- |
| uv run --locked python scripts/reproduce.py showcase | Builds the three showcase figures and their CSVs from the saved split and feature archive. The models use only development rows. The split plot counts labels in both partitions. |
| uv run --locked python scripts/reproduce.py classical | Audits and prepares the data, runs the classical comparisons and held-out LR evaluation, then builds the plots and diagnostics. |

First run the locked setup:

~~~bash
uv sync --locked
~~~

The checkout's .python-version selects Python 3.11. If uv cannot locate it, run **uv python install 3.11**, then sync again. The lockfile records the exact dependency versions. The optional **reference** extra installs PyTorch for R1 and R2.

The full workflow reuses the saved indices. It creates them only if they are missing and writes generated outputs over their previous copies. For a numerical comparison with the archived run, rerun in a fresh clone and inspect the CSV differences. The archived study results came from macOS ARM64. The new diagnostic outputs were generated on Linux using Python 3.11.18, scikit-learn 1.9.1, and NumPy 2.4.6. Small platform differences can affect individual model scores.

## Data and attribution

- [NoiseVsRandomness dataset at dc7b6ac](https://github.com/hubertkolcz/NoiseVsRandomness/tree/dc7b6ac21681d101b4b7fd7ce9edf0858f5e715c), [local copy](../data/raw/AI_2qubits_training_data.txt), and [third-party notices](../THIRD_PARTY_NOTICES.md)
- [Upstream training notebook](https://github.com/hubertkolcz/NoiseVsRandomness/blob/dc7b6ac21681d101b4b7fd7ce9edf0858f5e715c/notebooks/ML_solution.ipynb)
- Kołcz, Pandey, and Shah (2026), [DOI 10.1007/978-3-032-13855-2_13](https://doi.org/10.1007/978-3-032-13855-2_13)
- SHA-256 **7ac4a8c21214ecc2878a8863c7e57f28bfd889341302db2e73335a9b1c49539b**

Verify the original file before regenerating indices. The split stores zero-based row indices, so keep the original file order.

~~~bash
shasum -a 256 data/raw/AI_2qubits_training_data.txt
~~~

| Archive field | Shape | What it contains |
| --- | --- | --- |
| X_raw | 6,000 × 100 | One column per bit position. Reading each record as text preserves leading zeros. |
| X_basic | 6,000 × 3 | Fraction of ones, adjacent transition rate, longest identical-bit run. |
| X_expanded | 6,000 × 8 | The basic three features, lag-two agreement, and fractions of ones in four consecutive 25-bit blocks. |
| y | 6,000 | One source label for each row, in the same order as the feature matrices. |

Feature construction uses one sequence at a time. The expanded representation includes redundancy because the overall fraction of ones equals the mean of the four block fractions. The scaler for LR and the study MLP is fitted inside each CV training partition. RF uses the original feature scales.

## Individual Python scripts

Run an individual stage with **uv run --locked python scripts/NAME.py**. Follow the order here if regenerating results from the data. The scripts in the same row can be run in the listed order.

| Stage | Python entry points | Outputs to inspect |
| --- | --- | --- |
| Audit and prepare | dataset_audit.py, make_split.py if indices are missing, make_features.py | [Data audit](../results/dataset_audit.csv), split indices, X_raw / X_basic / X_expanded / y |
| Baseline, tune, ablate | train_models.py, tune_models.py, run_ablation.py | [Baseline CV](../results/cv_baselines.csv), [tuning](../results/tuning_raw.csv), [ablation](../results/ablation_results.csv) |
| Evaluate selected LR | final_evaluation.py, repeated_seeds.py | [Final test](../results/final_test_results.csv), [test predictions with row indices](../results/final_predictions.csv), [training seed summary](../results/repeated_seeds_summary.csv) |
| Check positional signal | shuffle_control.py, lr_weights.py, extra_models.py | [Shuffle control](../results/shuffle_control_summary.csv), [LR coefficients](../results/lr_weights_summary.csv), [additional CV models](../results/extra_models.csv) |
| Generate results figures | learning_curve.py, create_figures.py, paper_figures.py | LR/MLP learning curve, dataset histogram, ablation, positional profile, confusion matrix, and seed variability. |
| Course analyses | course_explore.py, course_unsupervised.py, course_models.py | [EDA tables](../results/course/), [model zoo](../results/course/model_zoo.csv), [headline numbers](../results/course/headline.csv), [figures](../results/figures/course/) |
| Generate the showcase | study_diagnostics.py | [Split counts](../results/diagnostics/split_counts.csv), [learning curves](../results/diagnostics/learning_curves.csv), [MLP loss history](../results/diagnostics/mlp_loss_history.csv), [paper figures](../paper/figures/) |

## The paper's evidence

| Paper section | Figure or table | How to read it |
| --- | --- | --- |
| Dataset | [One example record and the split](../paper/figures/data_and_split.pdf) | Follow file row 1 into its raw, basic, and expanded representations. The 80/20 split preserves 400 test examples per class. |
| Learning methods | [MLP and fitted forest tree](../paper/figures/model_anatomy.pdf) | The selected scikit-learn MLP is 100 → 64 → 3 with 6,659 trainable parameters. The tree shows the first two decision levels of one of the 100 fitted estimators. |
| Reproducibility | [Proposal](../reports/tentative_model.pdf) and [workflow](../paper/figures/workflow.pdf) | The course proposal began with three summary features and two candidate tasks. The implemented study focused on source labels, evaluated raw versus engineered inputs, and then examined the position signal. |
| Results | [Feature ablation](../paper/figures/feature_ablation.pdf) and [position control](../results/shuffle_control_summary.csv) | Raw bits preserve the location of each observation. Within-sequence shuffling preserves the count of ones and removes much of the source signal. |
| Results | [Fit diagnostics](../paper/figures/fit_diagnostics.pdf) | Panel A uses the study estimators with their usual settings and shared training CV. Panel B reruns the MLP architecture for 150 epochs with early stopping disabled. Each timeline point is the mean predictive cross-entropy across three folds. The lowest mean validation loss is descriptive and leaves the original model selection intact. |
| Results | [Test confusion matrix](../paper/figures/confusion_matrix.pdf) | Diagnose the selected LR's class-specific errors on the 1,200 held-out sequences. |

For the per-epoch figure, both curves score **−log of the probability assigned to the true class**, averaged over the corresponding set. The plotted values omit the L2 penalty so the two sets use the same scoring rule. The study MLP uses its own internal validation accuracy for early stopping. The PyTorch reference network has two hidden layers, uses L1 regularization, and logs last-batch loss under its original protocol.

## Optional reference experiments

Install the same locked environment with the PyTorch extra:

~~~bash
uv sync --locked --extra reference
export OMP_NUM_THREADS=1
~~~

| Experiment | Run | Evidence |
| --- | --- | --- |
| R1 smoke test | uv run --locked --extra reference python scripts/reproduce_original.py --epochs 2 --output-dir results/reproduction/smoke | Checks the reference code and output paths. |
| R1 historical protocol | uv run --locked --extra reference python scripts/reproduce_original.py | [Historical run](../results/reproduction/original_run.json), historical split, predictions, and training history. |
| R2 matched split | uv run --locked --extra reference python scripts/compare_reference.py | [Matched results](../results/reproduction/matched/matched_summary.json), aligned per-row predictions, and training history. Run the LR evaluation first if its saved predictions are missing. |
| Paired interval | uv run --locked python scripts/plot_reference_paired_ci.py | [Paired bootstrap figure](../paper/figures/reference_paired_ci.pdf). |

R1 uses the upstream-style unstratified split. R2 uses the same project test rows as the selected LR and was added after those test results had been reviewed. The PyTorch reference classifier is 100 → 30 → 20 → 3. It preserves the upstream notebook's effective dropout behavior because that notebook discards the values returned by its dropout calls.
