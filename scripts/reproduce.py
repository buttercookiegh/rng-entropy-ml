"""Run either the showcase figures or the full classical experiment."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CLASSICAL_STEPS = (
    "make_features.py",
    "train_models.py",
    "tune_models.py",
    "run_ablation.py",
    "final_evaluation.py",
    "repeated_seeds.py",
    "shuffle_control.py",
    "learning_curve.py",
    "lr_weights.py",
    "extra_models.py",
    "create_figures.py",
    "paper_figures.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="showcase", choices=("showcase", "classical"))
    args = parser.parse_args()
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    steps = []
    if args.stage == "classical":
        steps.append("dataset_audit.py")
        if not (ROOT / "data/processed/split_indices.npz").is_file():
            steps.append("make_split.py")
        steps.extend(CLASSICAL_STEPS)
    steps.append("study_diagnostics.py")

    for script in steps:
        print(f"Running {script}", flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script)],
            cwd=ROOT,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
