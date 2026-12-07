# Identifying RNG sources from 100 bits

Can you tell which random number generator (RNG) produced a sequence by looking at just 100 bits? This project compares 15 classifiers on 6,000 labeled sequences from three sources. It uses 4,800 sequences for training and model selection and holds out 1,200 for testing (400 per source).

[Read the final paper (PDF)](paper/final_paper.pdf) · [Dataset source and credits](THIRD_PARTY_NOTICES.md)

## Repository structure

```text
rng-entropy-ml/
├── .vscode/                  VS Code project settings
├── data/
│   ├── raw/                  Original bit sequences and source labels
│   └── processed/            Model inputs and saved train/test split
├── docs/                     Reproduction notes
├── paper/                    LaTeX source, figures, and final PDF
├── reports/                  Supporting project reports
├── results/                  Scores, predictions, and plots
│   └── report.html           All figures in one browser report
├── scripts/                  Individual steps in the analysis
├── run_project.py            Runs the study from start to finish
├── run.sh                    macOS/Linux launcher
├── run.bat                   Windows launcher
├── .gitattributes            Git file settings
├── .gitignore                Files Git skips, including the local environment
├── .python-version           Python version for this project
├── pyproject.toml            Project settings and dependencies
├── uv.lock                   Exact dependency versions
├── requirements.txt          Python dependency list for pip
├── THIRD_PARTY_NOTICES.md    Dataset and reference-code credits
└── README.md
```

## Reproduce with uv

Open the folder containing `run_project.py` in VS Code and choose **Terminal → New Terminal**. If you need to install uv, use `brew install uv` on a Mac with Homebrew. [Other installation options](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv sync --locked
uv run --locked python run_project.py
```

The first command sets up `.venv/` with the versions in [uv.lock](uv.lock). The second runs the analysis. When it finishes, open `results/report.html` in your browser to view the figures. On macOS, run `open results/report.html`.

## Results

All three models below were evaluated on the same 1,200 test sequences. Random guessing averages 33.33% accuracy.

| Model | Input per sequence | Test accuracy | Test macro-F1 |
| --- | --- | ---: | ---: |
| Logistic regression | All 100 bits | 56.17% | 0.5550 |
| RBF support vector machine (selected by cross-validation) | Fraction of ones at odd and at even positions | **57.00%** | **0.5652** |
| Multinomial naive Bayes (exploratory) | Counts of `00`, `01`, `10`, and `11` pairs | 58.00% | 0.5723 |

The sources differed most in how often a 1 appeared at even positions. Under the paper’s model of 50 independent bit pairs per sequence, the best possible accuracy for 100 bits is **58.08%**.
