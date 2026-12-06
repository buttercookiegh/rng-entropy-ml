# RNG Source Classification

## Contents

- [paper/](paper/)
  - [LaTeX source](paper/main.tex), [compiled IEEE paper](paper/final_paper.pdf), and [figures](paper/figures/)
- [data/](data/)
  - [Raw sequences](data/raw/) and [processed features and split](data/processed/)
- [scripts/](scripts/)
  - [Reproduction entry point](scripts/reproduce.py)
- [results/](results/)
  - [Model-fit diagnostics](results/diagnostics/) and [reference comparisons](results/reproduction/)
- [docs/](docs/)
  - [Reproduction and PDF build guide](docs/reproduction.md)

## Study

Three classifiers distinguish the sources of 6,000 labeled 100-bit sequences. Logistic regression on the ordered bits achieved **56.17% accuracy** and **0.5550 macro-F1** on the 1,200 held-out sequences.

[Dataset and split](paper/figures/data_and_split.pdf) · [Model diagrams](paper/figures/model_anatomy.pdf) · [Training and validation](paper/figures/fit_diagnostics.pdf)

## Reproduce the figures

~~~bash
uv sync --locked
uv run --locked python scripts/reproduce.py showcase
~~~

The [reproduction guide](docs/reproduction.md) covers the full study, dataset attribution, and the LaTeX build.
