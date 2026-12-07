#!/usr/bin/env python3
"""Reproduce the whole RNG source-classification project with one command.

    uv sync --locked
    uv run --locked python run_project.py            # everything (about 5 minutes on a laptop)
    uv run --locked python run_project.py --quick    # skip the original study, reuse its saved CSVs

Stages
  1  Data          verify checksum, audit, split, features
  2  Study         the original paper pipeline: baselines, tuning, ablation, final LR test,
                   seeds, position controls, learning curves, figures
  3  Course        exploratory statistics, PCA and clustering, model zoo with repeated CV,
                   bootstrap/jackknife intervals, Bayes-optimal ceiling
  4  Report        results/report.html: one page with every figure and the headline numbers
  5  Paper         paper/final_paper.pdf, if latexmk and IEEEtran are installed
  (optional)       --with-reference reruns the PyTorch reference network (needs the extra)

Each script's console output goes to results/logs/<script>.log.
"""

import argparse
import hashlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Windows consoles default to a legacy code page; force UTF-8 so the banner and
# check marks print everywhere.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
LOGS = ROOT / "results" / "logs"
DATA_FILE = ROOT / "data" / "raw" / "AI_2qubits_training_data.txt"
DATA_SHA256 = "7ac4a8c21214ecc2878a8863c7e57f28bfd889341302db2e73335a9b1c49539b"

STAGES = {
    "data": ("Data: audit, split, features",
             ["dataset_audit.py", "make_split.py?", "make_features.py"]),
    "study": ("Original study: baselines, tuning, ablation, held-out LR",
              ["train_models.py", "tune_models.py", "run_ablation.py", "final_evaluation.py",
               "repeated_seeds.py", "shuffle_control.py", "learning_curve.py", "lr_weights.py",
               "extra_models.py", "create_figures.py", "paper_figures.py",
               "study_diagnostics.py"]),
    "course": ("Course methods: EDA, PCA/clustering, model zoo, Bayes ceiling",
               ["course_explore.py", "course_unsupervised.py", "course_models.py"]),
    "reference": ("PyTorch reference network (R1, R2)",
                  ["reproduce_original.py", "compare_reference.py", "plot_reference_paired_ci.py"]),
}

DESCRIPTIONS = {
    "dataset_audit.py": "integrity audit of 6,000 rows",
    "make_split.py": "stratified 80/20 split (only if missing)",
    "make_features.py": "raw / basic / expanded feature matrices",
    "train_models.py": "majority, LR, RF, MLP baselines (3-fold CV)",
    "tune_models.py": "small hyperparameter grids",
    "run_ablation.py": "3 models x 3 representations",
    "final_evaluation.py": "single held-out test of raw-bit LR",
    "repeated_seeds.py": "RF/MLP over five training seeds",
    "shuffle_control.py": "position-shuffle controls",
    "learning_curve.py": "learning curves",
    "lr_weights.py": "LR coefficients by bit position",
    "extra_models.py": "odd/even features, SVM, boosting, n-grams",
    "create_figures.py": "dataset and ablation figures",
    "paper_figures.py": "fingerprint, confusion matrix, seed plots",
    "study_diagnostics.py": "split walkthrough, model anatomy, fit diagnostics",
    "course_explore.py": "bit raster, binomial PMF, ACF, spectrum, pair patterns",
    "course_unsupervised.py": "PCA scree/projection, K-means, GMM, Ward",
    "course_models.py": "15 models, repeated CV, bootstrap/jackknife, Bayes limit",
    "reproduce_original.py": "R1: historical PyTorch protocol (1,000 epochs)",
    "compare_reference.py": "R2: reference network on the project split",
    "plot_reference_paired_ci.py": "paired bootstrap figure",
}

# --------------------------------------------------------------------------------------
# Console helpers: rich when available, plain text otherwise.
# --------------------------------------------------------------------------------------
try:
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.markup import escape
    from rich.text import Text

    console = Console(highlight=False)
    RICH = True
except ImportError:  # pragma: no cover - plain fallback
    RICH = False

    def escape(text):
        return text

    class _Plain:
        def print(self, *args, **kwargs):
            print(*[str(a) for a in args])

        def rule(self, title=""):
            print(f"\n==== {title} ====")

    console = _Plain()


def banner():
    title = "RNG Source Classification  ·  reproducible ML pipeline"
    sub = ("6,000 sequences · 100 bits each · 3 sources · CPE 486/586\n"
           f"Python {platform.python_version()} · {platform.system()} {platform.machine()}")
    if RICH:
        art = Text("\n".join([
            "  ██████  ███    ██  ██████      ███    ███ ██      ",
            "  ██   ██ ████   ██ ██           ████  ████ ██      ",
            "  ██████  ██ ██  ██ ██   ███     ██ ████ ██ ██      ",
            "  ██   ██ ██  ██ ██ ██    ██     ██  ██  ██ ██      ",
            "  ██   ██ ██   ████  ██████      ██      ██ ███████ ",
        ]), style="bold #3E7CB1")
        console.print(Panel.fit(Text.assemble(art, "\n\n", (title, "bold"), "\n", (sub, "dim")),
                                border_style="#168783", padding=(1, 3)))
    else:
        print("=" * 72 + f"\n{title}\n{sub}\n" + "=" * 72)


def ok(msg):
    console.print(f"[bold green]✔[/] {msg}" if RICH else f"[ok] {msg}")


def warn(msg):
    console.print(f"[bold yellow]![/] {msg}" if RICH else f"[!] {msg}")


def fail(msg):
    console.print(f"[bold red]✘[/] {msg}" if RICH else f"[x] {msg}")


# --------------------------------------------------------------------------------------
# Running scripts
# --------------------------------------------------------------------------------------
def run_script(name, env):
    """Run scripts/<name> from the repository root, logging its output."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{Path(name).stem}.log"
    start = time.time()
    label = f"{name:<28s} [dim]{DESCRIPTIONS.get(name, '')}[/]" if RICH else name
    if RICH:
        with console.status(f"[bold]{name}[/] …", spinner="dots"):
            proc = subprocess.run([sys.executable, str(SCRIPTS / name)], cwd=ROOT, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  encoding="utf-8", errors="replace")
    else:
        print(f"  running {name} …", flush=True)
        proc = subprocess.run([sys.executable, str(SCRIPTS / name)], cwd=ROOT, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  encoding="utf-8", errors="replace")
    log.write_text(proc.stdout, encoding="utf-8")
    dt = time.time() - start
    if proc.returncode != 0:
        fail(f"{name} failed after {dt:.1f}s — last lines of {log.relative_to(ROOT)}:")
        for line in proc.stdout.strip().splitlines()[-15:]:
            console.print(f"    {line}" if not RICH else Text(f"    {line}", style="red"))
        raise SystemExit(1)
    ok(f"{label}  [cyan]{dt:5.1f}s[/]" if RICH else f"{name}  {dt:5.1f}s")
    return dt


def run_stage(key, env, timings):
    title, scripts = STAGES[key]
    console.rule(f"[bold #17365B]{title}" if RICH else title)
    total = 0.0
    for script in scripts:
        if script.endswith("?"):
            script = script[:-1]
            if (ROOT / "data" / "processed" / "split_indices.npz").is_file():
                ok(f"{script:<28s} [dim]saved split found, reused[/]" if RICH
                   else f"{script} (saved split reused)")
                continue
        total += run_script(script, env)
    timings[title] = total


def verify_data():
    console.rule("[bold #17365B]Checks" if RICH else "Checks")
    digest = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        fail(f"SHA-256 mismatch for {DATA_FILE.name}: {digest}")
        raise SystemExit(1)
    ok(f"dataset checksum  [dim]{digest[:16]}…[/]" if RICH else f"dataset checksum {digest[:16]}")
    missing = [m for m in ("numpy", "pandas", "sklearn", "scipy", "matplotlib")
               if importlib.util.find_spec(m) is None]
    if missing:
        fail(f"missing packages: {', '.join(missing)}  (run: uv sync --locked)")
        raise SystemExit(1)
    import sklearn
    ok(f"scikit-learn {sklearn.__version__}, environment complete")


# --------------------------------------------------------------------------------------
# Paper
# --------------------------------------------------------------------------------------
def build_paper(timings):
    console.rule("[bold #17365B]Paper" if RICH else "Paper")
    if shutil.which("latexmk") is None:
        warn("latexmk not found — skipping the PDF build (see docs/reproduction.md)")
        return
    start = time.time()
    with tempfile.TemporaryDirectory(prefix="rng-paper-") as tmp:
        cmd = ["latexmk", "-cd", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
               f"-outdir={tmp}", "paper/main.tex"]
        proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace")
        (LOGS / "paper.log").write_text(proc.stdout, encoding="utf-8")
        if proc.returncode != 0:
            warn("LaTeX build failed — see results/logs/paper.log (figures and results are fine)")
            return
        shutil.copy(Path(tmp) / "main.pdf", ROOT / "paper" / "final_paper.pdf")
    timings["Paper"] = time.time() - start
    ok(f"paper/final_paper.pdf  [cyan]{timings['Paper']:5.1f}s[/]" if RICH
       else "paper/final_paper.pdf")


# --------------------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------------------
def summary(timings, started):
    import pandas as pd

    res = ROOT / "results"
    lr = pd.read_csv(res / "final_test_results.csv")
    zoo_path, head_path = res / "course" / "model_zoo.csv", res / "course" / "headline.csv"
    console.rule("[bold #17365B]Results" if RICH else "Results")

    r0 = lr.iloc[0]
    rows = [("Original study: LR on 100 raw bits",
             f"{r0['Test Accuracy']:.2%}  [{r0['Accuracy CI Low']:.1%}, {r0['Accuracy CI High']:.1%}]")]
    if head_path.is_file():
        h = pd.read_csv(head_path, index_col=0)["value"]
        rows += [
            (escape(f"CV-selected: {h['selected_model']}"), f"{float(h['selected_test_acc']):.2%}  "
             f"[{float(h['selected_test_acc_lo']):.1%}, {float(h['selected_test_acc_hi']):.1%}]"),
            ("Bayes-optimal ceiling (pair model, 100 bits)", f"{float(h['bayes_exact_100bits']):.2%}"),
            ("Reference notebook (Kołcz et al.)", f"{float(h['reference_notebook_acc']):.2%}"),
            ("Chance (3 balanced sources)", "33.33%"),
        ]
    if RICH:
        t = Table(box=box.ROUNDED, title="Held-out accuracy on 1,200 test sequences",
                  title_style="bold", header_style="bold #17365B")
        t.add_column("Result")
        t.add_column("Accuracy", justify="right")
        for r in rows:
            t.add_row(*r)
        console.print(t)
        if zoo_path.is_file():
            z = pd.read_csv(zoo_path).sort_values("cv_f1_mean", ascending=False).head(6)
            t2 = Table(box=box.SIMPLE_HEAVY, title="Top models by 5×3 repeated CV (development only)",
                       title_style="bold", header_style="bold #17365B")
            for c in ("Model", "Features", "CV macro-F1 (95% CI)", "Test acc."):
                t2.add_column(c, justify="right" if c != "Model" else "left")
            for _, r in z.iterrows():
                t2.add_row(escape(r.model), escape(r.features),
                           f"{r.cv_f1_mean:.3f} [{r.cv_f1_lo:.3f}, {r.cv_f1_hi:.3f}]",
                           f"{r.test_acc:.3f}")
            console.print(t2)
        tt = Table(box=box.MINIMAL, show_header=False)
        for k, v in timings.items():
            tt.add_row(k, f"{v:6.1f} s")
        tt.add_row("[bold]Total[/]", f"[bold]{time.time() - started:6.1f} s[/]")
        console.print(tt)
        console.print(Panel.fit(
            "[bold]Open these[/]\n"
            "  results/report.html          every figure with its takeaway\n"
            "  paper/final_paper.pdf        IEEE paper\n"
            "  results/course/*.csv         numbers behind the new figures\n"
            "  results/logs/*.log           full console output of every step",
            border_style="#168783"))
    else:
        for r in rows:
            print(f"  {r[0]:<50s} {r[1]}")
        print(f"  total time {time.time() - started:.1f} s; open results/report.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true",
                        help="skip the original study stage and reuse its committed results")
    parser.add_argument("--no-paper", action="store_true", help="do not build the LaTeX paper")
    parser.add_argument("--with-reference", action="store_true",
                        help="also rerun the PyTorch reference network (uv sync --extra reference)")
    args = parser.parse_args()

    started = time.time()
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("PYTHONWARNINGS", "ignore")
    sys.path.insert(0, str(SCRIPTS))

    banner()
    verify_data()
    timings = {}
    run_stage("data", env, timings)
    if args.quick:
        console.rule("[bold #17365B]Original study" if RICH else "Original study")
        warn("--quick: reusing the committed study results")
    else:
        run_stage("study", env, timings)
    run_stage("course", env, timings)
    if args.with_reference:
        if importlib.util.find_spec("torch") is None:
            warn("PyTorch not installed — run: uv sync --locked --extra reference")
        else:
            env["OMP_NUM_THREADS"] = "1"
            run_stage("reference", env, timings)

    console.rule("[bold #17365B]Report" if RICH else "Report")
    start = time.time()
    from build_report import build
    out = build()
    timings["Report"] = time.time() - start
    ok(f"{out.relative_to(ROOT)}  [cyan]{timings['Report']:5.1f}s[/]" if RICH else str(out))

    if not args.no_paper:
        build_paper(timings)
    summary(timings, started)


if __name__ == "__main__":
    main()
