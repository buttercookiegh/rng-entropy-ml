"""Build results/report.html: a single self-contained page with every figure,
the headline numbers, and a one-line takeaway under each figure.

All numbers are read from the CSVs written by the pipeline, so the page stays
correct after a rerun. Images are embedded, so the file can be shared alone.

    uv run --locked python scripts/build_report.py
"""

import base64
import html
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
COURSE = RES / "course"
OUT = RES / "report.html"


def img(path):
    p = ROOT / path
    if not p.is_file():
        return f'<div class="missing">missing: {html.escape(str(path))}</div>'
    data = base64.b64encode(p.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{html.escape(p.stem)}">'


def card(value, label, tone=""):
    return f'<div class="card {tone}"><div class="v">{value}</div><div class="l">{label}</div></div>'


def figure(path, title, takeaway, course=""):
    tag = f'<span class="tag">{course}</span>' if course else ""
    return (f'<figure><figcaption><h3>{title}{tag}</h3><p>{takeaway}</p></figcaption>'
            f'{img(path)}</figure>')


def zoo_table(z):
    z = z.sort_values("cv_f1_mean", ascending=False)
    best = z.iloc[0]
    rows = []
    for _, r in z.iterrows():
        cls = ' class="best"' if r.model == best.model and r.features == best.features else ""
        rows.append(
            f"<tr{cls}><td>{html.escape(r.model)}</td><td>{html.escape(r.features)}</td>"
            f"<td>{html.escape(str(r.chapter))}</td>"
            f"<td>{r.cv_f1_mean:.3f} <small>[{r.cv_f1_lo:.3f}, {r.cv_f1_hi:.3f}]</small></td>"
            f"<td>{r.test_acc:.3f} <small>[{r.test_acc_lo:.3f}, {r.test_acc_hi:.3f}]</small></td>"
            f"<td>{r.test_f1:.3f}</td><td><small>{html.escape(str(r.params))}</small></td></tr>")
    return ("<table><thead><tr><th>Model</th><th>Features</th><th>Course</th>"
            "<th>Repeated-CV macro-F1 (95% CI)</th><th>Test accuracy (bootstrap 95% CI)</th>"
            "<th>Test macro-F1</th><th>Tuned setting</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


CSS = """
:root{--navy:#17365B;--teal:#168783;--blue:#3E7CB1;--orange:#CD7849;--bg:#F6F8FA;--ink:#1d2433}
*{box-sizing:border-box}body{margin:0;font-family:Georgia,'Times New Roman',serif;color:var(--ink);background:var(--bg)}
header{background:linear-gradient(120deg,var(--navy),var(--teal));color:#fff;padding:48px 7vw 40px}
header h1{margin:0 0 6px;font-size:2.1rem;letter-spacing:.3px}header p{margin:0;opacity:.88;max-width:900px;line-height:1.5}
.bits{font-family:ui-monospace,Menlo,monospace;font-size:.78rem;opacity:.55;margin-top:14px;white-space:nowrap;overflow:hidden}
main{max-width:1180px;margin:0 auto;padding:28px 5vw 70px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:-58px 0 30px}
.card{background:#fff;border-radius:12px;padding:16px 18px;box-shadow:0 4px 18px rgba(23,54,91,.12);border-top:4px solid var(--blue)}
.card.good{border-top-color:var(--teal)}.card.ref{border-top-color:#C0392B}.card.lim{border-top-color:#222}
.card .v{font-size:1.7rem;font-weight:bold;color:var(--navy)}.card .l{font-size:.86rem;color:#555;margin-top:4px;line-height:1.35}
h2{color:var(--navy);border-bottom:2px solid #dde3ea;padding-bottom:6px;margin-top:46px}
.lead{line-height:1.6;max-width:960px}
figure{background:#fff;margin:18px 0;padding:18px 20px;border-radius:12px;box-shadow:0 2px 10px rgba(0,0,0,.05)}
figure img{width:100%;height:auto;display:block;margin-top:8px}
figcaption h3{margin:0 0 4px;font-size:1.05rem;color:var(--navy)}figcaption p{margin:0;line-height:1.5;color:#333}
.tag{font-family:system-ui,sans-serif;font-size:.7rem;background:#E6F2F1;color:var(--teal);padding:2px 8px;border-radius:20px;margin-left:10px;vertical-align:middle}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media(max-width:900px){.grid2{grid-template-columns:1fr}}
table{width:100%;border-collapse:collapse;background:#fff;font-size:.88rem;border-radius:10px;overflow:hidden;box-shadow:0 2px 10px rgba(0,0,0,.05)}
th{background:var(--navy);color:#fff;text-align:left;padding:8px 10px;font-weight:normal}td{padding:7px 10px;border-bottom:1px solid #eef1f4}
tr.best td{background:#E6F2F1;font-weight:bold}small{color:#666}
.pipeline{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0}.step{background:#fff;border:1px solid #d8e0e8;border-radius:30px;padding:6px 14px;font-size:.88rem}
.step b{color:var(--teal)}code{background:#eef2f6;padding:2px 6px;border-radius:5px;font-size:.9em}
footer{text-align:center;color:#777;font-size:.82rem;padding:30px}
.missing{padding:30px;text-align:center;color:#a00;background:#fff4f4;border-radius:8px}
"""


def build():
    h = pd.read_csv(COURSE / "headline.csv", index_col=0)["value"]
    z = pd.read_csv(COURSE / "model_zoo.csv")
    lr = pd.read_csv(RES / "final_test_results.csv").iloc[0]
    eda = pd.read_csv(COURSE / "eda_source_summary.csv")
    pairs = pd.read_csv(COURSE / "eda_pair_probabilities.csv")
    pca = pd.read_csv(COURSE / "pca_components_cv.csv")
    clus = pd.read_csv(COURSE / "clustering_scores.csv")
    knn = pd.read_csv(COURSE / "knn_bias_variance.csv")
    ceil = pd.read_csv(COURSE / "bayes_ceiling_vs_length.csv")
    shuffle = pd.read_csv(RES / "shuffle_control_summary.csv").set_index("Condition")["mean"]

    sel_acc = float(h["selected_test_acc"])
    bayes = float(h["bayes_exact_100bits"])
    ref = float(h["reference_notebook_acc"])
    raw = z[z.features == "raw"].drop(z[z.model == "Majority class"].index)
    compact = z[z.features.isin(["pairs", "odd/even"])]
    best_test = z.loc[z.test_acc.idxmax()]
    best_clu = clus.loc[clus.ARI.idxmax()]
    knn_best = knn.loc[knn.cv_f1.idxmax()]
    need90 = int(round(float(pd.Series(ceil.bits).iloc[(ceil.bayes_accuracy - 0.9).abs().argmin()])))
    pc1 = pca[pca.components == 1].cv_macro_f1.iloc[0]
    pc100 = pca[pca.components == 100].cv_macro_f1.iloc[0]

    cards = "".join([
        card(f"{lr['Test Accuracy']:.1%}", "Original study<br>LR on 100 raw bits"),
        card(f"{sel_acc:.1%}", f"CV-selected model<br>{html.escape(str(h['selected_model']))}", "good"),
        card(f"{bayes:.1%}", "Bayes-optimal ceiling<br>for 100-bit sequences", "lim"),
        card(f"{ref:.1%}", "Reference notebook<br>(Kołcz et al.)", "ref"),
        card("33.3%", "Chance<br>3 balanced sources"),
    ])

    s1, s2, s3 = (pairs.set_index("source").loc[k] for k in (1, 2, 3))
    sections = f"""
<h2>1 · The data, looked at several ways</h2>
<p class="lead">6,000 bitstrings of 100 bits from three labelled sources (2,000 each), split once into
4,800 development and 1,200 test rows. Every figure in this section uses development rows only.</p>
{figure("results/figures/course/eda_bit_raster.png", "The bits as an image",
  "Raw sequences look like noise to the eye, but the per-position rate of ones (top strips) zig-zags "
  "for Sources 1 and 2: even positions are biased towards 1, odd positions are not.", "Ch. 4 visualisation")}
{figure("results/figures/course/eda_distributions.png", "Marginal statistics",
  f"(a) Ones per sequence follow a near-binomial law, but the observed variance "
  f"({eda.var_count.iloc[0]:.1f}, {eda.var_count.iloc[1]:.1f}, {eda.var_count.iloc[2]:.1f}) exceeds the binomial "
  f"value (~24.8) — a first hint of dependence. (b) Odd positions sit at 0.5 for every source; even positions "
  f"separate the sources ({eda.mean_even.iloc[0]:.3f}, {eda.mean_even.iloc[1]:.3f}, {eda.mean_even.iloc[2]:.3f}). "
  "(c) The overall fraction of ones is mostly an even-position statistic.", "Ch. 4 PMF, boxplot, correlation")}
{figure("results/figures/course/eda_structure.png", "Hidden structure: the data are 50 bit-pairs",
  "(a,b) Treating each row as a ±1 signal, as in the modulation-classification notebook: lag-1 "
  "autocorrelation is positive, and the power spectrum spikes at the Nyquist frequency ν = 0.5, the "
  "period-2 odd/even alternation. (c) Reading each row as 50 (odd, even) pairs, the two bits of a pair "
  f"are correlated ({s1.within_pair_corr:.2f}, {s2.within_pair_corr:.2f}, {s3.within_pair_corr:.2f} "
  "for Sources 1–3; bars vs. black ticks), which matches the file name <code>AI_2qubits_training_data</code>. "
  "(d) In the odd/even plane Source 3 separates vertically while Sources 1 and 2 overlap.",
  "Ch. 4, Ch. 12 features")}

<h2>2 · Unsupervised structure</h2>
{figure("results/figures/course/pca_overview.png", "PCA finds the hidden stream without labels",
  f"The spectrum is almost flat (100 nearly random inputs), but PC1 loads almost only on even positions. "
  f"A classifier on that single component reaches CV macro-F1 {pc1:.3f}, versus {pc100:.3f} with all 100.",
  "Ch. 10 PCA")}
{figure("results/figures/course/clustering.png", "Can the sources be discovered without labels?",
  f"Only weakly: the best agreement is {best_clu.algorithm} on {best_clu.representation.lower()} "
  f"(ARI {best_clu.ARI:.3f}, NMI {best_clu.NMI:.3f}). The sources overlap too much to form separate clusters, "
  "so supervision is needed.", "Ch. 11 K-means, GMM, Ward")}

<h2>3 · Supervised models from the course</h2>
{figure("results/figures/course/model_tuning.png", "Tuning and regularisation",
  f"(a,b) Strong L1 regularisation keeps even positions first. (c) The RBF-SVM grid is flat near its "
  f"optimum. (d) k-NN shows the classic bias–variance curve: k = 1 memorises the training set; the best "
  f"validation score is at k = {int(knn_best.k)}.", "Ch. 8, Ch. 12")}
{figure("results/figures/course/decision_regions.png", "Decision regions in the odd/even plane",
  "Two features are enough to draw every model's decision rule. Linear, quadratic (Gaussian Bayes), "
  "nearest-neighbour and kernel boundaries all carve the plane the same way: Source 3 below, Sources 1 and 2 "
  "split along a diagonal.", "Ch. 9, Ch. 12")}
{figure("results/figures/course/model_comparison.png", "Fifteen models, one protocol",
  f"Each model is tuned on development folds, re-scored with 5×3 repeated CV (new folds and seeds each "
  f"repeat), then tested once. Compact 2–4 feature models beat every 100-input model in CV "
  f"(best raw-bit CV F1 {raw.cv_f1_mean.max():.3f} vs. compact {compact.cv_f1_mean.max():.3f}). "
  f"Bigger models (forest, boosting, MLP, k-NN) do worse, not better.", "Ch. 7–14")}
<p class="lead"><b>Selection rule.</b> The model with the highest repeated-CV score is selected before
looking at test scores: <b>{html.escape(str(h['selected_model']))}</b>, {sel_acc:.1%} test accuracy
(bootstrap 95% CI {float(h['selected_test_acc_lo']):.1%}–{float(h['selected_test_acc_hi']):.1%}, jackknife SE
{float(h['selected_test_acc_jackknife_se']):.3f}). The highest raw test score, {best_test.test_acc:.1%}
({html.escape(best_test.model)} on {best_test.features}), is reported but not used for selection.</p>
{zoo_table(z)}

<h2>4 · How good can any model be?</h2>
{figure("results/figures/course/bayes_ceiling.png", "The Bayes-optimal ceiling",
  f"If each row is 50 independent pairs drawn from a source-specific distribution, the best possible "
  f"accuracy (Bayes decision rule, computed exactly) is {bayes:.1%}. Monte Carlo replicates on synthetic data "
  f"of the same size spread from {float(h['bayes_mc_lo']):.1%} to {float(h['bayes_mc_hi']):.1%}, which "
  f"includes the reference paper's {ref:.1%}. The limit comes from the data, not the model: reaching 90% would "
  f"need about {need90:,} bits per sequence.", "Ch. 9 Bayes, Ch. 14 Monte Carlo")}

<h2>5 · Original study figures</h2>
<div class="grid2">
{figure("results/figures/feature_ablation.png", "Representation ablation",
  "Raw bits beat the 3- and 8-feature summaries for LR, RF and MLP.")}
{figure("results/figures/final_confusion_matrix.png", "Held-out confusion matrix (raw-bit LR)",
  "Source 3 is easiest; Source 1 is often confused with Source 2.")}
</div>
{figure("paper/figures/fit_diagnostics.png", "Overfitting diagnostics",
  "RF and MLP open a large train–validation gap; LR has the smallest gap. Running the MLP longer lowers "
  "training loss and raises validation loss.", "Ch. 8, Ch. 13")}
<p class="lead">Position-shuffle control (CV macro-F1, raw-bit LR): original order {shuffle['Original order']:.3f};
shuffling odd among odd and even among even {shuffle['Parity-kept shuffle']:.3f}; shuffling within each row
{shuffle['Within-row shuffle']:.3f}. The signal is in where the bits are, and mostly in their parity.</p>
"""

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RNG source classification — results</title><style>{CSS}</style></head><body>
<header><h1>Which machine made these random bits?</h1>
<p>Three sources, 6,000 sequences of 100 bits. Statistics, PCA, clustering and fifteen classifiers from
CPE 486/586 show what is learnable — and why no model can do much better than about {bayes:.0%}.</p>
<div class="bits">0100111111110000000000101110100011011011110000110101001001111101000110011111011100111010001111110010 · 0110011011110001111110001000001110011110011100110100001100011101100100001101111111010000000110001101</div>
</header><main>
<div class="cards">{cards}</div>
<div class="pipeline"><span class="step"><b>1</b> audit &amp; split</span><span class="step"><b>2</b> explore</span>
<span class="step"><b>3</b> PCA &amp; clustering</span><span class="step"><b>4</b> tune on dev folds</span>
<span class="step"><b>5</b> repeated CV</span><span class="step"><b>6</b> one test evaluation</span>
<span class="step"><b>7</b> bootstrap / jackknife</span><span class="step"><b>8</b> Bayes ceiling</span></div>
{sections}
</main><footer>Generated {datetime.now():%Y-%m-%d %H:%M} by <code>run_project.py</code> ·
every number on this page is read from <code>results/</code></footer></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(build())
