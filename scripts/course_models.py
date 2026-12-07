"""Supervised methods from the course, compared on equal footing.

  Ch. 8  overfitting & regularisation   L1/L2 logistic-regression paths, k-NN bias-variance
  Ch. 9  logistic regression & Bayes    LR, Bernoulli/multinomial naive Bayes, LDA/QDA,
                                        exact Bayes-optimal accuracy for a fitted pair model
  Ch. 12 support vector machines        linear/RBF SVM, C-gamma grid search, decision regions
  Ch. 13 neural networks                MLP
  Ch. 14 bootstrap, jackknife, Monte Carlo
                                        repeated-CV intervals, test-set bootstrap and jackknife,
                                        Monte Carlo check of the Bayes ceiling on synthetic data

Protocol
  * Hyperparameters are chosen with 3-fold CV on the 4,800 development rows only.
  * Each tuned model is then re-run with 5 x 3 repeated stratified CV (new shuffles and new
    model seeds per repeat) to put a 95% interval on its development score.
  * Finally every model is refit on all development rows and scored once on the 1,200 test
    rows, with percentile-bootstrap and jackknife uncertainty.

Outputs: results/course/*.csv, results/figures/course/*.png, paper/figures/*.pdf
"""

import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.special import gammaln
from scipy.stats import t as student_t
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score, cross_validate)
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from course_common import (COLORS, GREY, NAVY, RESULTS, SEED, SOURCES, load, odd_even,
                           pair_counts, save, set_style, signal_features, titled)

REFERENCE_ACC = 0.5867      # saved accuracy of the public reference notebook
ORIGINAL_LR_ACC = 0.5617    # this project's original held-out LR result
FOLDS = StratifiedKFold(3, shuffle=True, random_state=SEED)


def scaled(model):
    return make_pipeline(StandardScaler(), model)


def has_param(model, name):
    return name in model.get_params()


# ----------------------------------------------------------------------------
# 1. Candidate models: (name, feature set, estimator, small grid, course chapter)
# ----------------------------------------------------------------------------
def candidates():
    lr = lambda **kw: scaled(LogisticRegression(max_iter=3000, **kw))
    return [
        ("Majority class", "raw", DummyClassifier(strategy="most_frequent"), {}, "baseline"),
        ("Logistic regression (L2)", "raw", lr(), {"logisticregression__C": [0.01, 0.1, 1]}, "Ch. 9"),
        ("Logistic regression (L1)", "raw", lr(l1_ratio=1.0, solver="saga"),
         {"logisticregression__C": [0.01, 0.03, 0.1, 1]}, "Ch. 8"),
        ("Bernoulli naive Bayes", "raw", BernoulliNB(), {"alpha": [0.1, 1, 10]}, "Ch. 9"),
        ("LDA", "raw", LinearDiscriminantAnalysis(), {}, "Ch. 9/10"),
        ("k-NN", "raw", scaled(KNeighborsClassifier()),
         {"kneighborsclassifier__n_neighbors": [25, 75, 151]}, "Ch. 7"),
        ("SVM (RBF kernel)", "raw", scaled(SVC(random_state=SEED)),
         {"svc__C": [0.3, 1, 3], "svc__gamma": [0.001, 0.003, 0.01]}, "Ch. 12"),
        ("Random forest", "raw", RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                        random_state=SEED, n_jobs=-1),
         {"max_depth": [8, 16]}, "trees"),
        ("Gradient boosting", "raw", HistGradientBoostingClassifier(random_state=SEED),
         {"learning_rate": [0.03, 0.1], "max_depth": [3, None]}, "trees"),
        ("MLP (64)", "raw", scaled(MLPClassifier((64,), max_iter=300, early_stopping=True,
                                                 random_state=SEED)),
         {"mlpclassifier__alpha": [1e-4, 1e-2, 1]}, "Ch. 13"),
        ("LR on signal features", "signal", lr(), {"logisticregression__C": [0.1, 1]}, "Ch. 12"),
        ("QDA", "odd/even", QuadraticDiscriminantAnalysis(), {}, "Ch. 9"),
        ("SVM (RBF kernel)", "odd/even", scaled(SVC(random_state=SEED)),
         {"svc__C": [0.1, 1, 10], "svc__gamma": [0.1, 1]}, "Ch. 12"),
        ("Logistic regression", "pairs", lr(), {"logisticregression__C": [0.1, 1, 10]}, "Ch. 9"),
        ("Multinomial naive Bayes", "pairs", MultinomialNB(), {"alpha": [0.1, 1, 10]}, "Ch. 9"),
    ]


def feature_sets(X):
    return {
        "raw": X.astype(float),
        "pairs": pair_counts(X).astype(float),
        "odd/even": odd_even(X),
        "signal": signal_features(X),
    }


FEATURE_LABEL = {"raw": "raw bits (100)", "pairs": "pair counts (4)",
                 "odd/even": "odd/even (2)", "signal": "signal (14)"}


# ----------------------------------------------------------------------------
# 2. Tuning figure: regularisation, kernel grid, bias-variance
# ----------------------------------------------------------------------------
def tuning_figure(Xr, y):
    Cs = np.logspace(-3, 1, 9)
    rows = []
    for pen in ("l2", "l1"):
        for C in Cs:
            kw = {"l1_ratio": 1.0, "solver": "saga"} if pen == "l1" else {}
            m = scaled(LogisticRegression(C=C, max_iter=4000, **kw))
            s = cross_val_score(m, Xr, y, cv=FOLDS, scoring="f1_macro", n_jobs=-1)
            coef = clone(m).fit(Xr, y)[-1].coef_
            nz = np.abs(coef).max(0) > 1e-8
            rows.append({"penalty": pen, "C": C, "cv_f1": s.mean(), "sd": s.std(ddof=1),
                         "nonzero_odd": int(nz[0::2].sum()), "nonzero_even": int(nz[1::2].sum())})
    path = pd.DataFrame(rows)

    grid = GridSearchCV(scaled(SVC()), {"svc__C": [0.1, 0.3, 1, 3, 10],
                                        "svc__gamma": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]},
                        cv=FOLDS, scoring="f1_macro", n_jobs=-1).fit(Xr, y)
    svm = pd.DataFrame(grid.cv_results_)[["param_svc__C", "param_svc__gamma", "mean_test_score"]]

    ks = [1, 3, 5, 11, 25, 51, 75, 101, 151, 251, 401]
    kn = []
    for k in ks:
        r = cross_validate(scaled(KNeighborsClassifier(k)), Xr, y, cv=FOLDS, scoring="f1_macro",
                           return_train_score=True, n_jobs=-1)
        kn.append({"k": k, "train_f1": r["train_score"].mean(), "cv_f1": r["test_score"].mean()})
    knn = pd.DataFrame(kn)

    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.25),
                             gridspec_kw={"wspace": 0.55, "width_ratios": (1, 1, 1.15, 1)})
    axes = np.array([[axes[0], axes[1]], [axes[2], axes[3]]])
    ax = axes[0, 0]
    for pen, c, mk in (("l2", NAVY, "o"), ("l1", "crimson", "s")):
        d = path[path.penalty == pen]
        ax.errorbar(d.C, d.cv_f1, yerr=d.sd, fmt=mk + "-", ms=3.5, lw=1, capsize=2, color=c,
                    label=f"{pen.upper()} penalty")
    ax.set_xscale("log")
    ax.axhline(1 / 3, color=GREY, ls=":", lw=0.8)
    ax.set_xlabel(r"$C = 1/\lambda$")
    ax.set_ylabel("CV macro-F1")
    ax.legend(loc="lower right", fontsize=6)
    titled(ax, "a", "LR regularisation")

    ax = axes[0, 1]
    d = path[path.penalty == "l1"]
    ax.bar(np.arange(len(d)), d.nonzero_even, color=NAVY, label="even positions")
    ax.bar(np.arange(len(d)), d.nonzero_odd, bottom=d.nonzero_even, color="#B8C7D9",
           label="odd positions")
    ax.set_xticks(np.arange(len(d))[::4])
    ax.set_xticklabels([f"$10^{{{int(round(np.log10(c)))}}}$" for c in d.C][::4], fontsize=7)
    ax.set_xlabel(r"$C$ (L1 penalty)")
    ax.set_ylabel("non-zero inputs")
    ax.legend(loc="upper left", fontsize=5.8, handlelength=1)
    ax.set_ylim(0, 130)
    titled(ax, "b", "L1 selection")

    ax = axes[1, 0]
    piv = svm.pivot(index="param_svc__C", columns="param_svc__gamma", values="mean_test_score")
    im = ax.imshow(piv.to_numpy(), cmap="viridis", origin="lower", aspect="auto")
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([f"{g:g}".replace("0.", ".") for g in piv.columns], fontsize=6,
                       rotation=45)
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([f"{c:g}" for c in piv.index], fontsize=7)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            ax.text(j, i, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=5.6,
                    color="black" if v > piv.to_numpy().mean() else "white")
    ax.set_xlabel(r"RBF $\gamma$")
    ax.set_ylabel(r"SVM $C$")
    titled(ax, "c", "SVM grid")

    ax = axes[1, 1]
    ax.plot(knn.k, knn.train_f1, "o-", ms=3.5, lw=1, color="crimson", label="training")
    ax.plot(knn.k, knn.cv_f1, "s-", ms=3.5, lw=1, color=NAVY, label="validation")
    best = knn.loc[knn.cv_f1.idxmax()]
    ax.axvline(best.k, color=GREY, ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"neighbours $k$")
    ax.set_ylabel("macro-F1")
    ax.legend(loc="upper right", fontsize=6)
    ax.text(best.k * 0.9, 0.62, f"best\n$k$={int(best.k)}", fontsize=6.5, color=GREY, ha="right")
    titled(ax, "d", "$k$-NN bias-variance")
    save(fig, "model_tuning")
    return path, svm, knn


# ----------------------------------------------------------------------------
# 3. Decision regions in the odd/even plane (Ch. 12 style)
# ----------------------------------------------------------------------------
def decision_regions(Z, y):
    models = [
        ("Logistic reg.", scaled(LogisticRegression(max_iter=2000))),
        ("QDA", QuadraticDiscriminantAnalysis()),
        ("k-NN, $k=75$", scaled(KNeighborsClassifier(75))),
        ("SVM, RBF kernel", scaled(SVC(C=1, gamma=1))),
    ]
    g0, g1 = np.meshgrid(np.linspace(0.25, 0.8, 300), np.linspace(0.15, 0.9, 300))
    grid = np.c_[g0.ravel(), g1.ravel()]
    cmap = ListedColormap([COLORS[k] for k in SOURCES])
    rng = np.random.default_rng(5)
    idx = rng.permutation(len(Z))[:900]
    jit = rng.uniform(-0.009, 0.009, (len(idx), 2))
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1), sharey=True, gridspec_kw={"wspace": 0.08})
    rows = []
    for ax, (name, m), letter in zip(axes, models, "abcd"):
        cvs = cross_val_score(m, Z, y, cv=FOLDS, scoring="f1_macro")
        m.fit(Z, y)
        pred = m.predict(grid).reshape(g0.shape)
        ax.contourf(g0, g1, pred, levels=[0.5, 1.5, 2.5, 3.5], cmap=cmap, alpha=0.22)
        ax.contour(g0, g1, pred, levels=[1.5, 2.5], colors="black", linewidths=0.6)
        for k in SOURCES:
            sel = y[idx] == k
            ax.scatter(*(Z[idx][sel] + jit[sel]).T, s=2, lw=0, alpha=0.6, color=COLORS[k])
        ax.set_xlim(0.25, 0.8)
        ax.set_ylim(0.15, 0.9)
        ax.set_xlabel(r"$f_{odd}$")
        ax.set_title(f"({letter}) {name}", fontsize=8)
        ax.text(0.97, 0.03, f"CV F1 {cvs.mean():.3f}", transform=ax.transAxes, ha="right",
                fontsize=6.8, bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 1})
        rows.append({"model": name, "cv_macro_f1": cvs.mean()})
    axes[0].set_ylabel(r"$f_{even}$")
    save(fig, "decision_regions")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 4. Model zoo: tune -> repeated CV -> single test evaluation
# ----------------------------------------------------------------------------
def bootstrap_ci(y_true, y_pred, metric, B=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        stats[b] = metric(y_true[i], y_pred[i])
    return np.percentile(stats, [2.5, 97.5])


def jackknife_se_accuracy(y_true, y_pred):
    """Leave-one-out jackknife standard error of accuracy (closed form)."""
    c = (y_true == y_pred).astype(float)
    n = len(c)
    loo = (c.sum() - c) / (n - 1)
    return np.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum())


def macro_f1(a, b):
    return f1_score(a, b, average="macro")


def model_zoo(F_tr, y_tr, F_te, y_te):
    rows, preds = [], {}
    rcv = RepeatedStratifiedKFold(n_splits=3, n_repeats=5, random_state=SEED)
    for name, fs, est, grid, chapter in candidates():
        t0 = time.time()
        Xtr, Xte = F_tr[fs], F_te[fs]
        if grid:
            gs = GridSearchCV(est, grid, cv=FOLDS, scoring="f1_macro", n_jobs=-1).fit(Xtr, y_tr)
            best, params = gs.best_estimator_, gs.best_params_
        else:
            best, params = clone(est), {}
        # Repeated CV: new fold shuffles each repeat and new model seeds each repeat.
        scores = []
        for r, (a, b) in enumerate(rcv.split(Xtr, y_tr)):
            m = clone(best)
            seeds = {k: SEED + r // 3 for k in m.get_params() if k.endswith("random_state")}
            m.set_params(**seeds)
            m.fit(Xtr[a], y_tr[a])
            scores.append(f1_score(y_tr[b], m.predict(Xtr[b]), average="macro"))
        rep_means = np.array(scores).reshape(5, 3).mean(1)
        half = student_t.ppf(0.975, 4) * rep_means.std(ddof=1) / np.sqrt(5)
        final = clone(best).fit(Xtr, y_tr)
        p = final.predict(Xte)
        acc, f1 = accuracy_score(y_te, p), macro_f1(y_te, p)
        acc_ci = bootstrap_ci(y_te, p, accuracy_score)
        f1_ci = bootstrap_ci(y_te, p, macro_f1)
        key = f"{name} [{fs}]"
        preds[key] = p
        rows.append({
            "model": name, "features": fs, "chapter": chapter,
            "params": "; ".join(f"{k.split('__')[-1]}={v}" for k, v in params.items()) or "-",
            "cv_f1_mean": rep_means.mean(), "cv_f1_lo": rep_means.mean() - half,
            "cv_f1_hi": rep_means.mean() + half,
            "test_acc": acc, "test_acc_lo": acc_ci[0], "test_acc_hi": acc_ci[1],
            "test_acc_jackknife_se": jackknife_se_accuracy(y_te, p),
            "test_f1": f1, "test_f1_lo": f1_ci[0], "test_f1_hi": f1_ci[1],
            "seconds": time.time() - t0,
        })
        print(f"  {key:45s} CV F1 {rep_means.mean():.4f} ± {half:.4f} | "
              f"test acc {acc:.4f}  F1 {f1:.4f}  ({time.time() - t0:.1f}s)", flush=True)
    return pd.DataFrame(rows), preds


def paired_bootstrap(y, pa, pb, B=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    d_acc, d_f1 = np.empty(B), np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        d_acc[b] = accuracy_score(y[i], pa[i]) - accuracy_score(y[i], pb[i])
        d_f1[b] = macro_f1(y[i], pa[i]) - macro_f1(y[i], pb[i])
    return {
        "delta_acc": accuracy_score(y, pa) - accuracy_score(y, pb),
        "delta_acc_lo": np.percentile(d_acc, 2.5), "delta_acc_hi": np.percentile(d_acc, 97.5),
        "delta_f1": macro_f1(y, pa) - macro_f1(y, pb),
        "delta_f1_lo": np.percentile(d_f1, 2.5), "delta_f1_hi": np.percentile(d_f1, 97.5),
    }


# ----------------------------------------------------------------------------
# 5. Bayes-optimal ceiling under an i.i.d. pair model (+ Monte Carlo check)
# ----------------------------------------------------------------------------
def compositions(n, parts=4):
    """All non-negative integer vectors of length `parts` summing to n."""
    out = []
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for c in range(n + 1 - a - b):
                out.append((a, b, c, n - a - b - c))
    return np.array(out)


def bayes_accuracy_exact(P, n):
    """P: (3, 4) pair probabilities per source, equal priors. Exact for small n."""
    V = compositions(n)
    logc = gammaln(n + 1) - gammaln(V + 1).sum(1)
    logp = logc[:, None] + V @ np.log(P).T
    return np.exp(logp).max(1).sum() / P.shape[0]


def bayes_accuracy_mc(P, n, draws=20000, seed=SEED):
    rng = np.random.default_rng(seed)
    correct = 0
    for k in range(3):
        V = rng.multinomial(n, P[k], size=draws)
        correct += (np.argmax(V @ np.log(P).T, 1) == k).sum()
    return correct / (3 * draws)


def simulate(P, n_per_class, rng):
    """Synthetic 100-bit sequences from the fitted pair model (Ch. 4 data generation)."""
    X, y = [], []
    for k in range(3):
        codes = rng.choice(4, size=(n_per_class, 50), p=P[k])
        bits = np.stack([codes // 2, codes % 2], axis=2).reshape(n_per_class, 100)
        X.append(bits)
        y.append(np.full(n_per_class, k + 1))
    return np.vstack(X).astype(np.uint8), np.concatenate(y)


def bayes_ceiling(X_tr, y_tr, zoo):
    C = pair_counts(X_tr)
    P = np.vstack([C[y_tr == k].sum(0) / C[y_tr == k].sum() for k in SOURCES])
    exact50 = bayes_accuracy_exact(P, 50)

    # Monte Carlo: train MNB on synthetic data of the real size, test on synthetic data.
    rng = np.random.default_rng(SEED)
    mc = []
    for _ in range(200):
        Xa, ya = simulate(P, 1600, rng)
        Xb, yb = simulate(P, 400, rng)
        m = MultinomialNB().fit(pair_counts(Xa), ya)
        mc.append(accuracy_score(yb, m.predict(pair_counts(Xb))))
    mc = np.array(mc)

    lengths = np.array([5, 10, 25, 50, 100, 200, 400, 800, 1600])
    curve = [bayes_accuracy_exact(P, n) if n <= 100 else bayes_accuracy_mc(P, n) for n in lengths]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"wspace": 0.3})
    ax = axes[0]
    ax.hist(mc, bins=np.arange(0.52, 0.64, 0.005), color="#B8C7D9", edgecolor="white",
            label="Monte Carlo: synthetic data\n(200 train/test replicates)")
    ax.axvline(exact50, color="black", lw=1.4, label=f"exact Bayes optimum {exact50:.3f}")
    ax.axvline(REFERENCE_ACC, color="crimson", ls="--", lw=1, label=f"reference paper {REFERENCE_ACC:.3f}")
    best = zoo.sort_values("cv_f1_mean", ascending=False).iloc[0]
    ax.axvline(best.test_acc, color=COLORS[3], ls="-.", lw=1.2,
               label=f"{best.model} (real test) {best.test_acc:.3f}")
    ax.axvline(ORIGINAL_LR_ACC, color=COLORS[2], ls=":", lw=1.2,
               label=f"original LR (real test) {ORIGINAL_LR_ACC:.3f}")
    ax.set_xlabel("test accuracy (1,200 sequences)")
    ax.set_ylabel("replicates")
    ax.legend(fontsize=6, loc="upper left", frameon=True, framealpha=0.9, edgecolor="none")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.9)
    titled(ax, "a", "How good can any classifier be?")

    ax = axes[1]
    bits = 2 * lengths
    ax.plot(bits, curve, "o-", color=NAVY, ms=4, lw=1.1)
    ax.axvline(100, color=GREY, ls="--", lw=0.8)
    ax.text(110, 0.42, "this dataset\n(100 bits)", fontsize=7, color=GREY)
    for target in (0.8, 0.9):
        n_need = np.interp(target, curve, bits)
        ax.axhline(target, color=GREY, ls=":", lw=0.6)
        ax.text(12, target + 0.01, f"{int(target * 100)}% needs ~{int(round(n_need, -1))} bits",
                fontsize=6.8, color=GREY)
    ax.axhline(1 / 3, color=GREY, ls=":", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("bits observed per sequence")
    ax.set_ylabel("Bayes-optimal accuracy")
    ax.set_ylim(0.3, 1.02)
    titled(ax, "b", "Accuracy ceiling vs. sequence length")
    save(fig, "bayes_ceiling")

    pd.DataFrame({"bits": bits, "pairs": lengths, "bayes_accuracy": curve}).to_csv(
        RESULTS / "bayes_ceiling_vs_length.csv", index=False)
    return {"pair_probabilities": P, "exact_bayes_accuracy_100bits": exact50,
            "mc_mean": mc.mean(), "mc_lo": np.percentile(mc, 2.5), "mc_hi": np.percentile(mc, 97.5)}


# ----------------------------------------------------------------------------
# 6. Comparison figure
# ----------------------------------------------------------------------------
def comparison_figure(zoo, ceiling):
    z = zoo[zoo.model != "Majority class"].sort_values("cv_f1_mean").reset_index(drop=True)
    labels = [f"{m}  [{FEATURE_LABEL[f]}]" for m, f in zip(z.model, z.features)]
    best_i = z.cv_f1_mean.idxmax()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True, gridspec_kw={"wspace": 0.06})
    yy = np.arange(len(z))
    for ax, (col, lo, hi, title, letter) in zip(axes, [
            ("cv_f1_mean", "cv_f1_lo", "cv_f1_hi", "Development: 5x3 repeated CV", "a"),
            ("test_acc", "test_acc_lo", "test_acc_hi", "Held-out test, bootstrap 95% CI", "b")]):
        for i in range(len(z)):
            c = COLORS[3] if i == best_i else NAVY
            ax.errorbar(z[col][i], yy[i], xerr=[[z[col][i] - z[lo][i]], [z[hi][i] - z[col][i]]],
                        fmt="o", ms=4, color=c, ecolor=c, elinewidth=1.1, capsize=2)
        ax.set_title(f"({letter}) {title}", fontsize=8.5)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_yticks(yy)
    axes[0].set_yticklabels(labels, fontsize=7)
    axes[0].set_xlabel("macro-F1")
    ax = axes[1]
    ax.axvspan(ceiling["mc_lo"], ceiling["mc_hi"], color="#B8C7D9", alpha=0.45, lw=0,
               label="Bayes-optimal range (MC 95%)")
    ax.axvline(ceiling["exact_bayes_accuracy_100bits"], color="black", lw=1,
               label="exact Bayes optimum")
    ax.axvline(REFERENCE_ACC, color="crimson", ls="--", lw=1, label="reference notebook")
    ax.set_xlabel("accuracy")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7,
               bbox_to_anchor=(0.62, -0.06))
    save(fig, "model_comparison")


def main():
    set_style()
    RESULTS.mkdir(parents=True, exist_ok=True)
    X, y, tr, te = load()
    F = feature_sets(X)
    F_tr = {k: v[tr] for k, v in F.items()}
    F_te = {k: v[te] for k, v in F.items()}
    y_tr, y_te = y[tr], y[te]

    print("[1/5] Regularisation paths, SVM grid, k-NN bias-variance", flush=True)
    path, svm, knn = tuning_figure(F_tr["raw"], y_tr)
    path.to_csv(RESULTS / "lr_regularisation_path.csv", index=False)
    svm.to_csv(RESULTS / "svm_grid.csv", index=False)
    knn.to_csv(RESULTS / "knn_bias_variance.csv", index=False)

    print("[2/5] Decision regions in the odd/even plane", flush=True)
    decision_regions(F_tr["odd/even"], y_tr).to_csv(RESULTS / "decision_regions_cv.csv", index=False)

    print("[3/5] Model zoo: tune, 5x3 repeated CV, one test evaluation", flush=True)
    zoo, preds = model_zoo(F_tr, y_tr, F_te, y_te)
    zoo.to_csv(RESULTS / "model_zoo.csv", index=False)

    print("[4/5] Bayes-optimal ceiling and Monte Carlo check", flush=True)
    ceiling = bayes_ceiling(X[tr], y_tr, zoo)

    best = zoo[zoo.model != "Majority class"].sort_values("cv_f1_mean").iloc[-1]
    best_key = f"{best.model} [{best.features}]"
    lr_key = "Logistic regression (L2) [raw]"
    paired = paired_bootstrap(y_te, preds[best_key], preds[lr_key])
    summary = {
        "selected_model": best_key, "selected_params": best.params,
        "selected_cv_f1": best.cv_f1_mean, "selected_test_acc": best.test_acc,
        "selected_test_acc_lo": best.test_acc_lo, "selected_test_acc_hi": best.test_acc_hi,
        "selected_test_f1": best.test_f1, "selected_test_f1_lo": best.test_f1_lo,
        "selected_test_f1_hi": best.test_f1_hi,
        "selected_test_acc_jackknife_se": best.test_acc_jackknife_se,
        **{f"vs_raw_lr_{k}": v for k, v in paired.items()},
        "bayes_exact_100bits": ceiling["exact_bayes_accuracy_100bits"],
        "bayes_mc_mean": ceiling["mc_mean"], "bayes_mc_lo": ceiling["mc_lo"],
        "bayes_mc_hi": ceiling["mc_hi"], "reference_notebook_acc": REFERENCE_ACC,
    }
    pd.Series(summary).to_csv(RESULTS / "headline.csv", header=["value"])
    pd.DataFrame({"row_index": te, "y_true": y_te,
                  **{k: v for k, v in preds.items()}}).to_csv(RESULTS / "zoo_test_predictions.csv",
                                                             index=False)

    print("[5/5] Comparison figure", flush=True)
    comparison_figure(zoo, ceiling)
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
