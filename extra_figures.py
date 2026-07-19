#!/usr/bin/env python3
"""Generate two additional manuscript figures, written directly into the MDPI
figures/ folder:

  fig:dtaperf  -- affinity model: parity (random split) + concordance index across
                  random/cold-target/cold-drug splits with the deep-learning SOTA band.
  fig:admet    -- ADMET panel: per-endpoint AUROC/AUPRC (classification) and
                  Spearman (regression).

All CI values use the standard DTA concordance index (corrected).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GREY, GREEN = "#2b8cbe", "#cb4b16", "#94a3b8", "#2e8b57"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8})


def ci95(v):
    v = np.asarray(v, float)
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


# --------------------------------------------------------------------------- #
# Figure 1 : affinity performance
# --------------------------------------------------------------------------- #
def fig_dta():
    ms = pd.read_csv("multiseed_results.csv")
    rnd = ms[ms.protocol == "random"]["CI"].to_numpy()
    cot = ms[ms.protocol == "cold_target"]["CI"].to_numpy()
    cdr = pd.read_csv("coldrug_multiseed_results.csv")["CI"].to_numpy()   # 5-seed cold-drug
    dec = pd.read_csv("cadt_decisions_DAVIS_random.csv")
    y, mu = dec["Y"].to_numpy(float), dec["mu"].to_numpy(float)

    fig, (axp, axb) = plt.subplots(1, 2, figsize=(9.6, 4.3))

    # (a) parity hexbin on the random split
    hb = axp.hexbin(y, mu, gridsize=40, cmap="Blues", bins="log", mincnt=1)
    lo, hi = 4.8, 10.4
    axp.plot([lo, hi], [lo, hi], "--", color="0.35", lw=1.2, label="$y=x$")
    axp.set_xlim(lo, hi); axp.set_ylim(lo, hi)
    axp.set_xlabel("measured p-affinity ($pK_d$)")
    axp.set_ylabel("predicted p-affinity (ensemble mean)")
    axp.set_title("(a) Prediction parity (random split)")
    axp.legend(loc="upper left", frameon=False)
    cb = fig.colorbar(hb, ax=axp, shrink=0.85); cb.set_label("pairs (log)", fontsize=8)

    # (b) concordance index across splits, with SOTA band
    labels = ["random", "cold-target", "cold-drug"]
    means = [rnd.mean(), cot.mean(), cdr.mean()]
    errs = [ci95(rnd), ci95(cot), ci95(cdr)]
    xpos = np.arange(3)
    axb.axhspan(0.878, 0.903, color=GREEN, alpha=0.12, zorder=0)
    axb.axhline(0.878, color=GREEN, lw=1.0, ls=":", zorder=1)
    axb.text(2.42, 0.8905, "deep-learning\nSOTA band\n(0.88–0.90)", fontsize=7.3,
             color=GREEN, ha="right", va="center")
    bars = axb.bar(xpos, means, yerr=errs, width=0.6, color=[BLUE, BLUE, ORANGE],
                   capsize=5, zorder=2, edgecolor="white")
    for x, m in zip(xpos, means):
        axb.text(x, m - 0.035, f"{m:.3f}", ha="center", va="top", color="white",
                 fontsize=9, fontweight="bold")
    axb.set_xticks(xpos); axb.set_xticklabels(labels)
    axb.set_ylim(0.5, 0.95)
    axb.set_ylabel("concordance index")
    axb.set_title("(b) Ranking accuracy by generalisation regime")
    axb.axhline(0.5, color="0.6", lw=0.8, ls="--", zorder=0)
    axb.text(-0.4, 0.508, "random ranking", fontsize=7, color="0.5", va="bottom")

    fig.tight_layout()
    fig.savefig(f"{OUT}/dta_performance.png", dpi=200); plt.close(fig)
    print(f"wrote {OUT}/dta_performance.png  "
          f"(random {means[0]:.3f}+/-{errs[0]:.3f}, cold-target {means[1]:.3f})")


# --------------------------------------------------------------------------- #
# Figure 2 : ADMET panel
# --------------------------------------------------------------------------- #
def fig_admet():
    d = pd.read_csv("admet_results.csv")
    clf = d[d.task == "clf"].sort_values("AUROC")
    reg = d[d.task == "reg"].sort_values("Spearman")

    fig, (axc, axr) = plt.subplots(1, 2, figsize=(11.0, 5.2),
                                   gridspec_kw={"width_ratios": [1.5, 1.0]})
    ekw = dict(ecolor="0.15", elinewidth=1.3, capsize=4, capthick=1.3)

    # (a) classification endpoints: grouped AUROC / AUPRC with bootstrap 95% CIs.
    # Bars sit at 1.4-unit spacing so the two whiskers per endpoint stay clear of
    # neighbouring groups; each value label is placed just past its upper CI cap.
    yc = np.arange(len(clf)) * 1.4; h = 0.52
    roc_err = np.vstack([clf["AUROC"] - clf["AUROC_lo"], clf["AUROC_hi"] - clf["AUROC"]])
    prc_err = np.vstack([clf["AUPRC"] - clf["AUPRC_lo"], clf["AUPRC_hi"] - clf["AUPRC"]])
    axc.barh(yc + h / 2, clf["AUROC"], height=h, color=BLUE, label="AUROC",
             xerr=roc_err, error_kw=ekw)
    axc.barh(yc - h / 2, clf["AUPRC"], height=h, color="#7bb6d6", label="AUPRC",
             xerr=prc_err, error_kw=ekw)
    for yi, a, hi in zip(yc, clf["AUROC"], clf["AUROC_hi"]):
        axc.text(hi + 0.012, yi + h / 2, f"{a:.2f}", va="center", fontsize=8.5)
    for yi, a, hi in zip(yc, clf["AUPRC"], clf["AUPRC_hi"]):
        axc.text(hi + 0.012, yi - h / 2, f"{a:.2f}", va="center", fontsize=8.5)
    axc.axvline(0.5, color="0.6", lw=0.9, ls="--")
    axc.text(0.5, yc[-1] + 0.9, "chance", rotation=90, fontsize=7.5,
             color="0.5", va="top", ha="right")
    axc.set_yticks(yc); axc.set_yticklabels(clf["label"])
    axc.set_xlim(0, 1.18); axc.set_ylim(-1.0, yc[-1] + 1.0)
    axc.set_xlabel("score")
    axc.set_title("(a) Classification endpoints")
    axc.legend(loc="lower right", frameon=True, framealpha=0.9)

    # (b) regression endpoints: Spearman with bootstrap 95% CIs
    yr = np.arange(len(reg)) * 1.15
    sp_err = np.vstack([reg["Spearman"] - reg["Spearman_lo"], reg["Spearman_hi"] - reg["Spearman"]])
    axr.barh(yr, reg["Spearman"], height=0.6, color=ORANGE, xerr=sp_err, error_kw=ekw)
    for yi, s, hi in zip(yr, reg["Spearman"], reg["Spearman_hi"]):
        axr.text(hi + 0.012, yi, f"{s:.2f}", va="center", fontsize=8.5)
    axr.set_yticks(yr); axr.set_yticklabels(reg["label"])
    axr.set_xlim(0, 1.05); axr.set_ylim(-0.7, yr[-1] + 0.7)
    axr.set_xlabel("Spearman $\\rho$")
    axr.set_title("(b) Regression endpoints")

    fig.tight_layout()
    fig.savefig(f"{OUT}/admet_panel.png", dpi=200); plt.close(fig)
    print(f"wrote {OUT}/admet_panel.png  ({len(clf)} clf + {len(reg)} reg endpoints)")


if __name__ == "__main__":
    fig_dta()
    fig_admet()
