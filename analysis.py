#!/usr/bin/env python3
"""
Post-hoc analysis of the TDC ML pipeline outputs. Operates on the saved CSVs
(no re-training) and produces bootstrap confidence intervals, an uncertainty-
calibration check, a soft- vs hard-ADMET comparison, a triage operating curve,
and publication figures.

Inputs (whichever exist):
  cadt_decisions_DAVIS_<split>.csv   (cols: Drug,Target,Y,mu,sigma,drug_tanimoto,
                                       prot_cosine,in_domain,reject,dock,
                                       herg_prob,sol_logS,dev_liability)
  predictions_DAVIS_deepdta.csv      (cols: y_true,y_pred)

Outputs: figs/*.png and analysis_summary.md
"""
import os
import glob

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.RandomState(0)
FIG = "figures"
os.makedirs(FIG, exist_ok=True)
ACTIVE_THR = 7.0
OUT = []          # markdown lines


def log(s=""):
    print(s)
    OUT.append(s)


def ci_metric(y, p):
    """Standard DTA concordance index (Pahikkala/Gonen-Heller; used by
    DeepDTA/GraphDTA/SAG-DTA): fraction of differently-labelled pairs whose
    predictions are correctly ordered, prediction ties scoring 0.5."""
    y = np.asarray(y, float); p = np.asarray(p, float); n = len(y)
    num = den = 0.0
    for s in range(0, n, 512):
        yi = y[s:s + 512][:, None]; pi = p[s:s + 512][:, None]
        g = yi > y[None, :]; den += g.sum()
        num += (((pi > p[None, :]) * 1.0 + (pi == p[None, :]) * 0.5) * g).sum()
    return float(num / den) if den else 0.0


def bootstrap(y, p, fn, reps=1000):
    n = len(y)
    vals = np.empty(reps)
    for i in range(reps):
        idx = RNG.randint(0, n, n)
        vals[i] = fn(y[idx], p[idx])
    return float(fn(y, p)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# --------------------------------------------------------------------------- #
def load_decisions():
    d = {}
    for f in glob.glob("cadt_decisions_DAVIS_*.csv"):
        split = f.replace("cadt_decisions_DAVIS_", "").replace(".csv", "")
        d[split] = pd.read_csv(f)
    return d


def section_bootstrap(dec):
    log("## 1. Bootstrap 95% CIs for affinity metrics (from ensemble mean)\n")
    log("| split | CI [95% CI] | Pearson [95% CI] | RMSE [95% CI] |")
    log("|---|---|---|---|")
    rmse = lambda y, p: float(np.sqrt(np.mean((y - p) ** 2)))
    pear = lambda y, p: pearsonr(y, p)[0]
    for split, df in sorted(dec.items()):
        y, p = df["Y"].to_numpy(float), df["mu"].to_numpy(float)
        c = bootstrap(y, p, ci_metric)
        pe = bootstrap(y, p, pear)
        rm = bootstrap(y, p, rmse)
        log(f"| {split} | {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}] | "
            f"{pe[0]:.3f} [{pe[1]:.3f}, {pe[2]:.3f}] | "
            f"{rm[0]:.3f} [{rm[1]:.3f}, {rm[2]:.3f}] |")
    if os.path.exists("predictions_DAVIS_deepdta.csv"):
        dd = pd.read_csv("predictions_DAVIS_deepdta.csv")
        y, p = dd["y_true"].to_numpy(float), dd["y_pred"].to_numpy(float)
        c = bootstrap(y, p, ci_metric)
        log(f"| deepdta (random) | {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}] | – | – |")
    log("")


def section_calibration(dec):
    log("## 2. Uncertainty calibration (does ensemble sigma predict error?)\n")
    fig, axes = plt.subplots(1, len(dec), figsize=(5 * len(dec), 4), squeeze=False)
    log("| split | Spearman(sigma, |error|) | mean |err| low-sigma decile | high-sigma decile |")
    log("|---|---|---|---|")
    for ax, (split, df) in zip(axes[0], sorted(dec.items())):
        err = np.abs(df["mu"] - df["Y"]).to_numpy()
        sig = df["sigma"].to_numpy()
        rho = spearmanr(sig, err)[0]
        order = np.argsort(sig)
        lo = err[order[:len(err) // 10]].mean()
        hi = err[order[-len(err) // 10:]].mean()
        # reliability: bin by sigma decile
        q = pd.qcut(sig, 10, labels=False, duplicates="drop")
        bins = pd.DataFrame({"q": q, "err": err, "sig": sig}).groupby("q").mean()
        ax.plot(bins["sig"], bins["err"], "o-", color="#2b8cbe")
        ax.set_xlabel("ensemble sigma (bin mean)")
        ax.set_ylabel("mean |prediction error|")
        ax.set_title(f"{split}  (rho={rho:.2f})")
        log(f"| {split} | {rho:.3f} | {lo:.3f} | {hi:.3f} |")
    fig.tight_layout(); fig.savefig(f"{FIG}/calibration.png", dpi=150); plt.close(fig)
    log(f"\nFigure: {FIG}/calibration.png\n")


def _select_metrics(df, mask, actives, n_total, n_act):
    hit = (actives & mask).sum() / max(mask.sum(), 1)
    return dict(n=int(mask.sum()),
                recall=(actives & mask).sum() / max(n_act, 1),
                hit=hit, ef=hit / (n_act / n_total) if n_act else np.nan)


def section_soft_admet(dec):
    log("## 3. Soft- vs hard-ADMET at a fixed docking budget\n")
    log("Among affinity-gate survivors, pick the SAME number of compounds three ways: "
        "(a) hard ADMET filter, (b) rank by affinity only, (c) soft score "
        "mu - lambda*penalty, penalty = hERG prob + solubility deficit.\n")
    log("| split | budget | strategy | active recall | hit rate | EF |")
    log("|---|---|---|---|---|---|")
    for split, df in sorted(dec.items()):
        y = df["Y"].to_numpy(float)
        actives = y >= ACTIVE_THR
        n, na = len(y), int(actives.sum())
        surv = df["dock"].to_numpy(bool)                      # affinity-gate survivors
        hard = surv & (~df["dev_liability"].to_numpy(bool))   # hard ADMET
        budget = int(hard.sum())
        if budget == 0:
            continue
        pen = df["herg_prob"].to_numpy(float) + np.clip(-6.0 - df["sol_logS"].to_numpy(float), 0, None)
        soft_score = df["mu"].to_numpy(float) - 0.5 * pen
        # rank survivors only
        surv_idx = np.where(surv)[0]
        def topB(scores):
            m = np.zeros(n, bool)
            take = surv_idx[np.argsort(-scores[surv_idx])[:budget]]
            m[take] = True
            return m
        strategies = {
            "hard ADMET filter": hard,
            "affinity-only top-B": topB(df["mu"].to_numpy(float)),
            "soft score top-B": topB(soft_score),
        }
        for name, mask in strategies.items():
            r = _select_metrics(df, mask, actives, n, na)
            log(f"| {split} | {budget} | {name} | {r['recall']:.3f} | {r['hit']:.3f} | {r['ef']:.2f} |")
    log("")


def section_triage_curve(dec):
    log("## 4. Triage operating curve (active recall vs docking load)\n")
    fig, ax = plt.subplots(figsize=(7, 5.4))
    for split, df in sorted(dec.items()):
        y = df["Y"].to_numpy(float)
        actives = y >= ACTIVE_THR
        na = actives.sum()
        mu, sig = df["mu"].to_numpy(float), df["sigma"].to_numpy(float)
        loads_c, rec_c, loads_r, rec_r = [], [], [], []
        for tau in np.linspace(mu.min(), mu.max(), 60):
            dock = (mu + sig) >= tau               # CADT: keep unless confident-weak
            loads_c.append(dock.mean()); rec_c.append((actives & dock).sum() / na)
            dockr = mu >= tau                       # pure-mu ranking
            loads_r.append(dockr.mean()); rec_r.append((actives & dockr).sum() / na)
        sp = {"random": "random", "cold_split": "cold-target",
              "cold_drug": "cold-drug"}.get(split, split)
        ax.plot(loads_c, rec_c, "-", label=f"{sp}: CADT ($\\mu+\\sigma$)")
        ax.plot(loads_r, rec_r, "--", alpha=0.6, label=f"{sp}: $\\mu$ only")
    ax.plot([0, 1], [0, 1], "k:", lw=0.7, label="random selection")
    ax.set_xlabel("docking load (fraction sent to docking)")
    ax.set_ylabel("active recall (strong binders retained)")
    ax.legend(fontsize=11, loc="lower right", framealpha=0.92); fig.tight_layout()
    fig.savefig(f"{FIG}/triage_operating_curve.png", dpi=150); plt.close(fig)
    log(f"Figure: {FIG}/triage_operating_curve.png\n")


def section_parity_and_error(dec):
    log("## 5. Parity and per-target error\n")
    # parity for random if available else first split
    split = "random" if "random" in dec else sorted(dec)[0]
    df = dec[split]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    hb = ax.hexbin(df["Y"], df["mu"], gridsize=40, cmap="viridis", mincnt=1)
    lim = [min(df["Y"].min(), df["mu"].min()), max(df["Y"].max(), df["mu"].max())]
    ax.plot(lim, lim, "r--", lw=0.8)
    ax.set_xlabel("true p-affinity"); ax.set_ylabel("predicted (ensemble mean)")
    ax.set_title(f"Parity — DAVIS ({split})"); fig.colorbar(hb, label="pairs")
    fig.tight_layout(); fig.savefig(f"{FIG}/parity_{split}.png", dpi=150); plt.close(fig)

    # per-target mean |error| vs number of actives for that target
    err = np.abs(df["mu"] - df["Y"])
    g = pd.DataFrame({"Target": df["Target"], "err": err,
                      "act": (df["Y"] >= ACTIVE_THR).astype(int)}).groupby("Target").agg(
        mean_err=("err", "mean"), n_act=("act", "sum"), n=("err", "size"))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(g["n_act"], g["mean_err"], s=12, alpha=0.5, color="#cb4b16")
    ax.set_xlabel("number of strong binders for target")
    ax.set_ylabel("mean |prediction error| for target")
    ax.set_title(f"Per-target difficulty — DAVIS ({split})")
    fig.tight_layout(); fig.savefig(f"{FIG}/error_by_target_{split}.png", dpi=150); plt.close(fig)
    rho = spearmanr(g["n_act"], g["mean_err"])[0]
    log(f"Parity: {FIG}/parity_{split}.png ; per-target: {FIG}/error_by_target_{split}.png")
    log(f"Spearman(#actives per target, mean|error|) = {rho:.3f} "
        f"(targets with more strong binders tend to be {'harder' if rho>0 else 'easier'}).\n")


def main():
    dec = load_decisions()
    if not dec:
        print("No cadt_decisions_*.csv found — run novel_pipeline.py first.")
        return
    log(f"# Post-hoc analysis — splits: {', '.join(sorted(dec))}\n")
    section_bootstrap(dec)
    section_calibration(dec)
    section_soft_admet(dec)
    section_triage_curve(dec)
    section_parity_and_error(dec)
    with open("analysis_summary.md", "w") as fh:
        fh.write("\n".join(OUT) + "\n")
    print("\n-> analysis_summary.md and figs/*.png written")


if __name__ == "__main__":
    main()
