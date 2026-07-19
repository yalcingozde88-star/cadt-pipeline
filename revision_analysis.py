#!/usr/bin/env python3
"""Reviewer-driven analyses:
  C1  CADT ablation at a matched docking budget, with bootstrap 95% CIs, to show
      exactly what each cascade component (sigma, applicability domain, ADMET)
      contributes over ranking by affinity alone.
  C5  Censoring sensitivity: standard CI on all pairs vs uncensored-only pairs,
      comparable-pair fraction, and activity-threshold sweep (pKd 6/7/8).
"""
import numpy as np, pandas as pd

RNG = np.random.RandomState(0)
SPLITS = [("random", "cadt_decisions_DAVIS_random.csv"),
          ("cold-target", "cadt_decisions_DAVIS_cold_split.csv"),
          ("cold-drug", "cadt_decisions_DAVIS_cold_drug.csv")]


def dta_ci(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); n = len(y); num = den = 0.0
    for s in range(0, n, 512):
        yi = y[s:s+512][:, None]; pi = p[s:s+512][:, None]
        g = yi > y[None, :]; den += g.sum()
        num += (((pi > p[None, :])*1.0 + (pi == p[None, :])*0.5)*g).sum()
    return float(num/den) if den else float("nan")


def recall_ef(df, docked_mask, thr):
    A = (df["Y"] >= thr).sum(); N = len(df)
    hits = (df.loc[docked_mask, "Y"] >= thr).sum()
    k = docked_mask.sum()
    return hits/A if A else np.nan, (hits/k)/(A/N) if k and A else np.nan


def topk_mask(score, k):
    m = np.zeros(len(score), bool)
    m[np.argsort(-score)[:k]] = True
    return m


def ad_mask(df, k):
    """applicability domain first, then affinity to fill the budget."""
    ind = df["in_domain"].to_numpy(bool)
    mu = df["mu"].to_numpy(float)
    order = np.lexsort((-mu, ~ind))          # in-domain first, then by mu desc
    m = np.zeros(len(df), bool); m[order[:k]] = True
    return m


def soft_mask(df, k):
    pen = df["herg_prob"].to_numpy(float) + np.clip(-6.0 - df["sol_logS"].to_numpy(float), 0, None)
    return topk_mask(df["mu"].to_numpy(float) - 0.5*pen, k)


def strategies(df, k):
    mu = df["mu"].to_numpy(float); sig = df["sigma"].to_numpy(float)
    return {
        "affinity only (mu)":        topk_mask(mu, k),
        "affinity - uncertainty":    topk_mask(mu - sig, k),
        "affinity + uncertainty":    topk_mask(mu + sig, k),
        "affinity + appl.-domain":   ad_mask(df, k),
        "affinity + soft-ADMET":     soft_mask(df, k),
        "full CADT (actual)":        df["dock"].to_numpy(bool),
    }


print("="*90)
print("C1 -- CADT ABLATION at matched docking budget (recall / EF, bootstrap 95% CI, B=1000)")
print("="*90)
for name, f in SPLITS:
    df = pd.read_csv(f); thr = 7.0
    k = int(df["dock"].sum()); N = len(df); A = int((df["Y"] >= thr).sum())
    ood = int((~df["in_domain"]).sum())
    print(f"\n[{name}]  N={N}  actives={A} ({A/N:.1%})  budget k={k} ({k/N:.1%})  "
          f"out-of-domain={ood} ({ood/N:.0%})")
    strat = strategies(df, k)
    for sname, mask in strat.items():
        r0, e0 = recall_ef(df, mask, thr)
        rs, es = [], []
        kf = mask.sum()/N
        for _ in range(1000):
            idx = RNG.randint(0, N, N); b = df.iloc[idx].reset_index(drop=True)
            kk = max(1, int(round(kf*len(b))))
            if sname == "full CADT (actual)":
                bm = b["dock"].to_numpy(bool)
            else:
                bm = strategies(b, kk)[sname]
            r, e = recall_ef(b, bm, thr); rs.append(r); es.append(e)
        rl, rh = np.nanpercentile(rs, [2.5, 97.5]); el, eh = np.nanpercentile(es, [2.5, 97.5])
        print(f"   {sname:26} recall={r0:.3f} [{rl:.3f},{rh:.3f}]   EF={e0:.2f} [{el:.2f},{eh:.2f}]")
    rej = df[~df["dock"].to_numpy(bool)]
    print(f"   -> CADT rejected {len(rej)} pairs; {int((rej['Y']>=thr).sum())} were true actives (missed)")

print("\n"+"="*90)
print("C5 -- CENSORING SENSITIVITY")
print("="*90)
for name, f in SPLITS:
    df = pd.read_csv(f); y = df["Y"].to_numpy(float); mu = df["mu"].to_numpy(float)
    floor = y.min(); cap = np.abs(y - floor) < 1e-4
    unc = ~cap
    ci_all = dta_ci(y, mu)
    ci_unc = dta_ci(y[unc], mu[unc]) if unc.sum() > 2 else float("nan")
    # comparable-pair fraction
    n = len(y); num = 0
    for s in range(0, n, 1000):
        num += (y[s:s+1000][:, None] != y[None, :]).sum()
    comp = (num/2)/(n*(n-1)/2)
    mse_all = float(np.mean((y-mu)**2)); mse_unc = float(np.mean((y[unc]-mu[unc])**2))
    print(f"\n[{name}]  censored@floor={cap.mean():.0%}  comparable-pairs={comp:.0%}")
    print(f"   standard CI: all pairs={ci_all:.3f}   uncensored-only={ci_unc:.3f}")
    print(f"   MSE: all={mse_all:.3f}   uncensored-only={mse_unc:.3f}")
    for t in [6, 7, 8]:
        rr, ee = recall_ef(df, df["dock"].to_numpy(bool), t)
        print(f"   activity pKd>={t}: {(y>=t).sum():4d} actives ({(y>=t).mean():.1%})  "
              f"CADT recall={rr:.3f}  EF={ee:.2f}")
