#!/usr/bin/env python3
"""
Multi-seed stability of the DTI affinity baseline: runs Morgan+XGBoost over N
random seeds (each seed => a different TDC split), for both the random and the
cold-target protocols, and reports each metric as mean +/- 95% CI (t-based).
This quantifies how stable the headline numbers are to the choice of split.

Feature maps for the (few) unique drugs/proteins are built once and reused.

    python multiseed.py                 # 5 seeds, DAVIS
    python multiseed.py --seeds 10
"""
import argparse
import time

import numpy as np
import pandas as pd
from scipy import stats

from dti_baseline import build_morgan, build_protein, featurize, evaluate

METRICS = ["CI", "Pearson", "Spearman", "RMSE", "MSE", "MAE"]


def agg(rows):
    out = {}
    for k in METRICS:
        v = np.array([r[k] for r in rows], float)
        n = len(v)
        ci = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
        out[k] = (v.mean(), ci)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="DAVIS")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--bits", type=int, default=1024)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--data_path", default="./data")
    args = ap.parse_args()

    t0 = time.time()
    from tdc.multi_pred import DTI
    from xgboost import XGBRegressor

    print(f"[load] {args.dataset}")
    data = DTI(name=args.dataset, path=args.data_path)
    try:
        data.convert_to_log(form="binding")
    except Exception:
        pass
    df_all = data.get_data()
    print(f"[featurize once] {df_all['Drug'].nunique()} drugs, "
          f"{df_all['Target'].nunique()} targets")
    dmap = build_morgan(df_all["Drug"].tolist(), args.radius, args.bits)
    pmap = build_protein(df_all["Target"].tolist())

    protocols = [("random", dict(method="random")),
                 ("cold_target", dict(method="cold_split", column_name="Target"))]

    all_rows = []
    summary = {}
    for name, kw in protocols:
        rows = []
        for s in range(1, args.seeds + 1):
            sp = data.get_split(seed=s, **kw)
            tr = pd.concat([sp["train"], sp["valid"]], ignore_index=True)
            Xtr, ytr = featurize(tr, dmap, pmap)
            Xte, yte = featurize(sp["test"], dmap, pmap)
            m = XGBRegressor(n_estimators=600, max_depth=8, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                             random_state=s, tree_method="hist")
            m.fit(Xtr, ytr)
            met = evaluate(yte, m.predict(Xte))
            rows.append(met)
            all_rows.append({"protocol": name, "seed": s, **met})
            print(f"  {name} seed {s}: CI={met['CI']:.3f} "
                  f"Pearson={met['Pearson']:.3f} RMSE={met['RMSE']:.3f} "
                  f"({time.time()-t0:.0f}s)")
        summary[name] = agg(rows)

    print("\n" + "=" * 64)
    print(f" Multi-seed ({args.seeds} seeds) mean +/- 95% CI  |  {args.dataset}")
    print("=" * 64)
    for name, kw in protocols:
        print(f" [{name}]")
        for k in METRICS:
            mean, ci = summary[name][k]
            print(f"   {k:<9}: {mean:.3f} +/- {ci:.3f}")
    print("=" * 64)
    print(f" total time: {time.time()-t0:.1f}s")

    pd.DataFrame(all_rows).to_csv("multiseed_results.csv", index=False)
    srows = [{"protocol": n, "metric": k, "mean": summary[n][k][0],
              "ci95": summary[n][k][1]} for n, _ in protocols for k in METRICS]
    pd.DataFrame(srows).to_csv("multiseed_summary.csv", index=False)
    print(" -> multiseed_results.csv, multiseed_summary.csv")


if __name__ == "__main__":
    main()
