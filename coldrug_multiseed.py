#!/usr/bin/env python3
"""Cold-drug generalisation over 5 seeds, using the SAME model/harness as
multiseed.py (Morgan + gradient boosting) so the cold-drug row of the DTA
table is methodologically identical to the random and cold-target rows, and
reported on the corrected standard DTA concordance index."""
import time
import numpy as np
import pandas as pd
from scipy import stats
from dti_baseline import build_morgan, build_protein, featurize, evaluate

METRICS = ["CI", "Pearson", "Spearman", "RMSE", "MSE", "MAE"]


def main():
    t0 = time.time()
    from tdc.multi_pred import DTI
    from xgboost import XGBRegressor

    data = DTI(name="DAVIS", path="./data")
    try:
        data.convert_to_log(form="binding")
    except Exception:
        pass
    df_all = data.get_data()
    dmap = build_morgan(df_all["Drug"].tolist(), 2, 1024)
    pmap = build_protein(df_all["Target"].tolist())

    rows = []
    for s in range(1, 6):
        sp = data.get_split(seed=s, method="cold_split", column_name="Drug")
        tr = pd.concat([sp["train"], sp["valid"]], ignore_index=True)
        Xtr, ytr = featurize(tr, dmap, pmap)
        Xte, yte = featurize(sp["test"], dmap, pmap)
        m = XGBRegressor(n_estimators=600, max_depth=8, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                         random_state=s, tree_method="hist")
        m.fit(Xtr, ytr)
        met = evaluate(yte, m.predict(Xte))
        rows.append(met)
        print(f"  cold_drug seed {s}: CI={met['CI']:.3f} Pearson={met['Pearson']:.3f} "
              f"({time.time()-t0:.0f}s)")

    print("=" * 56)
    print(" cold_drug  (5 seeds)  mean +/- 95% CI  |  DAVIS  (standard CI)")
    print("=" * 56)
    for k in METRICS:
        v = np.array([r[k] for r in rows])
        ci = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        print(f"   {k:<9}: {v.mean():.3f} +/- {ci:.3f}")
    pd.DataFrame(rows).to_csv("coldrug_multiseed_results.csv", index=False)


if __name__ == "__main__":
    main()
