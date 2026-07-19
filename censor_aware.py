#!/usr/bin/env python3
"""Reviewer-2 comment 2: does censor-aware training improve ranking of the
*uncensored* DAVIS compounds over the standard regression that treats the
10,000 nM cap as an exact value?

Three models on the same Morgan+protein features and the same random splits:
  (a) standard   : XGBoost squared-error on pKd (caps as exact) -- the manuscript baseline
  (b) AFT        : XGBoost survival:aft on Kd, with capped pairs marked right-censored
                   (true Kd >= 10,000 nM, i.e. pKd <= 5), a proper censor-aware loss
  (c) uncensored : XGBoost trained only on the measured (uncensored) pairs

Evaluated by the standard concordance index on ALL pairs and on the UNCENSORED
subset (the honest ranking metric), averaged over seeds.
"""
import numpy as np, pandas as pd, xgboost as xgb
from dti_baseline import build_morgan, build_protein, featurize, concordance_index

CAP_KD = 10000.0  # nM detection limit


def kd_from_pkd(pkd):
    return 10.0 ** (9.0 - pkd)          # pKd = 9 - log10(Kd_nM)


def main():
    from tdc.multi_pred import DTI
    data = DTI(name="DAVIS", path="./data")
    try:
        data.convert_to_log(form="binding")
    except Exception:
        pass
    df = data.get_data()
    dmap = build_morgan(df["Drug"].tolist(), 2, 1024)
    pmap = build_protein(df["Target"].tolist())

    rows = []
    for seed in (1, 2, 3):
        sp = data.get_split(seed=seed, method="random")
        tr = pd.concat([sp["train"], sp["valid"]], ignore_index=True)
        Xtr, ytr = featurize(tr, dmap, pmap)         # y = pKd
        Xte, yte = featurize(sp["test"], dmap, pmap)
        cap = np.abs(yte - yte.min()) < 1e-3          # censored test pairs
        unc = ~cap

        def report(name, pred):
            ci_all = concordance_index(yte, pred)
            ci_unc = concordance_index(yte[unc], pred[unc])
            rows.append(dict(seed=seed, model=name, CI_all=ci_all, CI_unc=ci_unc))
            print(f"  seed{seed} {name:12} CI_all={ci_all:.3f}  CI_uncensored={ci_unc:.3f}")

        # (a) standard squared-error on pKd
        m = xgb.XGBRegressor(n_estimators=600, max_depth=8, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                             random_state=seed, tree_method="hist")
        m.fit(Xtr, ytr)
        report("standard", m.predict(Xte))

        # (b) AFT censor-aware on Kd (higher pKd -> lower Kd -> stronger)
        kd_tr = kd_from_pkd(ytr)
        cap_tr = np.abs(ytr - ytr.min()) < 1e-3
        lo = kd_tr.copy(); hi = kd_tr.copy()
        lo[cap_tr] = CAP_KD; hi[cap_tr] = np.inf        # right-censored: Kd >= cap
        dtr = xgb.DMatrix(Xtr); dtr.set_float_info("label_lower_bound", lo)
        dtr.set_float_info("label_upper_bound", hi)
        dte = xgb.DMatrix(Xte)
        params = dict(objective="survival:aft", eval_metric="aft-nloglik",
                      aft_loss_distribution="normal", aft_loss_distribution_scale=1.20,
                      max_depth=6, eta=0.05, subsample=0.8, colsample_bytree=0.8,
                      tree_method="hist")
        bst = xgb.train(params, dtr, num_boost_round=600)
        kd_hat = bst.predict(dte)                       # predicted Kd (nM)
        pkd_hat = 9.0 - np.log10(np.clip(kd_hat, 1e-6, None))
        report("AFT", pkd_hat)

        # (c) trained on uncensored pairs only
        keep = np.abs(ytr - ytr.min()) >= 1e-3
        m2 = xgb.XGBRegressor(n_estimators=600, max_depth=8, learning_rate=0.05,
                              subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                              random_state=seed, tree_method="hist")
        m2.fit(Xtr[keep], ytr[keep])
        report("uncensored", m2.predict(Xte))

    print("\n=== mean over seeds (standard DTA concordance index) ===")
    r = pd.DataFrame(rows)
    for name, g in r.groupby("model"):
        print(f"  {name:12} CI_all={g.CI_all.mean():.3f}±{g.CI_all.std():.3f}   "
              f"CI_uncensored={g.CI_unc.mean():.3f}±{g.CI_unc.std():.3f}")
    r.to_csv("censor_aware_results.csv", index=False)


if __name__ == "__main__":
    main()
