#!/usr/bin/env python3
"""
ADMET developability panel on Therapeutics Data Commons (TDC) single-prediction
datasets. Complements the DTI affinity model: a virtual hit must not only bind,
it must be drug-like (soluble, permeable, metabolically reasonable, non-toxic).

For each endpoint we:
  1. load the TDC dataset and its scaffold split,
  2. featurize the drug with a Morgan/ECFP fingerprint (RDKit),
  3. train XGBoost -- classifier or regressor, auto-detected from the label,
  4. score the held-out test split with the appropriate metric.

Regression -> MAE, RMSE, Spearman   |   Classification -> AUROC, AUPRC, ACC

Usage
-----
    python admet_panel.py                 # default endpoint panel
    python admet_panel.py --bits 2048
"""
import argparse
import time

import numpy as np
import pandas as pd

# (source_class, dataset_name, human label). BBB / CNS endpoints are especially
# relevant to CNS targets such as GSK-3beta and BACE1.
PANEL = [
    ("ADME", "Solubility_AqSolDB",      "Aqueous solubility (logS)"),
    ("ADME", "Lipophilicity_AstraZeneca","Lipophilicity (logD)"),
    ("ADME", "Caco2_Wang",              "Caco-2 permeability"),
    ("ADME", "BBB_Martins",             "Blood-brain barrier"),
    ("ADME", "Pgp_Broccatelli",         "P-gp inhibition"),
    ("ADME", "Bioavailability_Ma",      "Oral bioavailability"),
    ("ADME", "CYP3A4_Veith",            "CYP3A4 inhibition"),
    ("Tox",  "hERG",                    "hERG cardiotoxicity"),
]


def morgan_matrix(smiles, radius, n_bits):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    cache, bad = {}, 0
    rows = []
    for smi in smiles:
        if smi not in cache:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                cache[smi] = np.zeros(n_bits, dtype=np.float32); bad += 1
            else:
                cache[smi] = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        rows.append(cache[smi])
    return np.stack(rows), bad


def load_dataset(source, name, path):
    if source == "ADME":
        from tdc.single_pred import ADME
        return ADME(name=name, path=path)
    if source == "Tox":
        from tdc.single_pred import Tox
        return Tox(name=name, path=path)
    raise ValueError(source)


def run_endpoint(source, name, label, bits, radius, seed, path):
    data = load_dataset(source, name, path)
    split = data.get_split(method="scaffold", seed=seed)
    tr = pd.concat([split["train"], split["valid"]], ignore_index=True)
    te = split["test"]

    Xtr, _ = morgan_matrix(tr["Drug"].tolist(), radius, bits)
    Xte, _ = morgan_matrix(te["Drug"].tolist(), radius, bits)
    ytr = tr["Y"].to_numpy(dtype=np.float32)
    yte = te["Y"].to_numpy(dtype=np.float32)

    def boot_ci(fn, yt, pr, B=1000):
        rng = np.random.RandomState(0); n = len(yt); vals = []
        for _ in range(B):
            idx = rng.randint(0, n, n)
            if len(np.unique(yt[idx])) < 2:   # skip degenerate resamples (clf)
                continue
            try:
                vals.append(fn(yt[idx], pr[idx]))
            except Exception:
                pass
        return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)

    is_clf = set(np.unique(ytr)).issubset({0.0, 1.0})
    if is_clf:
        from xgboost import XGBClassifier
        from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
        m = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                          random_state=seed, tree_method="hist",
                          eval_metric="logloss")
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        roc_lo, roc_hi = boot_ci(roc_auc_score, yte, p)
        prc_lo, prc_hi = boot_ci(average_precision_score, yte, p)
        metrics = {
            "task": "clf",
            "AUROC": roc_auc_score(yte, p), "AUROC_lo": roc_lo, "AUROC_hi": roc_hi,
            "AUPRC": average_precision_score(yte, p), "AUPRC_lo": prc_lo, "AUPRC_hi": prc_hi,
            "ACC": accuracy_score(yte, (p >= 0.5).astype(int)),
            "prevalence": float(yte.mean()),
        }
    else:
        from xgboost import XGBRegressor
        from sklearn.metrics import mean_absolute_error, mean_squared_error
        from scipy.stats import spearmanr
        m = XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                         random_state=seed, tree_method="hist")
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        mse = mean_squared_error(yte, p)
        sp_lo, sp_hi = boot_ci(lambda a, b: spearmanr(a, b)[0], yte, p)
        metrics = {
            "task": "reg",
            "MAE": mean_absolute_error(yte, p),
            "RMSE": float(np.sqrt(mse)),
            "Spearman": spearmanr(yte, p)[0], "Spearman_lo": sp_lo, "Spearman_hi": sp_hi,
            "prevalence": np.nan,
        }
    metrics.update(dataset=name, label=label, n_train=len(tr), n_test=len(te))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=1024)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data_path", default="./data")
    args = ap.parse_args()

    t0 = time.time()
    rows = []
    for source, name, label in PANEL:
        try:
            r = run_endpoint(source, name, label, args.bits, args.radius,
                             args.seed, args.data_path)
            rows.append(r)
            if r["task"] == "clf":
                print(f"  {label:<26} clf  AUROC={r['AUROC']:.3f}  "
                      f"AUPRC={r['AUPRC']:.3f}  ACC={r['ACC']:.3f}  (n_test={r['n_test']})")
            else:
                print(f"  {label:<26} reg  MAE={r['MAE']:.3f}  "
                      f"RMSE={r['RMSE']:.3f}  Spearman={r['Spearman']:.3f}  (n_test={r['n_test']})")
        except Exception as e:
            print(f"  {label:<26} FAILED: {e}")

    df = pd.DataFrame(rows)
    df.to_csv("admet_results.csv", index=False)
    print(f"\n  {len(rows)}/{len(PANEL)} endpoints done in {time.time()-t0:.1f}s "
          f"-> admet_results.csv")


if __name__ == "__main__":
    main()
