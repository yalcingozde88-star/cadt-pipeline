#!/usr/bin/env python3
"""
Drug-Target Interaction (DTI) binding-affinity baseline on a Therapeutics
Data Commons (TDC) multi-prediction dataset.

This is the ML analogue of molecular docking: given a drug (SMILES) and a
target protein (amino-acid sequence), predict the binding affinity. It fits
directly into a docking/MD workflow as a fast pre-screen.

Pipeline
--------
1. Load a TDC DTI dataset (default: DAVIS, a kinase panel) and its official split.
2. Featurize:
     drug     -> Morgan / ECFP fingerprint (RDKit)
     protein  -> amino-acid composition (AAC, 20) + dipeptide composition (DPC, 400)
   Unique drugs/proteins are featurized once and reused, so 25k pairs are cheap.
3. Train a gradient-boosted / random-forest regressor on the log-scaled label.
4. Report MSE, RMSE, MAE, Pearson (PCC), Spearman, and Concordance Index (CI)
   on the held-out test split -- the standard DTI metrics.

Usage
-----
    python dti_baseline.py                      # DAVIS + XGBoost, defaults
    python dti_baseline.py --dataset KIBA
    python dti_baseline.py --dataset BindingDB_Kd --model rf --bits 2048
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Featurizers
# --------------------------------------------------------------------------- #
AA = "ACDEFGHIKLMNPQRSTVWY"  # 20 standard amino acids


def build_morgan(smiles_list, radius, n_bits):
    """Map each unique SMILES -> Morgan fingerprint (bit vector as float array)."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out, n_bad = {}, 0
    for smi in set(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out[smi] = np.zeros(n_bits, dtype=np.float32)
            n_bad += 1
            continue
        fp = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        out[smi] = fp
    if n_bad:
        print(f"  [warn] {n_bad} SMILES could not be parsed -> zero vectors")
    return out


def protein_descriptor(seq):
    """Amino-acid composition (20) + dipeptide composition (400) = 420 dims."""
    seq = "".join(ch for ch in seq.upper() if ch in AA)
    aac = np.zeros(20, dtype=np.float32)
    dpc = np.zeros(400, dtype=np.float32)
    if not seq:
        return np.concatenate([aac, dpc])
    idx = {a: i for i, a in enumerate(AA)}
    for ch in seq:
        aac[idx[ch]] += 1
    aac /= len(seq)
    if len(seq) > 1:
        for a, b in zip(seq[:-1], seq[1:]):
            dpc[idx[a] * 20 + idx[b]] += 1
        dpc /= (len(seq) - 1)
    return np.concatenate([aac, dpc])


def build_protein(seq_list):
    return {s: protein_descriptor(s) for s in set(seq_list)}


def featurize(df, drug_fp, prot_fp):
    """Assemble the [drug_fp | protein_desc] matrix and label vector for a split."""
    X = np.stack(
        [np.concatenate([drug_fp[d], prot_fp[t]])
         for d, t in zip(df["Drug"], df["Target"])]
    )
    y = df["Y"].to_numpy(dtype=np.float32)
    return X, y


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def concordance_index(y_true, y_pred):
    """Standard drug-target-affinity concordance index (Pahikkala et al. 2015;
    the metric reported by DeepDTA, GraphDTA, SAG-DTA). For every pair of samples
    with *different* labels, it scores the fraction whose predicted order agrees,
    counting prediction ties as 0.5. Tied-label pairs are excluded from the
    denominator -- this matters on DAVIS, where ~69% of affinities sit at the
    10,000 nM (pKd 5.0) cap. Rescaled Kendall's tau-b is NOT equivalent: it
    penalises for those ties and deflates the index by ~0.10 on DAVIS, which
    would make a like-for-like comparison against the DTA literature invalid.

    Vectorised in row-chunks (O(n^2) work, O(chunk*n) memory)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    n = len(y)
    num = den = 0.0
    chunk = 512
    for s in range(0, n, chunk):
        yi = y[s:s + chunk][:, None]
        pi = p[s:s + chunk][:, None]
        greater = yi > y[None, :]            # comparable pairs: label strictly greater
        den += greater.sum()
        conc = (pi > p[None, :]) * 1.0 + (pi == p[None, :]) * 0.5
        num += (conc * greater).sum()
    return float(num / den) if den else 0.0


def evaluate(y_true, y_pred):
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "Pearson": pearsonr(y_true, y_pred)[0],
        "Spearman": spearmanr(y_true, y_pred)[0],
        "CI": concordance_index(y_true, y_pred),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def get_model(name, seed):
    if name == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(
            n_estimators=600, max_depth=8, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
            random_state=seed, tree_method="hist",
        )
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(
            n_estimators=400, n_jobs=-1, random_state=seed
        )
    raise ValueError(f"unknown model: {name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="DAVIS",
                    help="TDC DTI dataset (DAVIS, KIBA, BindingDB_Kd, ...)")
    ap.add_argument("--model", default="xgb", choices=["xgb", "rf"])
    ap.add_argument("--bits", type=int, default=1024, help="Morgan fingerprint size")
    ap.add_argument("--radius", type=int, default=2, help="Morgan radius (ECFP=2*radius)")
    ap.add_argument("--split", default="random",
                    help="TDC split: random | cold_split (see method below)")
    ap.add_argument("--data_path", default="./data", help="TDC download/cache dir")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    from tdc.multi_pred import DTI

    print(f"[1/4] Loading TDC DTI dataset: {args.dataset}")
    data = DTI(name=args.dataset, path=args.data_path)
    # Kd/Ki/IC50 are in nM and span orders of magnitude -> log-transform to pKd etc.
    try:
        data.convert_to_log(form="binding")
        print("      labels converted to log scale (p-affinity)")
    except Exception as e:
        print(f"      [note] convert_to_log skipped ({e})")

    if args.split == "random":
        split = data.get_split(method="random", seed=args.seed)
    else:
        # cold-target generalization: no test protein seen in training
        split = data.get_split(method="cold_split", column_name="Target", seed=args.seed)
    train, valid, test = split["train"], split["valid"], split["test"]
    print(f"      pairs: train={len(train)}  valid={len(valid)}  test={len(test)}")
    print(f"      unique drugs={train['Drug'].nunique()}  "
          f"unique targets={train['Target'].nunique()}")

    print(f"[2/4] Featurizing (Morgan {args.bits}b r{args.radius} | AAC+DPC 420d)")
    all_smiles = pd.concat([train["Drug"], valid["Drug"], test["Drug"]])
    all_prot = pd.concat([train["Target"], valid["Target"], test["Target"]])
    drug_fp = build_morgan(all_smiles.tolist(), args.radius, args.bits)
    prot_fp = build_protein(all_prot.tolist())

    # train on train+valid (baseline has no early stopping); evaluate on test
    tr = pd.concat([train, valid], ignore_index=True)
    X_tr, y_tr = featurize(tr, drug_fp, prot_fp)
    X_te, y_te = featurize(test, drug_fp, prot_fp)
    print(f"      feature matrix: train {X_tr.shape}  test {X_te.shape}")

    print(f"[3/4] Training model: {args.model}")
    model = get_model(args.model, args.seed)
    model.fit(X_tr, y_tr)

    print("[4/4] Evaluating on held-out test split")
    y_hat = model.predict(X_te)
    metrics = evaluate(y_te, y_hat)

    print("\n" + "=" * 46)
    print(f" {args.dataset}  |  {args.model.upper()}  |  {args.split} split")
    print("=" * 46)
    for k, v in metrics.items():
        print(f"  {k:<9}: {v:.4f}")
    print("=" * 46)
    print(f"  total time: {time.time() - t0:.1f}s")

    out = pd.DataFrame({"y_true": y_te, "y_pred": y_hat})
    out_path = f"predictions_{args.dataset}_{args.model}.csv"
    out.to_csv(out_path, index=False)
    print(f"  predictions written to {out_path}")


if __name__ == "__main__":
    sys.exit(main())
