#!/usr/bin/env python3
"""
CADT -- Confidence-gated Affinity-ADMET Docking Triage
======================================================
A novel virtual-screening cascade that does more than predict binding affinity:
it decides *which compounds actually need molecular docking*, so that expensive
docking / MD is spent only where the cheap ML model is not already confident.

Novelty vs. a standard DTI regressor
------------------------------------
Standard DTI models output a single affinity score and are used as a top-k
ranker. CADT instead couples three signals into an explicit routing decision:

  (1) Affinity + uncertainty : an ENSEMBLE of gradient-boosted regressors gives
      a predicted p-affinity (mean mu) and an epistemic uncertainty (std sigma).
  (2) Applicability domain    : nearest-neighbour Tanimoto (drug) and descriptor
      cosine (protein) similarity to the training set -- a compound too far from
      training is never cheaply rejected.
  (3) ADMET developability    : independent TDC ADMET models (hERG, solubility)
      predict developability liabilities for each drug.

Routing:
  * REJECT (skip docking)      if the model is CONFIDENT the pair is a weak binder
                               (mu + kappa*sigma < tau) AND the compound is
                               in-domain. Confident, in-domain non-binders are the
                               only compounds removed without docking.
  * DEVELOPABILITY-FLAG        among the survivors, ADMET liabilities are flagged.
  * DOCK                       everything not confidently rejected proceeds to
                               docking (uncertain / promising / out-of-domain).

Reported value
--------------
  * docking-load reduction  (fraction removed before docking)
  * active retention/recall (fraction of true strong binders kept for docking)
  * enrichment factor       (hit-rate in the docking set vs. the whole library)
  * a fair comparison against a naive "top-k by predicted score" shortlist of the
    same size, to show the confidence gate retains more actives per docking dollar.

Usage
-----
    python novel_pipeline.py                       # DAVIS, cold-target (prospective)
    python novel_pipeline.py --split random
    python novel_pipeline.py --active_thr 7.0 --tau 6.0 --kappa 1.0
"""
import argparse
import time

import numpy as np
import pandas as pd

AA = "ACDEFGHIKLMNPQRSTVWY"


# --------------------------------------------------------------------------- #
# Featurizers (self-contained)
# --------------------------------------------------------------------------- #
def morgan_map(smiles, radius, n_bits):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = {}
    for smi in set(smiles):
        mol = Chem.MolFromSmiles(smi)
        out[smi] = (gen.GetFingerprintAsNumPy(mol).astype(np.float32)
                    if mol is not None else np.zeros(n_bits, dtype=np.float32))
    return out


def prot_desc(seq):
    seq = "".join(c for c in seq.upper() if c in AA)
    aac = np.zeros(20, np.float32); dpc = np.zeros(400, np.float32)
    if not seq:
        return np.concatenate([aac, dpc])
    idx = {a: i for i, a in enumerate(AA)}
    for c in seq:
        aac[idx[c]] += 1
    aac /= len(seq)
    if len(seq) > 1:
        for a, b in zip(seq[:-1], seq[1:]):
            dpc[idx[a] * 20 + idx[b]] += 1
        dpc /= (len(seq) - 1)
    return np.concatenate([aac, dpc])


def prot_map(seqs):
    return {s: prot_desc(s) for s in set(seqs)}


def stack(df, dmap, pmap):
    X = np.stack([np.concatenate([dmap[d], pmap[t]])
                  for d, t in zip(df["Drug"], df["Target"])])
    return X, df["Y"].to_numpy(np.float32)


# --------------------------------------------------------------------------- #
# Applicability domain
# --------------------------------------------------------------------------- #
def max_tanimoto(test_fps, train_fps):
    """For each test fp (rows), max Tanimoto to any train fp."""
    Tr = np.stack(list(train_fps))
    a_tr = Tr.sum(1)
    out = np.empty(len(test_fps), np.float32)
    for i, t in enumerate(test_fps):
        inter = Tr @ t
        out[i] = np.max(inter / (t.sum() + a_tr - inter + 1e-9))
    return out


def max_cosine(test_desc, train_desc):
    Tr = np.stack(list(train_desc))
    Trn = Tr / (np.linalg.norm(Tr, axis=1, keepdims=True) + 1e-9)
    out = np.empty(len(test_desc), np.float32)
    for i, t in enumerate(test_desc):
        tn = t / (np.linalg.norm(t) + 1e-9)
        out[i] = np.max(Trn @ tn)
    return out


# --------------------------------------------------------------------------- #
# ADMET developability models (trained once on TDC, applied to DAVIS drugs)
# --------------------------------------------------------------------------- #
def train_admet(bits, radius, seed, path):
    """Return dict of predictors applied to a drug's Morgan fp -> liability."""
    from tdc.single_pred import ADME, Tox
    from xgboost import XGBClassifier, XGBRegressor
    models = {}

    def fp_matrix(smiles):
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
        rows = []
        for s in smiles:
            m = Chem.MolFromSmiles(s)
            rows.append(gen.GetFingerprintAsNumPy(m).astype(np.float32)
                        if m else np.zeros(bits, np.float32))
        return np.stack(rows)

    # hERG blocker probability (classifier; 1 = blocker = liability)
    herg = Tox(name="hERG", path=path).get_split(seed=seed)
    tr = pd.concat([herg["train"], herg["valid"]])
    m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                      random_state=seed, eval_metric="logloss", tree_method="hist")
    m.fit(fp_matrix(tr["Drug"]), tr["Y"].to_numpy(np.float32))
    models["herg_blocker_prob"] = (m, fp_matrix, "clf")

    # aqueous solubility logS (regressor; low = liability)
    sol = ADME(name="Solubility_AqSolDB", path=path).get_split(seed=seed)
    tr = pd.concat([sol["train"], sol["valid"]])
    r = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                     subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                     random_state=seed, tree_method="hist")
    r.fit(fp_matrix(tr["Drug"]), tr["Y"].to_numpy(np.float32))
    models["solubility_logS"] = (r, fp_matrix, "reg")
    return models


def admet_predict(models, smiles):
    out = {}
    for name, (mdl, fpf, kind) in models.items():
        X = fpf(smiles)
        out[name] = (mdl.predict_proba(X)[:, 1] if kind == "clf"
                     else mdl.predict(X))
    return pd.DataFrame(out, index=range(len(smiles)))


# --------------------------------------------------------------------------- #
# Main cascade
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="DAVIS")
    ap.add_argument("--split", default="cold_split",
                    choices=["cold_split", "cold_drug", "random"])
    ap.add_argument("--bits", type=int, default=1024)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--n_ensemble", type=int, default=5)
    ap.add_argument("--active_thr", type=float, default=7.0,
                    help="p-affinity >= this = active (Kd <= 100 nM)")
    ap.add_argument("--tau", type=float, default=6.0,
                    help="reject if mu + kappa*sigma < tau")
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--ad_tani", type=float, default=0.30, help="in-domain drug Tanimoto floor")
    ap.add_argument("--ad_cos", type=float, default=0.60, help="in-domain protein cosine floor")
    ap.add_argument("--herg_thr", type=float, default=0.50)
    ap.add_argument("--sol_thr", type=float, default=-6.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data_path", default="./data")
    args = ap.parse_args()

    t0 = time.time()
    from tdc.multi_pred import DTI
    from xgboost import XGBRegressor

    print(f"[1/6] Load {args.dataset} ({args.split} split)")
    data = DTI(name=args.dataset, path=args.data_path)
    try:
        data.convert_to_log(form="binding")
    except Exception:
        pass
    if args.split == "cold_split":
        sp = data.get_split(method="cold_split", column_name="Target", seed=args.seed)
    elif args.split == "cold_drug":
        sp = data.get_split(method="cold_split", column_name="Drug", seed=args.seed)
    else:
        sp = data.get_split(method="random", seed=args.seed)
    train = pd.concat([sp["train"], sp["valid"]], ignore_index=True)
    test = sp["test"]
    print(f"      train={len(train)} test={len(test)}  "
          f"actives(test,p>={args.active_thr})={int((test['Y']>=args.active_thr).sum())}")

    print("[2/6] Featurize")
    dmap = morgan_map(pd.concat([train['Drug'], test['Drug']]).tolist(), args.radius, args.bits)
    pmap = prot_map(pd.concat([train['Target'], test['Target']]).tolist())
    Xtr, ytr = stack(train, dmap, pmap)
    Xte, yte = stack(test, dmap, pmap)

    print(f"[3/6] Train affinity ensemble (n={args.n_ensemble}) for uncertainty")
    preds = []
    for k in range(args.n_ensemble):
        m = XGBRegressor(n_estimators=500, max_depth=8, learning_rate=0.05,
                         subsample=0.7, colsample_bytree=0.7, n_jobs=-1,
                         random_state=args.seed + 100 * k, tree_method="hist")
        m.fit(Xtr, ytr)
        preds.append(m.predict(Xte))
    preds = np.stack(preds)
    mu = preds.mean(0)
    sigma = preds.std(0)

    print("[4/6] Applicability domain (drug Tanimoto + protein cosine)")
    tr_dfps = [dmap[d] for d in train["Drug"].unique()]
    tr_pdesc = [pmap[t] for t in train["Target"].unique()]
    te_dfps = [dmap[d] for d in test["Drug"]]
    te_pdesc = [pmap[t] for t in test["Target"]]
    drug_sim = max_tanimoto(te_dfps, tr_dfps)
    prot_sim = max_cosine(te_pdesc, tr_pdesc)
    in_domain = (drug_sim >= args.ad_tani) & (prot_sim >= args.ad_cos)

    print("[5/6] ADMET developability (hERG, solubility) on library drugs")
    admet_models = train_admet(args.bits, args.radius, args.seed, args.data_path)
    admet = admet_predict(admet_models, test["Drug"].tolist())
    dev_liability = (admet["herg_blocker_prob"] >= args.herg_thr).to_numpy() | \
                    (admet["solubility_logS"] < args.sol_thr).to_numpy()

    print("[6/6] Cascade routing + metrics")
    # confident weak binder AND in-domain -> reject (skip docking)
    confident_weak = (mu + args.kappa * sigma) < args.tau
    reject = confident_weak & in_domain
    dock = ~reject                          # everyone else proceeds to docking

    actives = yte >= args.active_thr
    n, nact = len(yte), int(actives.sum())

    def block(mask, name):
        kept_act = int((actives & mask).sum())
        hit = (actives & mask).sum() / max(mask.sum(), 1)
        ef = hit / (nact / n) if nact else float("nan")
        return dict(stage=name, n_docked=int(mask.sum()),
                    load_frac=mask.sum() / n, active_recall=kept_act / max(nact, 1),
                    hit_rate=hit, enrichment=ef)

    dock_after_admet = dock & (~dev_liability)
    # naive baseline: top-k by mu, same budget as CADT dock set
    k = int(dock.sum())
    topk = np.zeros(n, bool)
    topk[np.argsort(-mu)[:k]] = True

    rows = [block(np.ones(n, bool), "dock-everything (baseline)"),
            block(dock, "CADT: after affinity gate"),
            block(topk, f"naive top-{k} by score (same budget)"),
            block(dock_after_admet, "CADT: + ADMET developability")]
    res = pd.DataFrame(rows)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    print("\n" + "=" * 78)
    print(f" CADT cascade on {args.dataset} ({args.split})  |  "
          f"N={n}  actives={nact}  reject-if mu+{args.kappa}sigma<{args.tau}")
    print("=" * 78)
    for _, r in res.iterrows():
        print(f"  {r['stage']:<34} docked={r['n_docked']:>5} "
              f"({r['load_frac']*100:4.1f}%)  recall={r['active_recall']:.3f} "
              f"hit={r['hit_rate']:.3f} EF={r['enrichment']:.2f}")
    print("=" * 78)
    saved = n - int(dock.sum())
    print(f"  docking-load reduction: {saved}/{n} pairs skipped "
          f"({saved/n*100:.1f}%) with {block(dock,'')['active_recall']*100:.1f}% "
          f"of true strong binders retained")
    print(f"  out-of-domain (not eligible for cheap reject): "
          f"{int((~in_domain).sum())}/{n}")
    print(f"  total time: {time.time()-t0:.1f}s")

    out = test[["Drug", "Target", "Y"]].copy()
    out["mu"], out["sigma"] = mu, sigma
    out["drug_tanimoto"], out["prot_cosine"] = drug_sim, prot_sim
    out["in_domain"], out["reject"], out["dock"] = in_domain, reject, dock
    out["herg_prob"] = admet["herg_blocker_prob"].to_numpy()
    out["sol_logS"] = admet["solubility_logS"].to_numpy()
    out["dev_liability"] = dev_liability
    out.to_csv(f"cadt_decisions_{args.dataset}_{args.split}.csv", index=False)
    res.to_csv(f"cadt_summary_{args.dataset}_{args.split}.csv", index=False)
    print(f"  decisions -> cadt_decisions_{args.dataset}_{args.split}.csv")

    # optional decision plot (parity coloured by routing)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(yte[dock], mu[dock], s=8, alpha=0.4, label="dock", color="#2b8cbe")
        ax.scatter(yte[reject], mu[reject], s=8, alpha=0.4, label="reject (skip docking)", color="#cccccc")
        lim = [min(yte.min(), mu.min()) - 0.2, max(yte.max(), mu.max()) + 0.2]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.axhline(args.active_thr, color="crimson", ls=":", lw=0.8)
        ax.axvline(args.active_thr, color="crimson", ls=":", lw=0.8)
        ax.set_xlabel("true p-affinity"); ax.set_ylabel("predicted p-affinity (ensemble mean)")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(f"cadt_routing_{args.dataset}_{args.split}.png", dpi=150)
        print(f"  figure -> cadt_routing_{args.dataset}_{args.split}.png")
    except Exception as e:
        print(f"  [plot skipped: {e}]")


if __name__ == "__main__":
    main()
