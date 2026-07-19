#!/usr/bin/env python3
"""
Attempt to close the SOTA gap on DAVIS by replacing the weak amino-acid /
dipeptide-composition protein descriptor with ESM-2 protein-language-model
embeddings (the single highest-leverage change identified in the analysis).

Pipeline:
  1. Embed the 379 unique DAVIS proteins once with ESM-2 (mean-pooled over
     residues) and cache to disk.
  2. Featurize each pair as [ Morgan fingerprint (drug) | ESM-2 embedding (target) ].
  3. Train (a) XGBoost and (b) a small MLP, evaluate CI/MSE over seeds on the
     TDC random split, and compare with the composition-descriptor baseline
     (CI 0.756) and reported deep-learning SOTA (CI 0.88-0.90).

    python esm_dta.py                       # esm2_t30_150M, XGBoost + MLP
    python esm_dta.py --esm t33 --model mlp
"""
import argparse, os, time
import numpy as np, pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.metrics import mean_squared_error

ESM_MODELS = {
    "t12": ("esm2_t12_35M_UR50D", 12, 480),
    "t30": ("esm2_t30_150M_UR50D", 30, 640),
    "t33": ("esm2_t33_650M_UR50D", 33, 1280),
}


def embed_proteins(seqs, esm_key, maxlen, cache):
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        emb = {k: v for k, v in zip(d["keys"], d["emb"])}
        if all(s in emb for s in seqs):
            print(f"      loaded cached embeddings ({len(emb)}) from {cache}")
            return emb
    import torch, esm as esmlib
    name, layer, dim = ESM_MODELS[esm_key]
    print(f"      loading {name} ...")
    model, alphabet = getattr(esmlib.pretrained, name)()
    model.eval()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    bc = alphabet.get_batch_converter()
    uniq = list(dict.fromkeys(seqs))
    emb = {}
    t0 = time.time()
    for i, s in enumerate(uniq):
        trunc = s[:maxlen]
        _, _, toks = bc([("p", trunc)])
        with torch.no_grad():
            out = model(toks, repr_layers=[layer])["representations"][layer]
        # mean-pool over residues (exclude BOS/EOS)
        emb[s] = out[0, 1:len(trunc) + 1].mean(0).numpy().astype(np.float32)
        if (i + 1) % 25 == 0 or i == len(uniq) - 1:
            print(f"      embedded {i+1}/{len(uniq)} proteins ({time.time()-t0:.0f}s)")
    np.savez(cache, keys=np.array(list(emb.keys()), dtype=object),
             emb=np.array(list(emb.values()), dtype=object))
    return emb


def morgan_map(smiles, radius, n_bits):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = {}
    for smi in set(smiles):
        m = Chem.MolFromSmiles(smi)
        out[smi] = (gen.GetFingerprintAsNumPy(m).astype(np.float32)
                    if m else np.zeros(n_bits, np.float32))
    return out


def ci(y, p):
    """Standard DTA concordance index (Pahikkala/Gonen-Heller; DeepDTA/GraphDTA/
    SAG-DTA convention): fraction of differently-labelled pairs correctly ordered,
    prediction ties = 0.5."""
    y = np.asarray(y, float); p = np.asarray(p, float); n = len(y)
    num = den = 0.0
    for s in range(0, n, 512):
        yi = y[s:s + 512][:, None]; pi = p[s:s + 512][:, None]
        g = yi > y[None, :]; den += g.sum()
        num += (((pi > p[None, :]) * 1.0 + (pi == p[None, :]) * 0.5) * g).sum()
    return float(num / den) if den else 0.0


def metrics(y, p):
    mse = mean_squared_error(y, p)
    return dict(CI=ci(y, p), Pearson=pearsonr(y, p)[0], Spearman=spearmanr(y, p)[0],
                MSE=mse, RMSE=float(np.sqrt(mse)))


def train_xgb(Xtr, ytr, Xte, seed):
    from xgboost import XGBRegressor
    m = XGBRegressor(n_estimators=800, max_depth=8, learning_rate=0.04,
                     subsample=0.8, colsample_bytree=0.6, n_jobs=-1,
                     random_state=seed, tree_method="hist")
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def train_mlp(Xtr, ytr, Xva, yva, Xte, seed, epochs=200, patience=20):
    import torch, torch.nn as nn
    torch.manual_seed(seed)
    d = Xtr.shape[1]
    net = nn.Sequential(nn.Linear(d, 1024), nn.ReLU(), nn.BatchNorm1d(1024), nn.Dropout(0.3),
                        nn.Linear(1024, 512), nn.ReLU(), nn.BatchNorm1d(512), nn.Dropout(0.2),
                        nn.Linear(512, 128), nn.ReLU(),
                        nn.Linear(128, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.MSELoss()
    Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(ytr).view(-1, 1)
    Xva_t = torch.tensor(Xva); yva_t = torch.tensor(yva).view(-1, 1)
    Xte_t = torch.tensor(Xte)
    bs = 256; n = len(Xtr_t); best = 1e9; best_state = None; wait = 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            opt.zero_grad(); loss = lossf(net(Xtr_t[idx]), ytr_t[idx])
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vmse = lossf(net(Xva_t), yva_t).item()
        if vmse < best - 1e-4:
            best, best_state, wait = vmse, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
        if wait >= patience:
            break
    if best_state:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return net(Xte_t).numpy().ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esm", default="t30", choices=list(ESM_MODELS))
    ap.add_argument("--model", default="both", choices=["xgb", "mlp", "both"])
    ap.add_argument("--bits", type=int, default=2048)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--maxlen", type=int, default=1022)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--data_path", default="./data")
    args = ap.parse_args()

    t0 = time.time()
    from tdc.multi_pred import DTI
    data = DTI(name="DAVIS", path=args.data_path)
    try:
        data.convert_to_log(form="binding")
    except Exception:
        pass
    df = data.get_data()
    print(f"[1/3] Embedding {df['Target'].nunique()} proteins with ESM-2 ({args.esm})")
    cache = f"{args.data_path}/esm_{args.esm}_davis.npz"
    pemb = embed_proteins(df["Target"].tolist(), args.esm, args.maxlen, cache)
    dmap = morgan_map(df["Drug"].tolist(), args.radius, args.bits)

    def feat(sub):
        X = np.stack([np.concatenate([dmap[d], pemb[t]])
                      for d, t in zip(sub["Drug"], sub["Target"])])
        return X, sub["Y"].to_numpy(np.float32)

    print(f"[2/3] Feature dim = {args.bits} (drug) + {ESM_MODELS[args.esm][2]} (ESM)")
    results = {"xgb": [], "mlp": []}
    for s in range(1, args.seeds + 1):
        sp = data.get_split(method="random", seed=s)
        Xtr, ytr = feat(pd.concat([sp["train"], sp["valid"]], ignore_index=True))
        Xva, yva = feat(sp["valid"]); Xte, yte = feat(sp["test"])
        if args.model in ("xgb", "both"):
            p = train_xgb(Xtr, ytr, Xte, s); m = metrics(yte, p); results["xgb"].append(m)
            print(f"      seed {s} XGB : CI={m['CI']:.3f} MSE={m['MSE']:.3f} ({time.time()-t0:.0f}s)")
        if args.model in ("mlp", "both"):
            Xtr2, ytr2 = feat(sp["train"])
            p = train_mlp(Xtr2, ytr2, Xva, yva, Xte, s); m = metrics(yte, p); results["mlp"].append(m)
            print(f"      seed {s} MLP : CI={m['CI']:.3f} MSE={m['MSE']:.3f} ({time.time()-t0:.0f}s)")

    print("\n[3/3] Summary (ESM-2 " + args.esm + ", random split)")
    print("=" * 60)
    for name, rows in results.items():
        if not rows:
            continue
        cis = np.array([r["CI"] for r in rows]); mses = np.array([r["MSE"] for r in rows])
        print(f"  {name.upper():4}: CI={cis.mean():.3f}±{cis.std():.3f}  "
              f"MSE={mses.mean():.3f}±{mses.std():.3f}  (n={len(rows)})")
    print("-" * 60)
    print("  reference: composition-descriptor baseline CI 0.756 | SOTA CI 0.878-0.903")
    print(f"  total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
