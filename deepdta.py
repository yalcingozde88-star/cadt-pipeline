#!/usr/bin/env python3
"""
Compact DeepDTA-style CNN for Drug-Target binding-affinity regression on a TDC
DTI dataset. Character-level 1D convolutions over the SMILES string and the
protein sequence, concatenated into a dense head. Trained on CPU with early
stopping. Uses the SAME random split as dti_baseline.py for a fair comparison
against the Morgan+XGBoost baseline.

Reference: Ozturk, Ozgur & Ozkirimli, "DeepDTA", Bioinformatics 2018.

Usage
-----
    python deepdta.py                      # DAVIS, defaults
    python deepdta.py --dataset KIBA --epochs 60
"""
import argparse
import time

import numpy as np


# label-encoding vocabularies (index 0 reserved for padding)
SMI_CHARS = "#%()+-.0123456789=@ABCDEFGHIKLMNOPRSTVXYZ[\\]abcdefgilmnoprstuy/"
PROT_CHARS = "ACDEFGHIKLMNPQRSTVWXYZ"
SMI_IDX = {c: i + 1 for i, c in enumerate(SMI_CHARS)}
PROT_IDX = {c: i + 1 for i, c in enumerate(PROT_CHARS)}


def encode(seq, table, maxlen):
    v = np.zeros(maxlen, dtype=np.int64)
    for i, ch in enumerate(seq[:maxlen]):
        v[i] = table.get(ch, 0)
    return v


def build_arrays(df, max_smi, max_prot):
    d = np.stack([encode(s, SMI_IDX, max_smi) for s in df["Drug"]])
    p = np.stack([encode(s, PROT_IDX, max_prot) for s in df["Target"]])
    y = df["Y"].to_numpy(dtype=np.float32)
    return d, p, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="DAVIS")
    ap.add_argument("--max_smi", type=int, default=100)
    ap.add_argument("--max_prot", type=int, default=1000)
    ap.add_argument("--filters", type=int, default=32)
    ap.add_argument("--embed", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data_path", default="./data")
    args = ap.parse_args()

    t0 = time.time()
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from scipy.stats import pearsonr, spearmanr, kendalltau
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from tdc.multi_pred import DTI

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    print(f"[1/4] Loading TDC DTI dataset: {args.dataset}")
    data = DTI(name=args.dataset, path=args.data_path)
    try:
        data.convert_to_log(form="binding")
    except Exception:
        pass
    split = data.get_split(method="random", seed=args.seed)
    train, valid, test = split["train"], split["valid"], split["test"]
    print(f"      train={len(train)} valid={len(valid)} test={len(test)}")

    print(f"[2/4] Encoding sequences (SMILES<={args.max_smi}, prot<={args.max_prot})")
    dtr, ptr, ytr = build_arrays(train, args.max_smi, args.max_prot)
    dva, pva, yva = build_arrays(valid, args.max_smi, args.max_prot)
    dte, pte, yte = build_arrays(test, args.max_smi, args.max_prot)

    def loader(d, p, y, shuffle):
        ds = TensorDataset(torch.from_numpy(d), torch.from_numpy(p),
                           torch.from_numpy(y))
        return DataLoader(ds, batch_size=args.batch, shuffle=shuffle)

    tr_dl = loader(dtr, ptr, ytr, True)
    va_dl = loader(dva, pva, yva, False)
    te_dl = loader(dte, pte, yte, False)

    class DeepDTA(nn.Module):
        def __init__(self, n_smi, n_prot, embed, f):
            super().__init__()
            self.smi_emb = nn.Embedding(n_smi, embed, padding_idx=0)
            self.prot_emb = nn.Embedding(n_prot, embed, padding_idx=0)
            self.smi_cnn = nn.Sequential(
                nn.Conv1d(embed, f, 4), nn.ReLU(),
                nn.Conv1d(f, f * 2, 6), nn.ReLU(),
                nn.Conv1d(f * 2, f * 3, 8), nn.ReLU(),
                nn.AdaptiveMaxPool1d(1))
            self.prot_cnn = nn.Sequential(
                nn.Conv1d(embed, f, 4), nn.ReLU(),
                nn.Conv1d(f, f * 2, 8), nn.ReLU(),
                nn.Conv1d(f * 2, f * 3, 12), nn.ReLU(),
                nn.AdaptiveMaxPool1d(1))
            self.head = nn.Sequential(
                nn.Linear(f * 6, 1024), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(512, 1))

        def forward(self, s, p):
            s = self.smi_emb(s).transpose(1, 2)
            p = self.prot_emb(p).transpose(1, 2)
            s = self.smi_cnn(s).squeeze(-1)
            p = self.prot_cnn(p).squeeze(-1)
            return self.head(torch.cat([s, p], dim=1)).squeeze(-1)

    model = DeepDTA(len(SMI_IDX) + 1, len(PROT_IDX) + 1, args.embed, args.filters)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[3/4] Training DeepDTA ({n_params:,} params, {args.epochs} epochs max)")

    def eval_mse(dl):
        model.eval()
        se, n = 0.0, 0
        with torch.no_grad():
            for s, p, y in dl:
                pred = model(s, p)
                se += ((pred - y) ** 2).sum().item(); n += len(y)
        return se / n

    best, best_state, wait = float("inf"), None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        for s, p, y in tr_dl:
            opt.zero_grad()
            loss = loss_fn(model(s, p), y)
            loss.backward(); opt.step()
        vmse = eval_mse(va_dl)
        if vmse < best - 1e-4:
            best, best_state, wait = vmse, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
        if ep % 5 == 0 or ep == 1:
            print(f"      epoch {ep:3d}  valid MSE={vmse:.4f}  best={best:.4f}  ({time.time()-t0:.0f}s)")
        if wait >= args.patience:
            print(f"      early stop at epoch {ep} (no valid improvement in {args.patience})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    print("[4/4] Evaluating on held-out test split")
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for s, p, y in te_dl:
            preds.append(model(s, p).numpy()); trues.append(y.numpy())
    yp = np.concatenate(preds); yt = np.concatenate(trues)
    mse = mean_squared_error(yt, yp)

    def dta_ci(y, p):  # standard DTA concordance index (DeepDTA/GraphDTA/SAG-DTA)
        y = np.asarray(y, float); p = np.asarray(p, float); n = len(y)
        num = den = 0.0
        for s in range(0, n, 512):
            yi = y[s:s + 512][:, None]; pi = p[s:s + 512][:, None]
            g = yi > y[None, :]; den += g.sum()
            num += (((pi > p[None, :]) * 1.0 + (pi == p[None, :]) * 0.5) * g).sum()
        return float(num / den) if den else 0.0
    metrics = {
        "MSE": mse, "RMSE": float(np.sqrt(mse)),
        "MAE": mean_absolute_error(yt, yp),
        "Pearson": pearsonr(yt, yp)[0], "Spearman": spearmanr(yt, yp)[0],
        "CI": dta_ci(yt, yp),
    }
    print("\n" + "=" * 46)
    print(f" {args.dataset}  |  DeepDTA-CNN  |  random split")
    print("=" * 46)
    for k, v in metrics.items():
        print(f"  {k:<9}: {v:.4f}")
    print("=" * 46)
    print(f"  total time: {time.time()-t0:.1f}s")

    import pandas as pd
    pd.DataFrame({"y_true": yt, "y_pred": yp}).to_csv(
        f"predictions_{args.dataset}_deepdta.csv", index=False)
    print(f"  predictions -> predictions_{args.dataset}_deepdta.csv")


if __name__ == "__main__":
    main()
