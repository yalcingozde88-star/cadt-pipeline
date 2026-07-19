#!/usr/bin/env python3
"""
Bounded deep attempt to reach SOTA on the *standard* DAVIS benchmark (the exact
DeepDTA/GraphDTA split: 68 drugs x 442 targets, 30,056 pairs, fold setting 1),
so the number is directly comparable to SAG-DTA (CI 0.903) et al.

Model: GraphDTA-style. Drug -> molecular graph (RDKit atom features) encoded by
GIN layers; protein -> label-encoded sequence encoded by a 1D-CNN; concatenate ->
dense head -> affinity. Trained on CPU with a wall-clock cap and early stopping.

    python graphdta.py --time_cap_min 90
"""
import argparse, json, pickle, time
import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr

BENCH = "davis_bench"
SEQVOC = "ABCDEFGHIKLMNOPQRSTUVWXYZ"
SEQDICT = {c: i + 1 for i, c in enumerate(SEQVOC)}
MAX_SEQ = 1000

ATOMS = ['C','N','O','S','F','Si','P','Cl','Br','Mg','Na','Ca','Fe','As','Al','I','B',
         'V','K','Tl','Yb','Sb','Sn','Ag','Pd','Co','Se','Ti','Zn','H','Li','Ge','Cu',
         'Au','Ni','Cd','In','Mn','Zr','Cr','Pt','Hg','Pb','Unknown']


def ok(x, allow):
    return [x == a for a in allow]


def ok_unk(x, allow):
    x = x if x in allow else allow[-1]
    return [x == a for a in allow]


def atom_features(atom):
    return np.array(
        ok_unk(atom.GetSymbol(), ATOMS)
        + ok(atom.GetDegree(), list(range(11)))
        + ok_unk(atom.GetTotalNumHs(), list(range(11)))
        + ok_unk(atom.GetImplicitValence(), list(range(11)))
        + [atom.GetIsAromatic()], dtype=np.float32)


def smile_to_graph(smile):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smile)
    feats = [atom_features(a) for a in mol.GetAtoms()]
    feats = [f / (f.sum() + 1e-9) for f in feats]
    edges = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        edges += [[i, j], [j, i]]
    if not edges:
        edges = [[0, 0]]
    return np.array(feats, np.float32), np.array(edges, np.int64).T


def seq_cat(seq):
    v = np.zeros(MAX_SEQ, np.int64)
    for i, ch in enumerate(seq[:MAX_SEQ]):
        v[i] = SEQDICT.get(ch, 0)
    return v


def load_benchmark():
    lig = json.load(open(f"{BENCH}/ligands_can.txt"))
    prot = json.load(open(f"{BENCH}/proteins.txt"))
    Y = np.array(pickle.load(open(f"{BENCH}/Y", "rb"), encoding="latin1"), dtype=float)
    tr_folds = json.load(open(f"{BENCH}/folds/train_fold_setting1.txt"))
    te_fold = json.load(open(f"{BENCH}/folds/test_fold_setting1.txt"))
    drugs = list(lig.values())
    prots = list(prot.values())
    # pKd conversion (DeepDTA)
    pKd = -np.log10(Y / 1e9)
    rows, cols = np.where(np.isnan(Y) == False)  # noqa: E712  (all filled for DAVIS)
    train_idx = [i for f in tr_folds for i in f]
    test_idx = list(te_fold)

    def pairs(idxs):
        out = []
        for k in idxs:
            r, c = rows[k], cols[k]
            out.append((drugs[r], prots[c], float(pKd[r, c])))
        return out
    return pairs(train_idx), pairs(test_idx), drugs


def ci(y, p):
    """Standard DTA concordance index (Pahikkala/Gonen-Heller; DeepDTA/GraphDTA/
    SAG-DTA convention): fraction of differently-labelled pairs correctly ordered,
    prediction ties = 0.5. NOT rescaled Kendall tau, which deflates ~0.10 on the
    heavily tie-censored DAVIS labels."""
    y = np.asarray(y, float); p = np.asarray(p, float); n = len(y)
    num = den = 0.0
    for s in range(0, n, 512):
        yi = y[s:s + 512][:, None]; pi = p[s:s + 512][:, None]
        g = yi > y[None, :]; den += g.sum()
        num += (((pi > p[None, :]) * 1.0 + (pi == p[None, :]) * 0.5) * g).sum()
    return float(num / den) if den else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time_cap_min", type=float, default=90)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--embed", type=int, default=128)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    import torch, torch.nn as nn
    from torch_geometric.data import Data, InMemoryDataset
    from torch_geometric.loader import DataLoader
    from torch_geometric.nn import GINConv, global_add_pool
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    print("[1/4] Loading standard DAVIS benchmark")
    train_pairs, test_pairs, drugs = load_benchmark()
    print(f"      train={len(train_pairs)} test={len(test_pairs)} drugs={len(drugs)}")

    print("[2/4] Building molecular graphs + protein encodings")
    graph_cache = {s: smile_to_graph(s) for s in set(drugs)}

    def make_data(pairs):
        ds = []
        for smi, seq, y in pairs:
            x, ei = graph_cache[smi]
            d = Data(x=torch.tensor(x), edge_index=torch.tensor(ei),
                     y=torch.tensor([y], dtype=torch.float))
            d.target = torch.tensor(seq_cat(seq), dtype=torch.long).view(1, -1)
            ds.append(d)
        return ds
    train_ds = make_data(train_pairs)
    test_ds = make_data(test_pairs)
    # hold out 10% of train for early stopping
    n_val = len(train_ds) // 10
    perm = np.random.permutation(len(train_ds))
    val_ds = [train_ds[i] for i in perm[:n_val]]
    tr_ds = [train_ds[i] for i in perm[n_val:]]
    n_feat = train_ds[0].x.shape[1]

    tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=True)
    va_dl = DataLoader(val_ds, batch_size=args.batch)
    te_dl = DataLoader(test_ds, batch_size=args.batch)

    class GraphDTA(nn.Module):
        def __init__(self, nf, dim, embed):
            super().__init__()
            def mlp(i, o):
                return nn.Sequential(nn.Linear(i, o), nn.ReLU(), nn.Linear(o, o))
            self.g1 = GINConv(mlp(nf, dim)); self.g2 = GINConv(mlp(dim, dim))
            self.g3 = GINConv(mlp(dim, dim)); self.g4 = GINConv(mlp(dim, dim))
            self.g5 = GINConv(mlp(dim, dim))
            self.bn = nn.ModuleList([nn.BatchNorm1d(dim) for _ in range(5)])
            self.fc_g = nn.Linear(dim, 128)
            self.emb = nn.Embedding(26, embed, padding_idx=0)
            self.pcnn = nn.Sequential(
                nn.Conv1d(embed, 32, 8), nn.ReLU(),
                nn.Conv1d(32, 64, 8), nn.ReLU(),
                nn.Conv1d(64, 96, 8), nn.ReLU(), nn.AdaptiveMaxPool1d(1))
            self.fc_p = nn.Linear(96, 128)
            self.head = nn.Sequential(nn.Linear(256, 1024), nn.ReLU(), nn.Dropout(0.2),
                                      nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.2),
                                      nn.Linear(512, 1))

        def forward(self, data):
            x, ei, b = data.x, data.edge_index, data.batch
            for g, bn in zip([self.g1, self.g2, self.g3, self.g4, self.g5], self.bn):
                x = torch.relu(bn(g(x, ei)))
            xg = torch.relu(self.fc_g(global_add_pool(x, b)))
            p = self.emb(data.target).transpose(1, 2)
            xp = torch.relu(self.fc_p(self.pcnn(p).squeeze(-1)))
            return self.head(torch.cat([xg, xp], 1)).squeeze(-1)

    model = GraphDTA(n_feat, args.dim, args.embed)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.MSELoss()
    nparam = sum(p.numel() for p in model.parameters())
    cap = args.time_cap_min * 60
    print(f"[3/4] Training GraphDTA ({nparam:,} params, cap {args.time_cap_min:.0f} min)")

    def evaluate(dl):
        model.eval(); P, T = [], []
        with torch.no_grad():
            for d in dl:
                P.append(model(d).numpy()); T.append(d.y.numpy())
        return np.concatenate(T), np.concatenate(P)

    best, best_state, wait = 1e9, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        for d in tr_dl:
            opt.zero_grad(); loss = lossf(model(d), d.y.view(-1))
            loss.backward(); opt.step()
        yv, pv = evaluate(va_dl); vmse = float(np.mean((yv - pv) ** 2))
        improved = vmse < best - 1e-4
        if improved:
            best, best_state, wait = vmse, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
        el = time.time() - t0
        if ep % 2 == 0 or ep == 1:
            yt, pt = evaluate(te_dl)
            print(f"      epoch {ep:3d} val_mse={vmse:.4f} best={best:.4f} "
                  f"test_CI={ci(yt,pt):.4f} test_mse={np.mean((yt-pt)**2):.4f} ({el:.0f}s)")
        if wait >= args.patience:
            print(f"      early stop at epoch {ep}"); break
        if el > cap:
            print(f"      time cap reached at epoch {ep}"); break

    if best_state:
        model.load_state_dict(best_state)
    yt, pt = evaluate(te_dl)
    mse = float(np.mean((yt - pt) ** 2))
    print("\n[4/4] Standard DAVIS benchmark test result")
    print("=" * 56)
    print(f"  GraphDTA (this run)  CI={ci(yt,pt):.4f}  MSE={mse:.4f}  "
          f"Pearson={pearsonr(yt,pt)[0]:.4f}")
    print("  SOTA on same benchmark: DeepDTA 0.878 | SAG-DTA 0.903 (CI)")
    print("=" * 56)
    print(f"  total time: {time.time()-t0:.0f}s")
    import pandas as pd
    pd.DataFrame({"y_true": yt, "y_pred": pt}).to_csv("predictions_graphdta_benchmark.csv", index=False)


if __name__ == "__main__":
    main()
