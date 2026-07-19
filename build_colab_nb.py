#!/usr/bin/env python3
"""Generate graphdta_colab.ipynb — a self-contained GPU Colab notebook."""
import json

pip = "!pip install -q torch-geometric rdkit\n"

train = r'''
# GraphDTA on the standard DAVIS benchmark (GPU). Self-downloads data; ~20-40 min on a T4.
import os, json, pickle, time, urllib.request
import numpy as np
import torch, torch.nn as nn
from scipy.stats import kendalltau, pearsonr
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_add_pool
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")  # silence harmless GetImplicitValence deprecation spam

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# ---- download the exact DeepDTA/SAG-DTA benchmark ----
B = "davis_bench"; os.makedirs(f"{B}/folds", exist_ok=True)
BASE = "https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/davis"
for f in ["ligands_can.txt", "proteins.txt", "Y", "folds/train_fold_setting1.txt", "folds/test_fold_setting1.txt"]:
    dst = f"{B}/{f}"
    if not os.path.exists(dst):
        urllib.request.urlretrieve(f"{BASE}/{f}", dst)
print("benchmark downloaded")

SEQVOC = "ABCDEFGHIKLMNOPQRSTUVWXYZ"; SEQDICT = {c: i+1 for i, c in enumerate(SEQVOC)}; MAX_SEQ = 1000
ATOMS = ['C','N','O','S','F','Si','P','Cl','Br','Mg','Na','Ca','Fe','As','Al','I','B','V','K','Tl','Yb',
         'Sb','Sn','Ag','Pd','Co','Se','Ti','Zn','H','Li','Ge','Cu','Au','Ni','Cd','In','Mn','Zr','Cr',
         'Pt','Hg','Pb','Unknown']
ok = lambda x, a: [x == e for e in a]
ok_unk = lambda x, a: [(x if x in a else a[-1]) == e for e in a]

def atom_features(atom):
    return np.array(ok_unk(atom.GetSymbol(), ATOMS) + ok(atom.GetDegree(), list(range(11)))
                    + ok_unk(atom.GetTotalNumHs(), list(range(11))) + ok_unk(atom.GetImplicitValence(), list(range(11)))
                    + [atom.GetIsAromatic()], dtype=np.float32)

def smile_to_graph(s):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(s)
    fs = [atom_features(a) for a in mol.GetAtoms()]; fs = [f/(f.sum()+1e-9) for f in fs]
    ed = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx(); ed += [[i, j], [j, i]]
    if not ed: ed = [[0, 0]]
    return np.array(fs, np.float32), np.array(ed, np.int64).T

def seq_cat(seq):
    v = np.zeros(MAX_SEQ, np.int64)
    for i, ch in enumerate(seq[:MAX_SEQ]): v[i] = SEQDICT.get(ch, 0)
    return v

lig = json.load(open(f"{B}/ligands_can.txt")); prot = json.load(open(f"{B}/proteins.txt"))
Y = np.array(pickle.load(open(f"{B}/Y", "rb"), encoding="latin1"), float)
trf = json.load(open(f"{B}/folds/train_fold_setting1.txt")); tef = json.load(open(f"{B}/folds/test_fold_setting1.txt"))
drugs = list(lig.values()); prots = list(prot.values()); pKd = -np.log10(Y/1e9)
rows, cols = np.where(~np.isnan(Y))
def pairs(idxs): return [(drugs[rows[k]], prots[cols[k]], float(pKd[rows[k], cols[k]])) for k in idxs]
train_pairs = pairs([i for f in trf for i in f]); test_pairs = pairs(list(tef))
print("train", len(train_pairs), "test", len(test_pairs))

gc = {s: smile_to_graph(s) for s in set(drugs)}
def make(ps):
    ds = []
    for smi, seq, y in ps:
        x, ei = gc[smi]
        d = Data(x=torch.tensor(x), edge_index=torch.tensor(ei), y=torch.tensor([y], dtype=torch.float))
        d.target = torch.tensor(seq_cat(seq), dtype=torch.long).view(1, -1); ds.append(d)
    return ds
np.random.seed(42); torch.manual_seed(42)
tr_all = make(train_pairs); te = make(test_pairs)
perm = np.random.permutation(len(tr_all)); nv = len(tr_all)//10
va = [tr_all[i] for i in perm[:nv]]; tr = [tr_all[i] for i in perm[nv:]]
nf = tr_all[0].x.shape[1]
tr_dl = DataLoader(tr, batch_size=512, shuffle=True); va_dl = DataLoader(va, batch_size=512); te_dl = DataLoader(te, batch_size=512)

class GraphDTA(nn.Module):
    def __init__(self, nf, dim=32, emb=128):
        super().__init__()
        m = lambda i, o: nn.Sequential(nn.Linear(i, o), nn.ReLU(), nn.Linear(o, o))
        self.g = nn.ModuleList([GINConv(m(nf, dim)), GINConv(m(dim, dim)), GINConv(m(dim, dim)),
                                GINConv(m(dim, dim)), GINConv(m(dim, dim))])
        self.bn = nn.ModuleList([nn.BatchNorm1d(dim) for _ in range(5)])
        self.fcg = nn.Linear(dim, 128); self.emb = nn.Embedding(26, emb, padding_idx=0)
        self.pc = nn.Sequential(nn.Conv1d(emb, 32, 8), nn.ReLU(), nn.Conv1d(32, 64, 8), nn.ReLU(),
                                nn.Conv1d(64, 96, 8), nn.ReLU(), nn.AdaptiveMaxPool1d(1))
        self.fcp = nn.Linear(96, 128)
        self.head = nn.Sequential(nn.Linear(256, 1024), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 1))
    def forward(self, data):
        x, ei, b = data.x, data.edge_index, data.batch
        for g, bn in zip(self.g, self.bn): x = torch.relu(bn(g(x, ei)))
        xg = torch.relu(self.fcg(global_add_pool(x, b)))
        p = self.emb(data.target).transpose(1, 2)
        xp = torch.relu(self.fcp(self.pc(p).squeeze(-1)))
        return self.head(torch.cat([xg, xp], 1)).squeeze(-1)

def ci(y, p):  # standard DTA concordance index (DeepDTA/GraphDTA/SAG-DTA convention)
    y = np.asarray(y, float); p = np.asarray(p, float); n = len(y)
    num = den = 0.0
    for s in range(0, n, 512):
        yi = y[s:s+512][:, None]; pi = p[s:s+512][:, None]
        g = yi > y[None, :]; den += g.sum()
        num += (((pi > p[None, :]) * 1.0 + (pi == p[None, :]) * 0.5) * g).sum()
    return float(num / den) if den else 0.0
model = GraphDTA(nf).to(device); opt = torch.optim.Adam(model.parameters(), lr=5e-4); lf = nn.MSELoss()
def ev(dl):
    model.eval(); P, T = [], []
    with torch.no_grad():
        for d in dl:
            d = d.to(device); P.append(model(d).cpu().numpy()); T.append(d.y.cpu().numpy())
    return np.concatenate(T), np.concatenate(P)

EPOCHS, PATIENCE = 1000, 30
best, bstate, wait, t0 = 1e9, None, 0, time.time()
for ep in range(1, EPOCHS + 1):
    model.train()
    for d in tr_dl:
        d = d.to(device); opt.zero_grad(); loss = lf(model(d), d.y.view(-1)); loss.backward(); opt.step()
    yv, pv = ev(va_dl); v = float(np.mean((yv - pv) ** 2))
    if v < best - 1e-4: best, bstate, wait = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
    else: wait += 1
    if ep % 10 == 0 or ep == 1:
        yt, pt = ev(te_dl); print(f"epoch {ep:4d} val_mse={v:.4f} best={best:.4f} test_CI={ci(yt,pt):.4f} ({time.time()-t0:.0f}s)")
    if wait >= PATIENCE: print("early stop", ep); break
if bstate: model.load_state_dict(bstate)
yt, pt = ev(te_dl); mse = float(np.mean((yt - pt) ** 2))
print("\n==== STANDARD DAVIS BENCHMARK (GPU) ====")
print(f"GraphDTA  CI={ci(yt,pt):.4f}  MSE={mse:.4f}  Pearson={pearsonr(yt,pt)[0]:.4f}")
print("SOTA same benchmark: DeepDTA 0.878 | SAG-DTA 0.903")
'''

md = ("# GraphDTA on DAVIS — GPU (Google Colab)\n\n"
      "**How to run:**\n"
      "1. Runtime -> Change runtime type -> Hardware accelerator = **T4 GPU** -> Save.\n"
      "2. Runtime -> **Run all** (or run each cell top to bottom).\n"
      "3. First cell installs packages (~1-2 min); second cell downloads the benchmark and trains "
      "(~20-40 min on a T4). The final CI/MSE prints at the bottom.\n\n"
      "No editing needed. Expected: CI in the ~0.87-0.90 range (vs SAG-DTA 0.903).")

def cell(src, kind="code"):
    lines = src.splitlines(keepends=True)
    c = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        c["execution_count"] = None; c["outputs"] = []
    return c

nb = {"cells": [cell(md, "markdown"), cell(pip), cell(train.lstrip("\n"))],
      "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}

with open("graphdta_colab.ipynb", "w") as fh:
    json.dump(nb, fh, indent=1)
print("wrote graphdta_colab.ipynb")
