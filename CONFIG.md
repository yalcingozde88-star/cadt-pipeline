# Datasets, splits, and model settings

Every number in the manuscript is produced by the scripts in this repository from
the settings recorded here. All data are pulled at run time from the
**Therapeutics Data Commons (TDC / `PyTDC`)** interface (<https://tdcommons.ai>);
nothing is re-curated by hand. The first run of any script downloads and caches the
raw data into `./data/`.

## 1. TDC dataset identifiers

### Drug–target affinity (`tdc.multi_pred.DTI`)
| Role | TDC name | Content |
|---|---|---|
| Primary benchmark | `DAVIS` | 25,772 pairs, 68 kinase inhibitors × 379 kinases (Kd → pKd) |
| External validation | `KIBA` | 118,254 pairs, 2068 compounds × 229 kinases (KIBA score) |

Affinities are put on the log scale with TDC's `convert_to_log(form="binding")`.

### ADMET developability (`tdc.single_pred.ADME` / `tdc.single_pred.Tox`)
| Endpoint | TDC name | Loader | Task |
|---|---|---|---|
| Aqueous solubility | `Solubility_AqSolDB` | ADME | regression |
| Lipophilicity | `Lipophilicity_AstraZeneca` | ADME | regression |
| Caco-2 permeability | `Caco2_Wang` | ADME | regression |
| Blood–brain barrier | `BBB_Martins` | ADME | classification |
| P-glycoprotein inhibition | `Pgp_Broccatelli` | ADME | classification |
| Oral bioavailability | `Bioavailability_Ma` | ADME | classification |
| CYP3A4 inhibition | `CYP3A4_Veith` | ADME | classification |
| hERG cardiotoxicity | `hERG` | Tox | classification |

## 2. Splits and fixed seeds

Splits come from TDC's own `get_split()`; only the seed and method vary.

| Protocol | TDC call | Seeds |
|---|---|---|
| Random (interpolation) | `get_split(method="random", seed=s)` | `s = 1, 2, 3, 4, 5` |
| Cold-target (unseen protein) | `get_split(method="cold_split", column_name="Target", seed=s)` | `s = 1, 2, 3, 4, 5` |
| Cold-drug (unseen drug) | `get_split(method="cold_split", column_name="Drug", seed=s)` | `s = 1, 2, 3, 4, 5` |
| ADMET | `get_split(method="scaffold", seed=seed)` | scaffold split |

The random and cold-target/cold-drug protocols share the **same five seeds
(1–5)**, so within-protocol comparisons are paired. Multi-seed results are reported
as mean ± 95 % confidence interval; per-prediction intervals are 1000-sample
bootstraps (`analysis.py`).

## 3. Molecular representation
- **Drugs:** Morgan / ECFP fingerprints, **radius 2, 1024 bits** (RDKit).
- **Proteins:** 420-dim descriptor = amino-acid composition (20) + dipeptide
  composition (400). Each unique drug/protein is featurized once and reused.

## 4. Model settings (fixed a priori, identical across all splits and seeds)

### Gradient boosting (affinity + ADMET), XGBoost
```
n_estimators = 600      max_depth = 8        learning_rate = 0.05
subsample = 0.8         colsample_bytree = 0.8   tree_method = "hist"
```
Used as a regressor (affinity, continuous ADMET) or classifier (binary ADMET).
Hyperparameters were never tuned per split, precluding selection bias.

### Compact DeepDTA-style CNN (`deepdta.py`)
Character-level SMILES + sequence embeddings → three stacked 1-D convolutions →
global max-pool → 3-layer dense head; MSE loss, CPU, early stopping. Manuscript run:
`--epochs 25 --batch 512 --embed 96 --max_prot 800`, five seeds.

### CADT triage cascade (`novel_pipeline.py`)
```
active threshold  active_thr = 7.0   (pKd ≥ 7, i.e. Kd ≤ 100 nM)
confident-weak    tau = 6.0, kappa = 1.0   → reject if (mu + kappa*sigma) < tau AND in-domain
applicability     ad_tani = 0.30   (drug max-Tanimoto floor to training drugs)
domain            ad_cos  = 0.60   (protein max-cosine floor to training targets)
soft ADMET        herg_thr = 0.50, sol_thr = -6.0
ensemble          5 gradient-boosted regressors (row/column subsampling) → mu, sigma
```
No molecular docking is performed: the cascade is a retrospective pre-docking
prioritisation, evaluated by treating each pair's measured affinity as the ground
truth for whether it should have been docked.

## 5. Metric note
All concordance-index (CI) values use the **standard DTA concordance index**
(Gönen–Heller / Pahikkala; the metric DeepDTA/GraphDTA/SAG-DTA report): over all
test pairs with differing labels, the fraction whose predicted order is correct,
prediction ties counting one half. This is **not** the rescaled Kendall
`(τ+1)/2`, which understates ranking on the heavily censored DAVIS labels by ≈0.10.
