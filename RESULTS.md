# Results summary

Headline numbers, all held-out **test-set** scores on openly licensed TDC data.
Every value is reproduced by the scripts in this repository from the CSVs provided
here; concordance index (CI) is the **standard DTA concordance index**
(Gönen–Heller / Pahikkala). Reproduce any row with the command in the last column
(see [`README.md`](README.md) for full options).

## 1. Drug–target binding affinity — DAVIS kinase panel (pKd scale)
25,772 pairs · 68 inhibitors · 379 kinases · 7:1:2 split · mean ± 95 % CI over 5 seeds.

| Model | Split | CI ↑ | Pearson ↑ | RMSE ↓ | Reproduce |
|---|---|---|---|---|---|
| Morgan + gradient boosting | random | **0.866 ± 0.006** | 0.757 ± 0.013 | 0.539 ± 0.014 | `multiseed.py` |
| Morgan + gradient boosting | cold-target | 0.813 ± 0.010 | 0.627 ± 0.033 | 0.650 ± 0.058 | `multiseed.py` |
| Morgan + gradient boosting | cold-drug | 0.720 ± 0.029 | 0.466 ± 0.080 | 0.798 ± 0.103 | `coldrug_multiseed.py` |
| Convolutional network (25 ep, CPU) | random | 0.830 ± 0.011 | 0.670 ± 0.030 | 0.612 ± 0.025 | `deepdta.py` |

- Performance degrades monotonically random → cold-target → cold-drug: the honest
  cost of generalising to unseen proteins, then unseen drugs.
- The compact CNN did **not** beat the fingerprint baseline within a CPU budget;
  for a cheap pre-screen, the transparent model is preferable.
- **Censoring:** ~72 % of DAVIS labels sit at the 10,000 nM (pKd = 5) cap. On the
  uncensored pairs only, CI falls to 0.71 / 0.64 / 0.52. Censor-aware training
  (AFT) and uncensored-only training do not improve this (`censor_aware.py`): the
  ~0.70 ceiling reflects the 2D representation, not the censoring loss.

## 2. External validation — KIBA
2068 compounds · 229 kinases (~30× the DAVIS drug space). `multiseed.py --dataset KIBA`

| Split | CI ↑ |
|---|---|
| random | 0.839 ± 0.002 |
| cold-target | 0.727 ± 0.023 |

Reproduces the DAVIS pattern on a chemically broader set.

## 3. ADMET developability panel (Morgan + gradient boosting, scaffold split)
`admet_panel.py` → `admet_results.csv` (bootstrap 95 % CIs)

| Endpoint | Type | Primary metric | n_test |
|---|---|---|---|
| P-glycoprotein inhibition | clf | AUROC **0.914** [0.875, 0.946] | 245 |
| Blood–brain barrier | clf | AUROC 0.879 [0.836, 0.918] | 406 |
| CYP3A4 inhibition | clf | AUROC 0.870 [0.857, 0.884] | 2467 |
| hERG cardiotoxicity | clf | AUROC 0.749 [0.635, 0.855] | 132 |
| Oral bioavailability | clf | AUROC 0.649 [0.536, 0.748] | 128 |
| Aqueous solubility (logS) | reg | Spearman 0.691 [0.664, 0.717] | 1997 |
| Lipophilicity (logD) | reg | Spearman 0.675 [0.632, 0.715] | 840 |
| Caco-2 permeability | reg | Spearman 0.587 [0.463, 0.690] | 182 |

## 4. CADT confidence-gated docking triage
`novel_pipeline.py --split cold_split` (DAVIS cold-target, 5168 pairs, 318 actives at pKd ≥ 7)

| Stage | Docked | Load | Active recall | EF |
|---|---|---|---|---|
| Dock everything (reference) | 5168 | 100 % | 1.000 | 1.00 |
| CADT affinity-confidence gate | 710 | 13.7 % | 0.610 | 4.44 |

- On the random split the same gate keeps 84.8 % of strong binders at an 85.2 %
  load cut (EF 5.72): the cascade degrades gracefully to the cold-target regime.
- **Ablation** (`revision_analysis.py`): triage is driven mainly by predicted
  affinity; the uncertainty and applicability-domain terms match affinity-only
  ranking except under drug-distribution shift (cold-drug), where the
  applicability-domain gate flags 64 % (3411/5306) of pairs out-of-domain and the
  cascade abstains to docking — an abstention mechanism, not an accuracy gain.
- **Uncertainty is calibrated:** Spearman(σ, |error|) = 0.61 / 0.57 / 0.35
  (random / cold-target / cold-drug); error rises monotonically across σ deciles.
- **Soft > hard ADMET:** a hard ADMET filter discards potent binders (on cold-drug
  it de-enriches, EF 0.54); developability is better applied as a soft re-ranking
  flag than a hard cut-off.

## How it fits together
A two-stage in-silico pre-screen in front of docking/MD: **rank by predicted
affinity → triage by predicted ADMET and confidence → dock + MD + MM-PB(GB)SA only
the survivors.** No docking is performed in this repository; the triage is
evaluated retrospectively against measured affinities.
