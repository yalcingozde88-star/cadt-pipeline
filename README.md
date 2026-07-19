# CADT: a reproducible open-data ML pipeline for drug–target affinity, ADMET, and confidence-gated docking triage

This repository accompanies the *Pharmaceutics* manuscript *"Reproducible Machine
Learning for Drug–Target Affinity and ADMET Prediction with Confidence-Gated
Docking Triage."* It contains all source code, the exact Therapeutics Data Commons
(TDC) dataset identifiers and fixed split seeds, the trained-model settings, the
per-compound prediction files, and a pinned software environment, so that every
table and figure in the paper can be reproduced from scratch.

The pipeline is a fast, transparent, in-silico pre-screen to place **in front of**
structure-based simulation (docking / molecular dynamics / MM-PB(GB)SA):

1. **Rank** a compound library by predicted **binding affinity** (Morgan
   fingerprints + gradient boosting, with a compact CNN as a reference).
2. **Triage** by predicted **ADMET developability** and model confidence.
3. Commit expensive docking + MD only to the survivors.

The **CADT** cascade adds ensemble uncertainty, an applicability-domain check, and
a soft developability score to decide which compounds warrant docking.

> **No molecular docking is performed here.** CADT is evaluated *retrospectively*
> by treating each pair's measured affinity as the ground truth for whether it
> should have been docked, so reported reductions in docking load are projections,
> not measured wall-clock savings.

All concordance-index values use the **standard DTA concordance index**
(Gönen–Heller / Pahikkala), not the rescaled Kendall variant. See
[`CONFIG.md`](CONFIG.md) for the full record of datasets, seeds, and settings.

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate      # optional
python3 -m pip install -r requirements.txt              # pinned, Python 3.12
```

Pinned environment (`requirements.txt`): PyTDC 1.0.0, RDKit 2023.09.6, XGBoost
3.2.0, scikit-learn 1.2.2, PyTorch 2.6.0, NumPy 1.26.4, pandas 2.3.3, SciPy 1.17.1.
The first run downloads the raw TDC data into `./data/` (created automatically).

## Reproduce the manuscript

Run from the repository root; scripts read and write their CSVs here.

| # | Command | Produces | Manuscript element |
|---|---|---|---|
| 1 | `python3 multiseed.py --dataset DAVIS` | `multiseed_results.csv` | Table 2 — random & cold-target CI |
| 2 | `python3 coldrug_multiseed.py` | `coldrug_multiseed_results.csv` | Table 2 — cold-drug row (0.720 ± 0.029) |
| 3 | `python3 multiseed.py --dataset KIBA` | `kiba_multiseed_results.csv` | §3.1 — KIBA validation (0.839 / 0.727) |
| 4 | `python3 deepdta.py --epochs 25 --batch 512 --embed 96 --max_prot 800` | `cnn_multiseed_results.csv` | Table 2 — CNN row (0.830) |
| 5 | `python3 admet_panel.py` | `admet_results.csv` | Table 4, Figure 2 |
| 6 | `python3 novel_pipeline.py --split cold_split` | `cadt_decisions_DAVIS_cold_split.csv`, `cadt_summary_*` | Table 5, Figure 3 |
| 7 | `python3 revision_analysis.py` | ablation + censoring numbers | Table 6, Table 7, §3.1 censoring |
| 8 | `python3 censor_aware.py` | `censor_aware_results.csv` | §3.1 — AFT / uncensored-only |
| 9 | `python3 analysis.py` | `figures/calibration.png`, `figures/triage_operating_curve.png`, bootstrap CIs | Figures 4 & 5 |
| 10 | `python3 extra_figures.py` | `figures/dta_performance.png`, `figures/admet_panel.png` | Figures 1 & 2 |

The rendered figures shipped in [`figures/`](figures/) are the exact versions used
in the manuscript; step 9–10 regenerate them from the provided CSVs.

## Repository layout

```
.
├── CONFIG.md            # TDC dataset IDs, fixed seeds, model hyperparameters (start here)
├── requirements.txt     # pinned software environment
├── RESULTS.md           # headline numbers, reproduced from the raw CSVs
│
├── dti_baseline.py      # DTA: load → Morgan + AAC/DPC → XGBoost → standard-CI evaluation
├── multiseed.py         # 5-seed DTA (random + cold-target), DAVIS or KIBA
├── coldrug_multiseed.py # 5-seed cold-drug DTA
├── deepdta.py           # compact DeepDTA-style CNN (CPU, early-stopped)
├── admet_panel.py       # 8-endpoint ADMET panel with bootstrap CIs
├── novel_pipeline.py    # the CADT confidence-gated docking-triage cascade
├── analysis.py          # bootstrap CIs, calibration & triage-operating-curve figures
├── censor_aware.py      # AFT / uncensored-only censoring experiments
├── revision_analysis.py # component ablation + censoring-threshold sensitivity
├── extra_figures.py     # affinity (Fig 1) and ADMET (Fig 2) figures
├── graphdta.py, esm_dta.py, build_colab_nb.py, graphdta_colab.ipynb  # optional deep-learning extras (GPU)
│
├── predictions_DAVIS_xgb.csv, predictions_DAVIS_deepdta.csv   # per-pair predictions
├── predictions_graphdta_benchmark.csv
├── cadt_decisions_DAVIS_{random,cold_split,cold_drug}.csv     # per-pair CADT routing decisions
├── cadt_summary_DAVIS_{random,cold_split,cold_drug}.csv       # CADT stage summaries
├── multiseed_*.csv, coldrug_*.csv, kiba_*.csv, cnn_*.csv      # DTA metric tables
├── admet_results.csv, censor_aware_results.csv               # ADMET & censoring tables
└── figures/             # the five manuscript figures (PNG)
```

## Data provenance and licence

All datasets are redistributed by TDC under their original open licences and are
downloaded at run time; none are re-hosted here. The code in this repository is
released under the MIT Licence ([`LICENSE`](LICENSE)). If you use it, please cite
the manuscript and the underlying TDC, DAVIS, and KIBA sources (see
[`CITATION.cff`](CITATION.cff) and `CONFIG.md`).
