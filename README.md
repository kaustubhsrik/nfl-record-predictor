# NFL Regular-Season Win Predictor

A leakage-free machine learning pipeline that predicts NFL regular-season win totals prior to Week 1 using a rolling 3-year window of play-by-play efficiency, scoring, turnover, schedule, quarterback change, coaching turnover, and market power rating metrics (`1999–2025`).

---

## Overview

Predicting single-season NFL records before Week 1 is a noisy regression problem because the season is only 16–17 games long and outcomes are heavily influenced by unforeseeable in-season injuries and one-score games. This project pulls and cleans 27 seasons of play-by-play (~858,000 plays) and schedule data (6,967 games) via [`nfl_data_py`](https://github.com/nflverse/nfl_data_py), constructs 24 rolling 3-year $\rightarrow$ 1-year windows (`1999–2001 -> 2002` through `2022–2024 -> 2025`), and compares two regression architectures:

1. **Multiple Linear Regression**
   - *Baseline Linear Regression*: 4 unweighted 3-year average features predicting raw wins.
   - *Enhanced Linear Regression*: 11 recency-weighted and era-normalized features predicting win percentage, calibrated with nested-CV Reduced Major Axis (RMA) dispersion scaling ($\gamma = 1.10$).
2. **Tuned Random Forest Regressor**
   - Regularized tree depth (`max_depth=4`, `min_samples_leaf=5`) and dispersion $\gamma$ selected strictly inside training windows via Leave-One-Window-Out cross-validation to prevent small-sample overfitting and test leakage.

---

## Feature Engineering

For each rolling window $(t-3, t-2, t-1) \rightarrow t$, play-by-play noise (penalties, QB kneel-downs, and spikes) is filtered out and relocated franchises (`OAK -> LV`, `SD -> LAC`, `STL -> LA`, `WAS -> WSH`) are standardized. Annual metrics are aggregated with recency weights $(0.10, 0.20, 0.70)$:

| Feature | Plain-English Description |
| :--- | :--- |
| `off_epa_weighted` | **Offensive EPA/play**: average expected points gained per offensive play relative to league average |
| `def_epa_weighted` | **Defensive EPA/play**: average expected points allowed per defensive play (lower is better) |
| `pythag_win_pct_weighted` | **Pythagorean Win %**: expected win rate from total points scored vs. allowed ($PF^{2.37} / (PF^{2.37} + PA^{2.37})$) |
| `turnover_margin_pg_weighted` | **Turnover Margin/game**: takeaways forced minus turnovers committed per game |
| `overperformance_luck_y1` | **Close-Game Luck**: prior-season actual win % minus Pythagorean win % (captures regression to the mean) |
| `late_pd_pg_y1` | **Late-Season Form**: point differential per game in Weeks $\ge 10$ of season $t-1$ |
| `qb_upgrade_pd_delta` | **QB Change Delta**: Empirical Bayes shrunk prior point differential of the incoming Week 1 starter minus the outgoing starter |
| `new_head_coach` | **Head-Coach Turnover**: binary indicator (`1.0` if Week 1 head coach changed from season $t-1$, else `0.0`) |
| `target_sos_pythag` | **Strength of Schedule**: average prior-window Pythagorean win % of season-$t$ opponents |
| `market_srs_weighted` | **Market Power Rating (SRS)**: average point spread adjusted iteratively for opponent strength |
| `preseason_wk1_rating` | **Pre-Season Opening Rating**: Week 1 opening line anchored to the opponent's prior-window rating |

---

## Results Summary

> **Primary Metrics:** Models are evaluated primarily by **Mean Absolute Error (MAE in wins)** and **$R^2$ (variance explained)**. We also report **Schedule-Normalized Accuracy** ($\mathrm{Acc} = (1 - |\hat{W} - W|/G) \times 100\%$, where $G$ is games played) and **2nd-Degree Floor–Ceiling Range Accuracy** as secondary metrics.

### 1. Walk-Forward Expanding-Window Backtest & Feature Ablation (21 Seasons, 2005–2025)
Models are trained strictly on prior historical windows (with in-fold median imputation and nested CV for $\gamma$) and evaluated out-of-sample across **672 team-seasons**:

| Model / Ablation (672 Out-of-Sample Team-Seasons) | Overall MAE (Wins) $\downarrow$ | Overall $R^2$ $\uparrow$ | Within $\pm 2$ Wins (%) | .500+ Record Acc (%) | Norm Acc (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline MLR (4 Unweighted Features)** | 2.408 | 0.143 | 55.7% | 61.8% | 85.16% |
| **On-Field Enhanced MLR (9 Stats, No Market)** | 2.383 | 0.154 | 57.3% | **65.6%** | 85.31% |
| **On-Field Tuned RF (9 Stats, No Market)** | 2.408 | 0.144 | 56.7% | 65.5% | 85.16% |
| **Full Enhanced MLR (11 Features + Market)** | **2.311** | **0.189** | 59.2% | 63.8% | **85.76%** |
| **Full Tuned RF (11 Features + Market)** | 2.338 | 0.176 | **59.7%** | 65.3% | 85.59% |

* **95% Paired-Bootstrap CIs on Walk-Forward MAE Reduction**:
  * Baseline $\rightarrow$ On-Field MLR: `+0.025 wins` `[95% CI: -0.028, +0.080]`
  * Baseline $\rightarrow$ Full MLR: **`+0.097 wins`** `[95% CI: +0.021, +0.173]` *(statistically significant)*
  * On-Field $\rightarrow$ Full MLR: **`+0.072 wins`** `[95% CI: +0.014, +0.129]` *(statistically significant)*
* **Peak Single Season (`2018-2020 -> 2021`)**: Random Forest reached **1.761 MAE ($R^2 = 0.435$, 89.6% Norm Acc)** and Enhanced MLR reached **1.796 MAE ($R^2 = 0.413$, 89.4% Norm Acc)**.

### 2. Held-Out Multi-Era Test Windows: Vegas Comparison & 3–4G Floor–Ceiling Bands
All 24 windows are partitioned into 19 training windows and 5 held-out test seasons across different NFL eras. Using the tree-level spread across the 300 Random Forest trees, the pipeline also computes a tight 3-to-4 game **[Floor – Ceiling]** window per team:

| Held-Out Test Window | Vegas MAE ($R^2$) | Enhanced LR MAE ($R^2$) | Random Forest MAE ($R^2$) | LR Norm Acc (%) | 2nd-Deg Range Acc (%) | Teams in 3–4G Band (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2002-2004 -> 2005`** | 2.740 (0.167) | 2.807 (0.108) | **2.662** (**0.159**) | 82.5% | 91.4% | 31.2% |
| **`2007-2009 -> 2010`** | **2.176** (**0.161**) | 2.344 (0.118) | 2.218 (0.126) | 85.4% | 93.4% | 46.9% |
| **`2011-2013 -> 2014`** | 2.126 (0.324) | **2.037** (**0.402**) | 2.076 (0.379) | **87.3%** | **96.5%** | **65.6%** |
| **`2014-2016 -> 2017`** | **2.062** (**0.381**) | 2.067 (0.341) | 2.180 (0.316) | 87.1% | 94.9% | 56.2% |
| **`2022-2024 -> 2025`** | **2.671** (**0.057**) | 2.716 (0.052) | 2.821 (0.048) | 84.0% | 91.9% | 43.8% |

---

## Diagnostic Visualizations

### Pure Single-Season Expected vs. Actual Wins (2014 & 2025)
![Expected vs. Actual Wins Scatter Plot](plots/actual_vs_predicted_scatter.png)

### Vegas vs. Model & 2nd-Degree Floor–Ceiling Accuracy Comparison
![Vegas vs. Model Comparison](plots/vegas_vs_model_comparison.png)

### 2025 Team-by-Team Expected vs. Actual Wins, Vegas & Floor–Ceiling Band
![2025 Team-by-Team Residual Dumbbell Chart](plots/prediction_error_residuals.png)

### Random Forest Feature Importance
![Random Forest Feature Importance](plots/rf_feature_importance.png)

---

## Project Structure

```text
nfl-record-predictor/
├── nfl_win_projector.py               # Main data pipeline, feature engineering, nested CV, ablation & plotting
├── requirements.txt                   # Python package specifications
├── .cache/                            # Local Parquet dataset cache (1999-2025 PBP, schedules & 32 team logos)
├── plots/                             # Generated evaluation plots & step-by-step execution snapshots
│   ├── actual_vs_predicted_scatter.png
│   ├── prediction_error_residuals.png
│   ├── vegas_vs_model_comparison.png
│   ├── rf_feature_importance.png
│   ├── demo_step1_pipeline_run.png
│   └── demo_step2_projections_output.png
└── README.md
```

---

## Technical Specifications

* **Language**: Python `3.10+` (tested on Python `3.11–3.15` on macOS / Linux / Windows)
* **Core Libraries**:
  * `pandas >= 2.0.0`, `numpy >= 1.24.0` (tabular aggregation & vectorized Simple Rating System)
  * `scikit-learn >= 1.2.0` (`LinearRegression`, `RandomForestRegressor`, `LeaveOneGroupOut`, `SimpleImputer`, `StandardScaler`, `Pipeline`)
  * `matplotlib >= 3.7.0` (team-logo scatter, dumbbell, feature importance, and Vegas comparison figures)
  * `nfl_data_py == 0.3.2`, `fastparquet >= 2024.2.0` (nflverse play-by-play & schedule extraction / Parquet I/O)
* **Dataset**:
  * Included directly inside `.cache/` (~40 MB across 27 cleaned regular-season play-by-play Parquet files `pbp_clean_1999.parquet`–`pbp_clean_2025.parquet`, `schedules_all.parquet`, and 32 official team logos in `.cache/logos/`), so the entire pipeline runs **offline in ~8–10 seconds** with zero external downloads required.
  * If `.cache/` is deleted, running `nfl_win_projector.py` automatically re-fetches and rebuilds all datasets from the public [nflverse data repository](https://github.com/nflverse/nflverse-data/releases).
* **Hardware & Runtime**: Any standard laptop CPU (4+ GB RAM); full 4-stage execution + plot generation completes in **~8–12 seconds** from cached Parquet files (`random_state=42` fixed for exact bit-for-bit reproducibility).

---

## Step-by-Step Instructions to Run & Reproduce Results (Demo)

### Step 1: Set Up Environment & Install Dependencies
From the project root directory (`nfl-record-predictor/`), create an optional virtual environment and install all required packages:

```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Run the Full Pipeline (`nfl_win_projector.py`)
Execute the single self-contained script to run all four stages (Stage 1: 21-Season Walk-Forward Backtest & Feature Ablation with 95% Bootstrap CIs; Stage 2: 19-Window Nested Leave-One-Window-Out CV; Stage 3: Multi-Era Held-Out Test Windows vs. Las Vegas; Stage 4: 2026 Regular-Season Projections) and regenerate all plots in `plots/`:

```bash
python3 nfl_win_projector.py
```

#### Demo Snapshot 1 — Installing Dependencies & Running Stages 1–2 (Walk-Forward, Ablation & Nested CV)
![Step 1 and 2 Pipeline Execution Demo](plots/demo_step1_pipeline_run.png)

#### Demo Snapshot 2 — Stage 3 Vegas Benchmark, Stage 4 2026 Projections & Plot Export
![Step 3 and 4 Projections and Plot Output Demo](plots/demo_step2_projections_output.png)

### Step 3: Customize Test Eras (Optional)
To evaluate on different historical 3-year $\rightarrow$ 1-year windows, edit `TEST_WINDOWS` near the top of `nfl_win_projector.py` (all remaining windows automatically form the training set) and re-run `python3 nfl_win_projector.py`.
