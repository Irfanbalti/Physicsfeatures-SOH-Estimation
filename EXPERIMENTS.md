# Manuscript Artifact Reproduction Map

All commands are run from the repository root. Training commands generate local result states under `OUT_DIR` / `ANALYSIS_DIR`; analysis and figure commands read those saved states without hard-coded paper metrics.

Internal split IDs **`100`** and **`103`** correspond to **Split 1** and **Split 2** in the manuscript (*"Physics-Guided Laboratory-to-Field Transfer for Electric Vehicle Battery Pack State-of-Health Estimation with Limited Labeled Vehicles"*).

## Manuscript Tables and Analyses

Tables 1–7, A.1–A.3, and A.5 summarize dataset partitions, feature definitions, token structure, model configurations, and supervision protocols directly from the data pipeline and architecture specifications. Experimental results map as follows:

| Manuscript artifact | Training / source command | Analysis / export command | Principal local outputs |
|---|---|---|---|
| **Table 8** (`tab:ablation`): Input-token ablation | `python run_experiments.py input-ablation` | `python run_experiments.py input-ablation-report` | `ablation_inputs_summary.csv`, `ablation_rmse_mae.csv` |
| **Table 9** (`tab:controlled_base`): Base 2×2 factorial ablation | `python run_experiments.py 2x2` | `python run_experiments.py analyze-robustness` | `ablation2x2_ds*_s*.pkl`, `per_run_metrics.csv` |
| **Table 10** (`tab:comparison`): Master comparison (`nr`, `r`, `pt`, `pp`, `pp_pt`, `GCNN`, `GPR`, mean) | `main`; `literature-baselines` | `result-tables`; `literature-baselines-report` | `main_results_rmse_mae.csv`, `ev_transformer_r4_summary.csv` |
| **Table 11** (`tab:k1_unified`): Exhaustive & strict `k=1` (`pp`, `pp_pt`) | `pp-exhaustive`; `pp-strict` | `analyze-pp-exhaustive`; `analyze-pp-strict` | `pp_exhaustive_summary.csv`, `pp_strict_summary.csv` |
| **Table 12** (`tab:paired_uncertainty`): 95% cluster-bootstrap CIs (`pp_pt` minus `pp`) | `pp-exhaustive`; `pp-strict` | `analyze-pp-exhaustive`; `analyze-pp-strict` | `pp_exhaustive_vehicle_metrics.csv`, `pp_strict_paired_summary.csv` |
| **Table A.4** (`tab:controlled_pp`): Split-by-split `pp` vs `pp_pt` at `k=all` | `python run_experiments.py pp-controlled` | `python run_experiments.py analyze-robustness` | `pp_controlled_ds*_s*.pkl`, `per_run_metrics.csv` |
| **Table A.6** (`tab:paired_gcnn`): Paired `pp_pt` vs `GCNN` (144 matched runs) | `python run_experiments.py literature-baselines` | `python run_experiments.py literature-baselines-report` | `ev_transformer_r4_ds*_s*.pkl`, `ev_transformer_r4_summary.csv` |
| **Table A.7** (`tab:diagnostic`): Diagnostic test vehicles (median / 90th pct.) | `python run_experiments.py pp-controlled` | `python run_experiments.py diagnostics` | Selected vehicle IDs and MAEs printed |
| **Table A.8** (`tab:selected_vehicle_coverage`): Eligible `k=1` supervision coverage | `pp-exhaustive`; `pp-strict` | `python run_experiments.py analyze-history` | `pp_k1_selected_vehicle_history.csv` |
| **Table A.9** (`tab:stratified_counts`): Operating-condition stratum counts | `python run_experiments.py pp-controlled` | `python run_experiments.py analyze-stratified` | `pp_stratified_session_results.csv`, `pp_stratified_summary.csv` |
| **Sec. 4.6**: Input-reliance analysis | `python run_experiments.py input-removal` | `python run_experiments.py analyze-robustness` | `leakage_ds*_s*.pkl`, `per_run_metrics.csv` |
| **Sec. 4.6**: Runtime / inference timing benchmark | `python run_experiments.py pp-timing` | printed table | `pp_timing_benchmark.csv` |

## Manuscript and Supplementary Figures

| Figure | Required source state | Command | Principal local PNG outputs |
|---|---|---|---|
| **Fig. 1** (`fig:distributions`): Operating density distributions | Cached lab/field data | `python run_experiments.py fig-distributions` | `figC_distributions_[a-c].png`, legend |
| **Fig. 2** (`fig:physics`): Physics slopes & $\rho$ vs SOH | Cached lab/field data | `python run_experiments.py fig-distributions` | `figD_physics_features_[a-d].png` |
| **Fig. 3** (`fig:pipeline`): Transfer framework schematic | — | `python run_experiments.py fig-schematics` | `fig_pipeline.png` |
| **Fig. 4** (`fig:architecture`): 21-token transformer architecture | — | `python run_experiments.py fig-schematics` | `fig_architecture.png` |
| **Fig. 5** (`fig:motivation`): D1 signals & session $\rho_{\mathrm{sess}}$ correlation | `main` run | `python run_experiments.py fig-motivation` | `fig1_data_motivation_[a,b,f,g].png` |
| **Fig. 6** (`fig:ablation`): Token ablation, lab-law baseline, per-vehicle RMSE | `input-ablation` + `main` | `python run_experiments.py fig-ablation` | `fig5_ablation_physics_[a-h].png`, legend |
| **Fig. 7** (`fig:main`): Five-arm few-shot & full-budget benchmark | `main` run | `python run_experiments.py fig-main` | `fig2_main_results_[a-i].png`, legend |
| **Fig. 8** (`fig:diagnostic_s1`): Diagnostic vehicles, Split 1 (`pp_pt`, `k=all`) | `pp-controlled` | `python run_experiments.py diagnostics` | `fig_pp_diagnostics_s1_[a-h].png`, legend |
| **Fig. S1** (`fig:quality`): Prediction quality (`r` arm) | `main` run | `python run_experiments.py fig-quality` | `fig3_prediction_quality_[a-i].png`, legend |
| **Fig. S2** (`fig:external`): Reimplemented baseline comparison | `literature-baselines` | `python run_experiments.py fig-external` | `fig4_external_comparison_[a-f].png`, legend |
| **Fig. S3** (`fig:mae`): Supplementary MAE & error distributions | `main` run | `python run_experiments.py fig-mae` | `fig6_mae_supplementary_[a-h].png`, legend |
| **Fig. S4** (`fig:diagnostic_s2`): Diagnostic vehicles, Split 2 (`pp_pt`, `k=all`) | `pp-controlled` | `python run_experiments.py diagnostics` | `fig_pp_diagnostics_s2_[a-h].png`, legend |

## Additional / Optional CLI Utilities

The following jobs are retained in `run_experiments.py` for supplementary inspection and pipeline compatibility, though they are not displayed as standalone figures or tables in the current manuscript:

- `exhaustive-base`, `strict-base`, `summarize-strict-base`: Single-vehicle evaluations on the base BiLSTM backbone.
- `fig-tokens`: Separate token-construction illustration panels (`figB_token_construction_*.png`).
- `fig-trajectory`: Supplementary trajectory panels (`fig7_trajectory_*.png`).
- `fig_batches.png`: Additional schematic written alongside `fig-schematics`.
- `paper-checks`: Prints verification summaries computed from saved result states.

## Standard Reproduction Workflow

### 1. Data Preprocessing

```bash
RAW_EV_DIR=/path/to/EVBattery EV_DIR=./data/ev_cache RAW_DATASETS=1,2 python run_experiments.py prepare-field-cache
TJU_DIR=/path/to/TJU_datasets LAB_NPZ=./data/tju_snippets.npz python run_experiments.py prepare-lab-cache
```

The field cache builder uses `stride=1` (`CACHE_STRIDE=1`); paper experiments evaluate datasets 1 (D1) and 2 (D2). The laboratory builder processes the Tongji domains (domains `0/1/2`, nominal capacities `3.5/3.5/2.5` Ah, 6 snippets/cycle) into a compressed NPZ; training loaders select the NCM subset (`3.5` Ah, 55 cells, 100,000-snippet pool).

### 2. Main Benchmark

```bash
DATASETS=1,2 SPLITS=100,103 ARMS=nr,r,pt,pp,pp_pt KS=1,3,10,30,all LAW=1 python run_experiments.py main
```

### 3. Reimplemented GCNN and GPR Baselines

```bash
python run_experiments.py literature-baselines
python run_experiments.py literature-baselines-report
```

## Output Directories and Naming Compatibility

- `OUT_DIR`: Main benchmark, baseline, and input-ablation states and CSV tables.
- `ANALYSIS_DIR`: Controlled, exhaustive, strict, stratified, timing, and diagnostic outputs.
- `FIG_DIR`: Separate-panel PNG figures and shared legend strips.

Saved-result readers keep all stored predictions untouched and recognize earlier local `ev*` and `_nr_r_pt` naming conventions in memory.
