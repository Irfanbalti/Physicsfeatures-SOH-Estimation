# Physics-Guided Laboratory-to-Field Transfer for Electric Vehicle Battery Pack State-of-Health Estimation with Limited Labeled Vehicles

Reproduction code for the manuscript:

> **Irfan Hussain, Xiaoyuan Zhang\*, Saba Batool, Jingjie Zhao, Xiang Li, and Sawadogo Ahmed.**  
> *Physics-Guided Laboratory-to-Field Transfer for Electric Vehicle Battery Pack State-of-Health Estimation with Limited Labeled Vehicles.*  
> School of Electrical Engineering, Henan University of Technology, Zhengzhou, China.  
> Manuscript prepared for submission to *Energy* (Elsevier).

Public repository: <https://github.com/Irfanbalti/Physicsfeatures-SOH-Estimation>

## Overview

This repository provides the data-preparation pipeline, physics-guided transformer models, reimplemented literature baselines (`GCNN` and `GPR`), ablation studies, restricted-supervision protocols, operating-condition stratification, and plotting utilities used in the manuscript. It does not redistribute raw datasets, trained model weights, cached arrays, or saved prediction files.

### Model Arms

- **Base BiLSTM backbone (21 tokens, 73,922 parameters):**
  - `nr`: Field-only without laboratory reference feature $\rho$ (masked in training and testing).
  - `r`: Field-only with laboratory-derived slope ratio $\rho$.
  - `pt`: Two-stage transfer (6 fixed epochs of laboratory pre-training with field-only tokens masked, followed by end-to-end field fine-tuning; no joint source–target optimization or domain-alignment loss).
- **Joint-snippet time-transformer backbone (15 tokens, 75,782 parameters, physics-correlation regularizer $\lambda_{\mathrm{phys}} = 0.03$):**
  - `pp`: Field-only with $\rho$ and batch-level Pearson correlation regularization.
  - `pp_pt`: Laboratory pre-training followed by field fine-tuning with $\rho$ and physics-correlation regularization.
- **Reimplemented baselines (shared vehicle splits, budgets, validation, and session filtering):**
  - `GCNN`: Gated 1D convolutional network (76,513 parameters; Lu et al., 2024, *eTransportation* 22, 100361). Field-only results are reported in Table 10; a zero-padded pre-trained variant is also included.
  - `GPR`: Gaussian process regression over the 13 standardized scalar features using an isotropic constant-scaled RBF plus white-noise kernel, capped at 5,000 seeded snippets per run (Li et al., 2020, *Energy* 190, 116467).
- **Training objective and session aggregation:** Networks are trained with a heteroscedastic Gaussian negative log-likelihood (NLL) loss in standardized SOH space. Session-level predictions are computed by ordinary equal-weight averaging over valid in-band snippets ($3.75 \le \bar v < 4.10$ V with finite positive $\rho_n$), retaining sessions with at least 3 valid snippets.

All paper artifacts and exact CLI commands are mapped in [EXPERIMENTS.md](EXPERIMENTS.md).

## Repository Layout

```text
.
├── LICENSE                         # MIT License (code only)
├── README.md                       # Project overview and usage instructions
├── EXPERIMENTS.md                  # Manuscript table/figure-to-command map
├── requirements.txt                # Python package dependencies
├── config.example.sh               # Example environment configuration
├── run_experiments.py              # Command-line entry point for all jobs
├── data/
│   └── README.md                   # Local cache schema documentation
└── src/
    ├── prepare_data.py             # Raw EVBattery and TJU cache generation
    ├── physics_guided_transformer.py # Data pipeline, base models, training, evaluation
    ├── literature_baselines.py     # Reimplemented GCNN and GPR baselines
    ├── input_ablation.py           # Waveform, physics, and pack token-group ablation
    ├── controlled_ablations.py     # Base 2x2 factorial ablation, PP controlled arms, input removal
    ├── pp_model.py                 # Joint-snippet time-transformer (pp / pp_pt) module
    ├── restricted_supervision.py   # Exhaustive and strict single-vehicle (k=1) protocols
    ├── result_tables.py            # Saved-state RMSE/MAE table export
    ├── analysis_outputs.py         # Restricted-supervision, coverage, and stratified CSV outputs
    ├── paper_figures.py            # Shared panel/legend utilities and result loaders
    ├── figure_jobs.py              # Manuscript and supplementary figure generators
    └── diagnostics.py              # Diagnostic vehicle trajectories and signed-error panels
```

The source modules share a single runtime namespace managed by `run_experiments.py`, which exposes explicit CLI jobs without triggering training on import. New runs write `ev_transformer_*` result files; saved-result readers remain compatible with earlier local `ev*` prefixes and arm labels.

## Environment and Installation

Python 3.10+ is recommended. Experiments reported in the manuscript were executed in PyTorch on a single 24-GB NVIDIA GeForce RTX 4090 GPU. CPU execution is sufficient for saved-result analysis and plotting.

```bash
python -m pip install -r requirements.txt
```

Install a CUDA-enabled build of PyTorch matching your system driver for GPU training.

## Public Datasets and Local Configuration

Raw datasets and processed caches are not included in this repository. Please obtain both public datasets directly from their original sources and comply with their respective licenses:

- **Field fleets (D1 and D2) — EVBattery dataset:** H. He et al., *EVBattery: A large-scale electric vehicle dataset for battery health and capacity estimation*, arXiv:2201.12358 (2022), <https://doi.org/10.48550/arXiv.2201.12358> (CC BY-NC-SA license).
  - Used subsets after filtering capacity labels outside 28.28–46.23 Ah (48 invalid snippet records removed on D1; 27 on D2):
    - **D1:** 100 eligible labeled vehicles, 349,693 valid labeled snippets (~25 months), 70 / 15 / 15 train / val / test split ($Q_{\mathrm{ref},d}$: 43.50 Ah Split 1, 43.57 Ah Split 2).
    - **D2:** 83 eligible labeled vehicles, 203,180 valid labeled snippets (~8 months), 58 / 12 / 13 train / val / test split ($Q_{\mathrm{ref},d}$: 44.59 Ah Split 1, 44.87 Ah Split 2).
- **Laboratory source cells — TJU dataset:** J. Zhu et al., *Data-driven capacity estimation of commercial lithium-ion batteries from voltage relaxation*, *Nature Communications* 13, 2261 (2022), <https://doi.org/10.1038/s41467-022-29837-w>.
  - All reported runs use the **NCM subset** (3.5 Ah nominal capacity; 6 random 128-sample windows per valid cycle resampled at 10 s; fixed sample of 100,000 snippets from 55 cells with deterministic holdout $c \bmod 10 = 0$: 49 pre-training cells / 86,341 snippets and 6 held-out cells / 13,659 snippets).

Place generated caches under `data/` using the following layout:

```text
data/
├── ev_cache/
│   ├── ds1_X.npy
│   ├── ds1_meta.csv
│   ├── ds2_X.npy
│   └── ds2_meta.csv
└── tju_snippets.npz
```

Alternatively, configure custom paths via environment variables (see `config.example.sh`):

```bash
export EV_DIR=/path/to/ev_cache
export LAB_NPZ=/path/to/tju_snippets.npz
export OUT_DIR=/path/to/results
export ANALYSIS_DIR=/path/to/results/analysis_outputs
export FIG_DIR=/path/to/results/figs_paper
```

The cache schema is documented in [data/README.md](data/README.md). Local result `.pkl` files and caches are excluded by `.gitignore`.

## Data Preparation

After downloading and extracting both public datasets, build the local caches:

```bash
RAW_EV_DIR=/path/to/EVBattery EV_DIR=./data/ev_cache RAW_DATASETS=1,2 python run_experiments.py prepare-field-cache
TJU_DIR=/path/to/TJU_datasets LAB_NPZ=./data/tju_snippets.npz python run_experiments.py prepare-lab-cache
```

Keep `CACHE_STRIDE=1` for full-cache reproduction. `RAW_DATASETS` defaults to `1,2` to match fleets D1 and D2 in the manuscript (`1,2,3` is supported if also caching the optional third subset); `CACHE_WORKERS` optionally controls worker processes. The laboratory cache script processes the three Tongji domains (6 snippets/cycle) into a compressed NPZ; model loaders automatically select the NCM subset used in the paper.

## Quick Verification

Verify syntax and available CLI jobs without training:

```bash
python -m compileall -q src run_experiments.py
python run_experiments.py list-jobs
```

Optional 1-epoch smoke test after local caches are prepared (pipeline check only; does not reproduce reported metrics):

```bash
QUICK=1 DATASETS=1 SPLITS=100 ARMS=r KS=all python run_experiments.py main
```

## Running the Experiments

### Main Five-Arm Benchmark (Tables 10, A.6; Fig. 7; Figs. S1, S3)

```bash
DATASETS=1,2 SPLITS=100,103 ARMS=nr,r,pt,pp,pp_pt KS=1,3,10,30,all LAW=1 python run_experiments.py main
python run_experiments.py report
python run_experiments.py result-tables
```

Internal split IDs `100` and `103` correspond to **Split 1** and **Split 2** in the manuscript, with training budgets `k` in `{1, 3, 10, 30, all}` (15, 10, 5, 3, and 3 repeats per split, respectively). Completed jobs are resumed from `OUT_DIR`; point `OUT_DIR` to an empty directory for a fresh run.

### Reimplemented Baselines: GCNN and GPR (Tables 10, A.5, A.6; Fig. S2)

```bash
python run_experiments.py literature-baselines
python run_experiments.py literature-baselines-report
```

Includes field-only and laboratory-pre-trained GCNN alongside GPR (`GPR_MAX=5000`, isotropic constant-scaled RBF + white-noise kernel) on identical splits, budgets, and session filtering. Supports `QUICK=1` for a 1-epoch check.

### Ablations, Restricted Supervision, and Timing

Run GPU jobs separately:

```bash
python run_experiments.py input-ablation      # Table 8
python run_experiments.py 2x2                 # Table 9 (base 2x2 factorial ablation)
python run_experiments.py input-removal       # Section 4.6 input-reliance analysis
python run_experiments.py pp-controlled       # Table A.4, diagnostics, stratification
python run_experiments.py pp-exhaustive       # Tables 11(a), 12 (exhaustive standard k=1)
python run_experiments.py pp-strict           # Tables 11(b), 12 (strict single-vehicle k=1)
python run_experiments.py pp-timing           # Section 4.6 timing benchmark
```

Generate analysis CSV outputs from saved states:

```bash
python run_experiments.py input-ablation-report
python run_experiments.py analyze-robustness
python run_experiments.py analyze-pp-exhaustive
python run_experiments.py analyze-pp-strict
python run_experiments.py analyze-stratified
python run_experiments.py analyze-history
```

`analyze-history` exports verified per-vehicle session counts, SOH ranges, vehicle-specific reference capacities, and strict 80%/20% session split counts (Table A.8). Additional optional base-backbone `k=1` jobs (`exhaustive-base`, `strict-base`, `summarize-strict-base`) are available in `run_experiments.py` for exploratory checks and are not included as main manuscript tables.

## Reproducing Paper Figures

After required result states exist in `OUT_DIR` and `ANALYSIS_DIR`:

```bash
python run_experiments.py fig-distributions   # Fig. 1 (figC) & Fig. 2 (figD)
python run_experiments.py fig-schematics      # Fig. 3 (pipeline) & Fig. 4 (architecture)
python run_experiments.py fig-motivation      # Fig. 5 (field signals & rho correlation)
python run_experiments.py fig-ablation        # Fig. 6 (ablations & lab-law baseline)
python run_experiments.py fig-main            # Fig. 7 (five-arm benchmark)
python run_experiments.py diagnostics         # Fig. 8 (Split 1) & Fig. S4 (Split 2)
python run_experiments.py fig-quality         # Fig. S1 (prediction quality, r arm)
python run_experiments.py fig-external        # Fig. S2 (external baselines; needs GCNN/GPR)
python run_experiments.py fig-mae             # Fig. S3 (supplementary MAE & error plots)
```

Each panel is exported as an individual PNG alongside a shared legend strip. `diagnostics` reads saved `pp_pt` states without retraining or modifying predictions. Optional utility commands (`fig-tokens`, `fig-trajectory`, `paper-checks`) are also registered in `run_experiments.py`.

## Evaluation Conventions

- Train, validation, and test splits are strictly disjoint by vehicle ID (`seed 100` = Split 1, `seed 103` = Split 2).
- Session RMSE, MAE, and vehicle-macro MAE are reported in SOH percentage points.
- Standard low-budget runs fix $Q_{\mathrm{ref},d}$ on the full training-vehicle partition and use separate proportionally scaled labeled validation vehicles for early stopping.
- Strict single-vehicle (`k=1`) runs compute $Q_{\mathrm{ref},d}$, model fitting (80%), and early stopping (20%) solely from the selected vehicle's own sessions.
- Input-removal experiments quantify reliance on removed current/SOC/charge-linked signals; they do not by themselves prove or exclude target leakage.
- All reported field metrics quantify agreement with BMS-derived session-capacity reference labels rather than independent laboratory pack-capacity tests.

## Citation

If you use this code in your research, please cite our manuscript (update venue/volume/DOI details upon publication):

```bibtex
@article{hussain2026physicsguided,
  title   = {Physics-Guided Laboratory-to-Field Transfer for Electric Vehicle Battery Pack State-of-Health Estimation with Limited Labeled Vehicles},
  author  = {Hussain, Irfan and Zhang, Xiaoyuan and Batool, Saba and Zhao, Jingjie and Li, Xiang and Ahmed, Sawadogo},
  journal = {Energy},
  year    = {2026},
  note    = {Manuscript prepared for submission}
}
```

## License

The source code in this repository is released under the [MIT License](LICENSE). This license applies strictly to the repository code and does **not** cover the third-party EVBattery (CC BY-NC-SA) or TJU datasets, which remain governed by their original terms.
