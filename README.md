# Physics-Guided Laboratory-to-Field Transfer Learning for EV Battery-Pack SOH Estimation

Reproduction source for **“Physics-Guided Laboratory-to-Field Transfer Learning for Electric Vehicle Battery Pack State-of-Health Estimation Under Sparse Vehicle Labels.”**

Public repository: <https://github.com/Irfanbalti/Physicsfeatures-SOH-Estimation>

The repository consolidates the supplied physics-guided transformer/PP training code, controlled experiments, restricted-supervision analyses, operating-condition analysis, and separate-panel paper figures. It does not contain altered predictions, embedded paper metrics, trained weights, or raw datasets.

## Source recovery status

The raw EVBattery cache builder, the exact Tongji NPZ serialization loop, and the final separate-panel Fig. B generator were recovered from executed IPython history and are included. Personal paths, historical automatic execution, diagnostic-only blocks, and file-deletion statements were removed. The numerical preprocessing and plotting functions were not replaced with newly inferred methodology.

All available paper-related components are exposed through the commands below. See [EXPERIMENTS.md](EXPERIMENTS.md) for the artifact-to-command map. Raw records, generated caches, result states, and trained models remain external local files.

## Repository layout

```text
.
├── run_experiments.py
├── requirements.txt
├── config.example.sh
├── data/README.md
├── EXPERIMENTS.md
└── src/
    ├── prepare_data.py            # Recovered raw EVBattery and Tongji cache generation
    ├── physics_guided_transformer.py # Cached-data pipeline, models, training, evaluation
    ├── literature_baselines.py    # Recovered GCNN/GPR training and evaluation
    ├── input_ablation.py          # Waveform/physics/pack token-group ablation
    ├── controlled_ablations.py    # Base 2x2, PP controlled arms, input removal
    ├── pp_model.py                # PP compatibility implementation
    ├── restricted_supervision.py  # Exhaustive and strict one-vehicle protocols
    ├── result_tables.py           # Saved-state RMSE/MAE tables
    ├── analysis_outputs.py        # Restricted-supervision and stratified CSV outputs
    ├── paper_figures.py           # Panel/legend utilities and result loading
    ├── figure_jobs.py             # Original paper figure jobs
    └── diagnostics.py             # Corrected PP trajectories and signed errors
```

The source files share one runtime namespace because the original numerical implementation was notebook-based. `run_experiments.py` preserves those dependencies without executing training on import. New runs use `ev_transformer_*` artifact names. Saved-result readers also accept previously generated local `ev*` states and normalize earlier arm labels, so existing predictions do not need to be retrained or migrated.

## Installation

Python 3.10+ is recommended.

```bash
python -m pip install -r requirements.txt
```

Use a CUDA-enabled PyTorch installation for training. Saved-result analysis and plotting can run on CPU.

## Local data configuration

Raw data and caches are not redistributed. Place the original caches as follows:

```text
data/
├── ev_cache/
│   ├── ds1_X.npy
│   ├── ds1_meta.csv
│   ├── ds2_X.npy
│   └── ds2_meta.csv
└── tju_snippets.npz
```

Or configure their locations:

```bash
export EV_DIR=/path/to/ev_cache
export LAB_NPZ=/path/to/tju_snippets.npz
export OUT_DIR=/path/to/results
export ANALYSIS_DIR=/path/to/results/analysis_outputs
export FIG_DIR=/path/to/results/figs_paper
```

The cache schema is documented in [data/README.md](data/README.md). Result `.pkl` files must remain local and are excluded by `.gitignore`.

## Recovered raw-data preparation

After downloading and extracting the public datasets, generate the original local caches:

```bash
RAW_EV_DIR=/path/to/Tsinghua_EV_Datasets EV_DIR=/path/to/ev_cache python run_experiments.py prepare-field-cache
TJU_DIR=/path/to/TJU_datasets LAB_NPZ=/path/to/tju_snippets.npz python run_experiments.py prepare-lab-cache
```

The recovered field command processes datasets 1, 2, and 3 with `stride=1`; the paper experiments use datasets 1 and 2. Keep `CACHE_STRIDE=1` for exact full-cache reproduction. `RAW_DATASETS` and `CACHE_WORKERS` are optional execution controls. The laboratory loop processes all three Tongji subsets with six snippets per cycle and writes a compressed NPZ; model loaders select the NCM domain used in the paper.

## Quick syntax/model check

```bash
python -m compileall -q src run_experiments.py
python run_experiments.py list-jobs
```

A one-epoch training smoke test, after caches are available:

```bash
QUICK=1 DATASETS=1 SPLITS=100 ARMS=r KS=all python run_experiments.py main
```

`QUICK=1` is only a pipeline check; it does not reproduce a paper result.

## Original benchmark

```bash
DATASETS=1,2 SPLITS=100,103 ARMS=nr,r,pt,pp,pp_pt KS=1,3,10,30,all LAW=1 python run_experiments.py main
```

The internal experimental IDs `100` and `103` correspond to **Split 1** and **Split 2** in the paper. The main runner resumes completed units in its local result files; use a new `OUT_DIR` for an independent fresh run.

```bash
python run_experiments.py report
python run_experiments.py result-tables
```

### Recovered GCNN/GPR baselines

The original executed implementation was recovered from IPython history. It includes field-only and laboratory-pretrained GCNN, the final fast-GPR configuration, identical vehicle budgets and splits, resumable result states, and session RMSE/MAE reporting.

```bash
python run_experiments.py literature-baselines
python run_experiments.py literature-baselines-report
```

A one-epoch smoke test is available through `QUICK=1`. Importing the module neither deletes previous results nor starts training. The recovered final GPR settings are `GPR_MAX=5000` and the isotropic RBF kernel defined in `train_gpr`.

## Controlled and restricted-supervision experiments

Run each GPU job separately:

```bash
python run_experiments.py input-ablation
python run_experiments.py 2x2
python run_experiments.py input-removal
python run_experiments.py exhaustive-base
python run_experiments.py strict-base
python run_experiments.py pp-controlled
python run_experiments.py pp-exhaustive
python run_experiments.py pp-strict
python run_experiments.py pp-timing
```

Generate the associated saved-result outputs:

```bash
python run_experiments.py input-ablation-report
python run_experiments.py analyze-robustness
python run_experiments.py summarize-strict-base
python run_experiments.py analyze-pp-exhaustive
python run_experiments.py analyze-pp-strict
python run_experiments.py analyze-stratified
python run_experiments.py analyze-history
```

`analyze-history` intentionally reports only verified counts, capacity/SOH ranges, vehicle-specific reference capacity, and strict train/validation session counts. It does not report the invalid calendar-duration calculation found in an earlier notebook cell.

## Paper figures

After the required result states exist:

```bash
python run_experiments.py fig-tokens
python run_experiments.py fig-distributions
python run_experiments.py fig-schematics
python run_experiments.py fig-motivation
python run_experiments.py fig-ablation
python run_experiments.py fig-main
python run_experiments.py fig-quality
python run_experiments.py fig-external
python run_experiments.py fig-mae
python run_experiments.py diagnostics
```

Each panel is written as a separate PNG, with one shared legend strip per figure. `diagnostics` reads saved PP states and performs no retraining or prediction modification. Each vehicle uses its own retained-session horizontal range; comparable panels within a fleet share vertical limits.

`fig-external` requires the GCNN/GPR result states produced by `literature-baselines`. `figures` runs the available figure jobs sequentially; individual commands are preferable when only a subset of results is available.

## Evaluation conventions

- Train, validation, and test partitions are vehicle-disjoint.
- Session RMSE and MAE are in SOH percentage points.
- Standard runs use the full training partition for reference-capacity scaling and separate labeled validation vehicles.
- Strict one-vehicle runs use only the selected vehicle for reference scaling, fitting, and early stopping, with disjoint sessions for fitting and validation.
- Input removal measures reliance on removed measurements; it does not independently prove label leakage.
- Field metrics quantify agreement with BMS-derived reference labels, not error against independent capacity tests.
