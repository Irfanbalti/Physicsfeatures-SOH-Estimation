# Copy these environment settings into your shell and edit the paths.
# Raw dataset directories are needed only for the two cache-preparation jobs.
export RAW_EV_DIR=/path/to/EVBattery
export TJU_DIR=/path/to/TJU_datasets
# Paper experiments use datasets 1 (D1) and 2 (D2); set 1,2,3 to include optional dataset 3.
export RAW_DATASETS=1,2
export CACHE_STRIDE=1

export EV_DIR=/path/to/ev_cache
export LAB_NPZ=/path/to/tju_snippets.npz
export OUT_DIR=/path/to/results
export ANALYSIS_DIR=/path/to/results/analysis_outputs
export FIG_DIR=/path/to/results/figs_paper

# Experiment settings (100 = Split 1, 103 = Split 2)
export DATASETS=1,2
export SPLITS=100,103
export ARMS=nr,r,pt,pp,pp_pt
export KS=1,3,10,30,all
# Legacy flag kept at 0 for standard manuscript runs
export MILEAGE=0
export QUICK=0
export LAW=1
