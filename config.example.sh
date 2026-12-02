# Copy these environment settings into your shell and edit the paths.
# Raw roots are needed only by the two cache-preparation jobs.
export RAW_EV_DIR=/path/to/Tsinghua_EV_Datasets
export TJU_DIR=/path/to/TJU_datasets
export RAW_DATASETS=1,2,3
export CACHE_STRIDE=1
export EV_DIR=/path/to/ev_cache
export LAB_NPZ=/path/to/tju_snippets.npz
export OUT_DIR=/path/to/results
export ANALYSIS_DIR=/path/to/results/analysis_outputs
export FIG_DIR=/path/to/results/figs_paper

export DATASETS=1,2
export SPLITS=100,103
export ARMS=nr,r,pt,pp,pp_pt
export KS=1,3,10,30,all
export MILEAGE=0
export QUICK=0
export LAW=1
