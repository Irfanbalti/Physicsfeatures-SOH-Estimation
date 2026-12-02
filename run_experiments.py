"""Command-line entry point for the physics-guided transformer/PP reproduction workflow.

The original implementation was notebook-based and its functions share global
helpers. The runner preserves those numerical implementations in one namespace
while exposing explicit jobs. Importing this file never starts training.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

DATA_PREPARATION_JOBS = {
    "prepare-field-cache": "Recovered raw EVBattery-to-NPY/CSV cache conversion",
    "prepare-lab-cache": "Recovered Tongji snippet construction and compressed NPZ serialization",
}
TRAINING_JOBS = {
    "main": "Original physics-guided transformer/PP benchmark and mean predictor",
    "literature-baselines": "Recovered GCNN field/pretrain and final fast-GPR experiments",
    "input-ablation": "Remove waveform, physics, or pack token groups",
    "2x2": "Base physics-guided transformer physics x pretraining factorial ablation",
    "input-removal": "Remove current/SOC/charge-linked inputs",
    "exhaustive-base": "Exhaustive base-model one-vehicle selection",
    "strict-base": "Strict base-model one-vehicle supervision",
    "pp-controlled": "Controlled PP pretraining x physics-loss comparison",
    "pp-exhaustive": "Exhaustive PP one-vehicle selection",
    "pp-strict": "Strict PP one-vehicle supervision",
    "pp-timing": "PP inference/training timing benchmark",
}
ANALYSIS_JOBS = {
    "report": "Report saved original benchmark states",
    "literature-baselines-report": "Report saved GCNN/GPR and available benchmark states",
    "input-ablation-report": "Report saved token-group ablations",
    "result-tables": "Write main and input-ablation RMSE/MAE CSV files",
    "analyze-robustness": "Analyze controlled and input-removal states",
    "summarize-strict-base": "Summarize strict base-model runs",
    "analyze-pp-exhaustive": "Write exhaustive PP run/vehicle/session summaries",
    "analyze-pp-strict": "Write strict PP run/session/paired summaries",
    "analyze-stratified": "Write SOC/current/temperature-stratified summaries",
    "analyze-history": "Write verified selected-vehicle coverage fields",
}
FIGURE_JOBS = {
    "fig-tokens": "Recovered figB_token_construction separate panels",
    "fig-distributions": "figC_distributions and figD_physics_features",
    "fig-schematics": "Pipeline, architecture, and batch schematics",
    "fig-motivation": "fig1_data_motivation",
    "fig-ablation": "fig5_ablation_physics",
    "fig-main": "fig2_main_results",
    "fig-quality": "fig3_prediction_quality",
    "fig-external": "fig4_external_comparison (requires GCNN/GPR results)",
    "fig-mae": "fig6_mae_supplementary and table checks",
    "fig-trajectory": "fig7_trajectory supplementary panels",
    "diagnostics": "Corrected Split 1/Split 2 PP diagnostic panels",
    "paper-checks": "Print values derived from saved states; no figures",
}


def execute(namespace: dict, filename: str) -> None:
    path = SRC / filename
    exec(compile(path.read_text(), str(path), "exec"), namespace)


def load_namespace() -> dict:
    namespace = runpy.run_path(str(SRC / "physics_guided_transformer.py"), run_name="physics_guided_transformer")
    execute(namespace, "controlled_ablations.py")
    execute(namespace, "pp_model.py")
    execute(namespace, "restricted_supervision.py")
    return namespace


def load_figures(namespace: dict) -> None:
    execute(namespace, "paper_figures.py")
    execute(namespace, "figure_jobs.py")


def main() -> None:
    choices = [*DATA_PREPARATION_JOBS, *TRAINING_JOBS, *ANALYSIS_JOBS, *FIGURE_JOBS,
               "figures", "analyze-all", "list-jobs"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=choices)
    args = parser.parse_args()
    if args.job == "list-jobs":
        for group in (DATA_PREPARATION_JOBS, TRAINING_JOBS, ANALYSIS_JOBS, FIGURE_JOBS):
            for name, description in group.items():
                print(f"{name:26s} {description}")
        return

    os.chdir(ROOT)
    os.environ.setdefault("EV_DIR", str(ROOT / "data" / "ev_cache"))
    os.environ.setdefault("LAB_NPZ", str(ROOT / "data" / "tju_snippets.npz"))
    os.environ.setdefault("OUT_DIR", str(ROOT / "outputs"))
    os.environ.setdefault("ANALYSIS_DIR", str(ROOT / "outputs" / "analysis_outputs"))
    os.environ.setdefault("FIG_DIR", str(ROOT / "outputs" / "figs_paper"))
    os.environ.setdefault("DATASETS", "1,2")
    os.environ.setdefault("SPLITS", "100,103")
    os.environ.setdefault("ARMS", "nr,r,pt,pp,pp_pt")
    os.environ.setdefault("KS", "1,3,10,30,all")
    os.environ.setdefault("MILEAGE", "0")
    os.environ.setdefault("QUICK", "0")
    os.environ.setdefault("REPORT_ONLY", "0")
    os.environ.setdefault("LAW", "1")
    for key in ("OUT_DIR", "ANALYSIS_DIR", "FIG_DIR"):
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

    ns = load_namespace()
    job = args.job

    if job in DATA_PREPARATION_JOBS:
        # A real module import keeps the multiprocessing reader pickleable.
        from prepare_data import (
            prepare_field_cache_from_environment,
            prepare_laboratory_cache_from_environment,
        )
        if job == "prepare-field-cache":
            prepare_field_cache_from_environment()
        else:
            prepare_laboratory_cache_from_environment(ns["build_tju"], ns["concat_lab"])
    elif job == "main":
        ns["main_ev"]()
    elif job == "report":
        ns["report_ev"]()
    elif job in {"literature-baselines", "literature-baselines-report"}:
        execute(ns, "literature_baselines.py")
        if job == "literature-baselines":
            ns["main_r4"]()
        else:
            ns["report_r4"]()
    elif job in {"2x2", "input-removal", "exhaustive-base", "strict-base",
                 "pp-controlled", "analyze-robustness", "summarize-strict-base"}:
        mapped = {
            "input-removal": "leakage",
            "exhaustive-base": "k1",
            "strict-base": "strict",
            "pp-controlled": "pp_control",
            "analyze-robustness": "analysis",
            "summarize-strict-base": "strict_summary",
        }.get(job, job)
        ns["run_requested"](mapped)
    elif job == "pp-exhaustive":
        ns["run_pp_exhaustive_k1"]()
    elif job == "pp-strict":
        ns["run_pp_strict_single_vehicle"](epochs=20, patience=5, repeats=3)
    elif job == "pp-timing":
        result = ns["run_pp_timing_benchmark"]()
        print(result.round(4).to_string(index=False))
    elif job in {"input-ablation", "input-ablation-report"}:
        execute(ns, "input_ablation.py")
        if job == "input-ablation":
            ns["run_ablation"]()
        ns["report_ablation"]()
    elif job == "result-tables":
        execute(ns, "result_tables.py")
        ns["report_result_tables"]()
    elif job in {"analyze-pp-exhaustive", "analyze-pp-strict", "analyze-stratified",
                 "analyze-history", "analyze-all"}:
        execute(ns, "analysis_outputs.py")
        if job in {"analyze-pp-exhaustive", "analyze-all"}:
            ns["analyze_pp_exhaustive"]()
        strict_metrics = None
        if job in {"analyze-pp-strict", "analyze-history", "analyze-all"}:
            strict_metrics = ns["analyze_pp_strict"]()
        if job in {"analyze-stratified", "analyze-all"}:
            ns["analyze_stratified"]()
        if job in {"analyze-history", "analyze-all"}:
            ns["analyze_vehicle_history"](strict_metrics)
    elif job == "diagnostics":
        execute(ns, "diagnostics.py")
        ns["make_pp_diagnostic_panels"](100)
        ns["make_pp_diagnostic_panels"](103)
    else:
        load_figures(ns)
        figure_functions = {
            "fig-tokens": ["make_token_construction_figure"],
            "fig-distributions": ["make_distribution_and_physics_figures"],
            "fig-schematics": ["make_schematics"],
            "fig-motivation": ["make_data_motivation_figure"],
            "fig-ablation": ["make_ablation_figure"],
            "fig-main": ["make_main_results_figure"],
            "fig-quality": ["make_prediction_quality_figure"],
            "fig-external": ["make_external_comparison_figure"],
            "fig-mae": ["make_mae_figure_and_checks"],
            "fig-trajectory": ["make_trajectory_figure"],
            "paper-checks": ["print_paper_value_checks"],
        }
        names = list(figure_functions) if job == "figures" else [job]
        if job == "figures":
            names = [n for n in figure_functions if n != "paper-checks"]
        for name in names:
            for function in figure_functions[name]:
                ns[function]()


if __name__ == "__main__":
    main()
