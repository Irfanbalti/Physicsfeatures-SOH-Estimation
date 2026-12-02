"""Controlled physics/pretraining and input-removal experiments."""

# Controlled experiments for the consolidated physics-guided transformer/PP workflow.
# Importing these definitions does not start training or alter saved results.

import os
import gc
import math
import time
import copy
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

EV_DIR = globals().get("EV_DIR", os.environ.get("EV_DIR", "./data/ev_cache"))
LAB_NPZ = globals().get("LAB_NPZ", os.environ.get("LAB_NPZ", "./data/tju_snippets.npz"))
OUT = Path(os.environ.get("ANALYSIS_DIR", "./outputs/analysis_outputs"))
OUT.mkdir(parents=True, exist_ok=True)
SPLITS = (100, 103)
DATASETS_TO_RUN = (1, 2)


def load_lab_and_field(d):
    lab = dict(np.load(LAB_NPZ))
    X, meta = load_ev(EV_DIR, d)
    return lab, X, meta


def _make_arm(name, kind="physics-guided transformer", abl=None, use_lab=True, w=1.0,
               lab_w=1.0, pre=False, cons=0.0, dh=False, lb=False):
    """Local arm factory; independent of any notebook variable named A."""
    return dict(
        name=name, kind=kind, abl=abl or {}, use_lab=use_lab, w=w,
        lab_w=lab_w, pre=pre, cons=cons, dh=dh, lb=lb,
    )


# Controlled PP arms: only laboratory pretraining and/or physics loss change.
ARM_DEFS.update({
    "pp_control_FL": _make_arm(
        "PP field-only, physics loss on", kind="PP", use_lab=False),
    "pp_control_PL": _make_arm(
        "PP lab-pretrain, physics loss on", kind="PP", pre=True),
    "pp_control_FL_noPL": _make_arm(
        "PP field-only, physics loss off", kind="PP/noPL", use_lab=False),
    "pp_control_PL_noPL": _make_arm(
        "PP lab-pretrain, physics loss off", kind="PP/noPL", pre=True),
})
PP_ARM = "PP lab-pretrain, physics loss on"


def run_pp_controlled():
    for split in SPLITS:
        for d in DATASETS_TO_RUN:
            lab, X, meta = load_lab_and_field(d)
            run_ev_transformer(
                d=d, X=X, meta=meta, lab=lab,
                arm_keys=["pp_control_FL_noPL", "pp_control_FL",
                          "pp_control_PL_noPL", "pp_control_PL"],
                ks=(1, 3, 10, 30, "all"), split_seed=split, epochs=20,
                path=str(OUT / f"pp_controlled_ds{d}_s{split}.pkl"),
                bs=512, patience=5, n_lab=100000, stride=1,
                val_off=100, seed0=42, lab_dom=(1,), use_mileage=False,
            )
            del lab, X, meta
            gc.collect()
            torch.cuda.empty_cache()


# =============================================================================
# EXPERIMENT 1: complete 2 x 2 ablation on ONE backbone
# A0 = physics off, pretraining off
# B0 = physics on,  pretraining off
# C0 = physics off, pretraining on   <-- missing in the paper
# D0 = physics on,  pretraining on
# "Physics off" removes ALL FIVE physics tokens, not only rho.
# =============================================================================
ARM_DEFS.update({
    "A0": _make_arm("A0 field-only, all physics off",
            abl=dict(phys=False, rho=False), use_lab=False),
    "B0": _make_arm("B0 field-only, all physics on", use_lab=False),
    "C0": _make_arm("C0 lab-pretrain, all physics off",
            abl=dict(phys=False, rho=False), pre=True),
    "D0": _make_arm("D0 lab-pretrain, all physics on", pre=True),
})


def run_complete_2x2():
    for split in SPLITS:
        for d in DATASETS_TO_RUN:
            lab, X, meta = load_lab_and_field(d)
            path = str(OUT / f"ablation2x2_ds{d}_s{split}.pkl")
            run_ev_transformer(
                d=d, X=X, meta=meta, lab=lab,
                arm_keys=["A0", "B0", "C0", "D0"],
                ks=(1, "all"), split_seed=split, epochs=20, path=path,
                bs=512, patience=5, n_lab=100000, stride=1,
                val_off=100, seed0=42, lab_dom=(1,), use_mileage=False,
            )
            del lab, X, meta
            gc.collect()
            torch.cuda.empty_cache()


# =============================================================================
# EXPERIMENT 2: input/label leakage test
# The leakage-free arms remove every input that can reconstruct the label:
# current and SOC waveforms; all current/SOC/charge pack features; and all
# physics features, because their charge coordinate is obtained from current.
# Voltage, cell-voltage spread, and temperature inputs remain available.
# =============================================================================
LEAK_FREE_ABL = dict(
    phys=False,
    rho=False,
    hide_ch=[1, 2],
    hide_pk=["i_mean", "i_std", "soc_mean", "dsoc", "dq_n"],
)
ARM_DEFS.update({
    "LF_r": _make_arm("Leakage-free field-only", abl=LEAK_FREE_ABL, use_lab=False),
    "LF_pt": _make_arm("Leakage-free lab-pretrain", abl=LEAK_FREE_ABL, pre=True),
})


def run_leakage_test():
    for split in SPLITS:
        for d in DATASETS_TO_RUN:
            lab, X, meta = load_lab_and_field(d)
            path = str(OUT / f"leakage_ds{d}_s{split}.pkl")
            run_ev_transformer(
                d=d, X=X, meta=meta, lab=lab,
                arm_keys=["r", "pt", "LF_r", "LF_pt"],
                ks=(1, 3, 10, 30, "all"), split_seed=split, epochs=20,
                path=path, bs=512, patience=5, n_lab=100000, stride=1,
                val_off=100, seed0=42, lab_dom=(1,), use_mileage=False,
            )
            del lab, X, meta
            gc.collect()
            torch.cuda.empty_cache()


# =============================================================================
# EXPERIMENT 3: exhaustive k=1 vehicle selection
# Every eligible training vehicle is selected exactly SEEDS_PER_VEHICLE times.
# The optimization seed changes between repeats, so selection and seed effects
# can be separated later. All arms in one run receive identical vehicles.
# =============================================================================
SEEDS_PER_VEHICLE = 3
_ORIGINAL_PICK_K = pick_k
_ENUM_DATASET = None
_ENUM_VAL_OFF = 100


def _enumerating_pick_k(car_rows, k, seed):
    if k != 1:
        return _ORIGINAL_PICK_K(car_rows, k, seed)
    cars = np.unique(car_rows)
    run_index = (int(seed) - int(_ENUM_DATASET)) // 1000
    if run_index >= _ENUM_VAL_OFF:
        run_index -= _ENUM_VAL_OFF
    selected = cars[run_index % len(cars)]
    return np.asarray(car_rows) == selected


def run_exhaustive_k1(arm_keys=("nr", "r", "pt"), stem="exhaustive_k1"):
    global _ENUM_DATASET, pick_k
    for split in SPLITS:
        for d in DATASETS_TO_RUN:
            lab, X, meta = load_lab_and_field(d)
            sp = make_splits_all({d: meta}, seed=split, drop_anomaly=False)
            n_train = len(sp[d]["train"])
            N_SUB[1] = SEEDS_PER_VEHICLE * n_train
            _ENUM_DATASET = d
            pick_k = _enumerating_pick_k
            try:
                path = str(OUT / f"{stem}_ds{d}_s{split}.pkl")
                run_ev_transformer(
                    d=d, X=X, meta=meta, lab=lab,
                    arm_keys=list(arm_keys), ks=(1,), split_seed=split,
                    epochs=20, path=path, bs=512, patience=5,
                    n_lab=100000, stride=1, val_off=_ENUM_VAL_OFF,
                    seed0=42, lab_dom=(1,), use_mileage=False,
                )
            finally:
                pick_k = _ORIGINAL_PICK_K
            del lab, X, meta
            gc.collect()
            torch.cuda.empty_cache()


# =============================================================================
# EXPERIMENT 4: STRICT single-labeled-vehicle protocol
# For every eligible training vehicle, separately:
#   * Q_ref comes only from that vehicle;
#   * training and early stopping use disjoint sessions of that SAME vehicle;
#   * no labels from any other training or validation vehicle are used;
#   * test vehicles remain completely held out.
# One result file is written per selected vehicle and optimization repeat.
# =============================================================================
def _strict_session_frame(pred, y, seg, car, ib, arm, min_seg=3):
    codes, unique_seg = pd.factorize(np.asarray(seg), sort=True)
    n = len(unique_seg)
    counts = np.bincount(codes, minlength=n)
    y_session = np.bincount(
        codes, weights=np.asarray(y, dtype=np.float64), minlength=n
    ) / np.maximum(counts, 1)
    valid = np.asarray(ib, dtype=bool)
    n_valid, pred_session = _sess_mean(
        codes, n, valid, np.asarray(pred, dtype=np.float64)
    )
    use = n_valid >= min_seg
    car_session = (
        pd.Series(np.asarray(car))
        .groupby(codes).first().reindex(range(n)).to_numpy()
    )
    out = pd.DataFrame({
        "segment": unique_seg[use],
        "test_vehicle": car_session[use],
        "reference_soh": 100.0 * y_session[use],
        "predicted_soh": 100.0 * pred_session[use],
        "n_valid_snippets": n_valid[use],
    })
    out["error"] = out.predicted_soh - out.reference_soh
    out["arm"] = arm
    return out


def _strict_metrics(frame):
    rmse = float(np.sqrt(np.mean(frame.error.to_numpy() ** 2)))
    mae = float(np.mean(np.abs(frame.error.to_numpy())))
    vehicle_mae = frame.assign(abs_error=frame.error.abs()).groupby(
        "test_vehicle"
    ).abs_error.mean()
    return {
        "session_rmse": rmse,
        "session_mae": mae,
        "vehicle_macro_mae": float(vehicle_mae.mean()),
        "n_test_sessions": int(len(frame)),
        "n_test_vehicles": int(frame.test_vehicle.nunique()),
    }


def _make_strict_context(d, X, meta, lab, split_seed, n_lab=100000, stride=1):
    sp = make_splits_all({d: meta}, seed=split_seed, drop_anomaly=False)
    rng = np.random.default_rng(0)
    C0 = prep_field_cache2({d: X}, {d: meta}, sp, stride, rng)
    ncm = np.flatnonzero(lab["domain"] == 1)
    li = np.sort(rng.choice(ncm, size=min(n_lab, len(ncm)), replace=False))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(
        Lc[:, :, 0].astype(np.float64),
        lab["I"][li].astype(np.float64),
        lab["qref"][li].astype(np.float64),
    )
    yl = lab["y"][li].astype(np.float64)
    dom = lab["domain"][li]
    cell = lab["cell"][li]
    okl = np.asarray(in_band(Fl), dtype=bool)
    centers, medians = healthy_curve(Fl, yl, okl)
    ref = lambda v: np.interp(v, centers, medians)
    with np.errstate(all="ignore"):
        Fl["rho"] = ref(Fl.v_mean.values) / Fl.beta_n.values
    for col in ("beta_n", "b1_n", "b2_n", "rho"):
        Fl.loc[~okl, col] = np.nan
    ctx = dict(
        Xs={d: X}, metas={d: meta}, sp=sp, stride=stride, ds_ids=[d],
        pack=list(PACK_COLS), Lc=Lc, Fl=Fl, yl=yl, dom=dom, cell=cell, ref=ref,
    )
    return sp, ctx


def run_strict_single_vehicle(epochs=20, patience=5, repeats=3, arm_keys=("nr", "r", "pt"), prefix="strict"):
    for split in SPLITS:
        for d in DATASETS_TO_RUN:
            lab, X, meta = load_lab_and_field(d)
            sp, ctx = _make_strict_context(d, X, meta, lab, split)
            eligible = np.asarray(sp[d]["train"], dtype=int)
            for repeat in range(repeats):
                for vehicle_index, vehicle in enumerate(eligible):
                    out_path = OUT / (
                        f"{prefix}_ds{d}_s{split}_car{vehicle}_rep{repeat}.pkl"
                    )
                    if out_path.exists():
                        continue
                    started = time.time()
                    q_one = ref_capacity(meta, np.array([vehicle]))
                    W = build_world(ctx, q_over={d: q_one})
                    encoded_vehicle = vehicle + d * 10 ** 6
                    on_vehicle = W["car_tr"] == encoded_vehicle
                    sessions = np.unique(W["seg_tr"][on_vehicle])
                    if len(sessions) < 4:
                        print(f"skip ds{d} car{vehicle}: fewer than 4 sessions")
                        _free(W)
                        continue
                    rng = np.random.default_rng(100000 * split + vehicle_index)
                    shuffled = np.array(sessions, copy=True)
                    rng.shuffle(shuffled)
                    n_val = max(1, int(math.ceil(0.20 * len(shuffled))))
                    val_sessions = shuffled[:n_val]
                    train_sessions = shuffled[n_val:]
                    train_mask = on_vehicle & np.isin(W["seg_tr"], train_sessions)
                    val_mask = on_vehicle & np.isin(W["seg_tr"], val_sessions)
                    TRs = _sub(W["TR"], train_mask)
                    VAs = _sub(W["TR"], val_mask)
                    seed = 42 + repeat
                    frames = []
                    for arm_key in arm_keys:
                        arm = ARM_DEFS[arm_key]
                        ABL.update(_ABL_FULL)
                        ABL.update(arm["abl"])
                        torch.manual_seed(seed)
                        model = _mk(arm["kind"], len(PACK_COLS))
                        if arm["pre"]:
                            fit_lab(
                                arm["kind"], model, W["LTR"],
                                max(1, epochs // 3), 512, seed,
                            )
                            fit_joint(
                                arm["kind"], model, None, TRs, W["TR"], False,
                                VAs, epochs, 128, patience, seed,
                                use_lab=False, lr=3e-4,
                            )
                        else:
                            fit_joint(
                                arm["kind"], model, None, TRs, W["TR"], False,
                                VAs, epochs, 128, patience, seed,
                                use_lab=False, lr=1e-3,
                            )
                        pred = _predict_many(arm["kind"], model, W["tes"])
                        frame = _strict_session_frame(
                            pred, W["y_all"], W["seg_all"], W["car_all"],
                            W["ib_all"], arm["name"], MIN_SEG_EV,
                        )
                        frames.append(frame)
                        del model
                        torch.cuda.empty_cache()
                    ABL.update(_ABL_FULL)
                    result = pd.concat(frames, ignore_index=True)
                    metrics = []
                    for arm_name, frame in result.groupby("arm", sort=False):
                        row = {
                            "dataset": d, "split": split,
                            "labeled_vehicle": int(vehicle), "repeat": repeat,
                            "q_ref_ah": float(q_one),
                            "n_train_sessions": int(len(train_sessions)),
                            "n_val_sessions": int(len(val_sessions)),
                            "n_train_snippets": int(train_mask.sum()),
                            "n_val_snippets": int(val_mask.sum()),
                            "arm": arm_name,
                        }
                        row.update(_strict_metrics(frame))
                        metrics.append(row)
                    _atomic_dump({
                        "metrics": pd.DataFrame(metrics),
                        "session_results": result,
                        "protocol": (
                            "One labeled vehicle only; Q_ref, training and "
                            "session-disjoint early stopping all use that vehicle."
                        ),
                    }, str(out_path))
                    print(
                        f"strict ds{d} s{split} car{vehicle} rep{repeat} "
                        f"finished in {(time.time() - started) / 60:.1f} min",
                        flush=True,
                    )
                    _free(W)
                    del W, TRs, VAs
                    gc.collect()
                    torch.cuda.empty_cache()
            del lab, X, meta
            gc.collect()
            torch.cuda.empty_cache()


# =============================================================================
# ANALYSIS OF SAVED run_ev_transformer FILES: no retraining
# Produces per-run, per-vehicle, paired, and diagnostic outputs.
# =============================================================================
def analyze_saved_files(paths):
    per_run_rows = []
    per_vehicle_frames = []
    session_frames = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        state = pickle.load(open(path, "rb"))
        c = state["common"]
        valid = c["ib"] & np.isfinite(c["rho_te"])
        for (k, run), unit in state["units"].items():
            for arm, pred in unit["P"].items():
                frame = _strict_session_frame(
                    pred, c["y"], c["seg"], c["car"], valid, arm, MIN_SEG_EV
                )
                if frame.empty:
                    continue
                row = {
                    "source": path.name, "dataset": state["meta"]["dataset"],
                    "split": state["meta"]["split"], "k": k, "run": run,
                    "arm": arm,
                    "selected_training_vehicles": ";".join(
                        str(int(x)) for x in unit["train_cars"]
                    ),
                    "n_selected_training_vehicles": int(len(unit["train_cars"])),
                    "n_training_snippets": int(unit["n_train_rows"]),
                }
                row.update(_strict_metrics(frame))
                per_run_rows.append(row)
                vehicle_frame = frame.assign(
                    abs_error=frame.error.abs(), squared_error=frame.error ** 2
                ).groupby("test_vehicle").agg(
                    vehicle_mae=("abs_error", "mean"),
                    vehicle_rmse=("squared_error", lambda x: float(np.sqrt(x.mean()))),
                    n_sessions=("error", "size"),
                ).reset_index()
                for key in ("source", "dataset", "split", "k", "run", "arm",
                            "selected_training_vehicles"):
                    vehicle_frame[key] = row[key]
                per_vehicle_frames.append(vehicle_frame)
                for key in ("source", "dataset", "split", "k", "run", "arm"):
                    frame[key] = row[key]
                session_frames.append(frame)
    per_run = pd.DataFrame(per_run_rows)
    per_vehicle = pd.concat(per_vehicle_frames, ignore_index=True)
    sessions = pd.concat(session_frames, ignore_index=True)
    per_run.to_csv(OUT / "per_run_metrics.csv", index=False)
    per_vehicle.to_csv(OUT / "per_vehicle_metrics.csv", index=False)
    sessions.to_csv(OUT / "per_session_predictions.csv", index=False)

    paired_frames = []
    comparisons = [
        ("Proposed method field-only + rho", "Proposed method field-only, no rho"),
        ("Proposed method lab-pretrain, fine-tune on field", "Proposed method field-only + rho"),
        ("Proposed method lab-pretrain, fine-tune on field", "Proposed method field-only, no rho"),
    ]
    keys = ["source", "dataset", "split", "k", "run", "test_vehicle"]
    for arm_a, arm_b in comparisons:
        a = per_vehicle[per_vehicle.arm == arm_a]
        b = per_vehicle[per_vehicle.arm == arm_b]
        paired = a.merge(b, on=keys, suffixes=("_a", "_b"))
        if paired.empty:
            continue
        paired["comparison"] = f"{arm_a} minus {arm_b}"
        paired["paired_mae_difference"] = (
            paired.vehicle_mae_a - paired.vehicle_mae_b
        )
        paired["paired_rmse_difference"] = (
            paired.vehicle_rmse_a - paired.vehicle_rmse_b
        )
        paired_frames.append(paired)
    if paired_frames:
        pd.concat(paired_frames, ignore_index=True).to_csv(
            OUT / "paired_vehicle_differences.csv", index=False
        )
    return per_run, per_vehicle, sessions


def make_diagnostic_figure(path, arm="Proposed method lab-pretrain, fine-tune on field", k="all"):
    state = pickle.load(open(path, "rb"))
    c = state["common"]
    valid = c["ib"] & np.isfinite(c["rho_te"])
    candidates = []
    for (kk, run), unit in state["units"].items():
        if kk == k and arm in unit["P"]:
            candidates.append((run, unit))
    if not candidates:
        raise ValueError("No saved prediction for the requested arm and budget")
    run, unit = candidates[0]
    frame = _strict_session_frame(
        unit["P"][arm], c["y"], c["seg"], c["car"], valid, arm, MIN_SEG_EV
    )
    vehicle_mae = frame.assign(abs_error=frame.error.abs()).groupby(
        "test_vehicle"
    ).abs_error.mean().sort_values()
    targets = [
        vehicle_mae.index[max(0, int(round(0.50 * (len(vehicle_mae) - 1))))],
        vehicle_mae.index[max(0, int(round(0.90 * (len(vehicle_mae) - 1))))],
    ]
    selected = np.isin(c["car_tr"], unit["train_cars"])
    training_labels = 100.0 * np.asarray(c["y_tr"], dtype=np.float64)[selected]
    train_lo, train_hi = float(training_labels.min()), float(training_labels.max())
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex="col")
    for col, vehicle in enumerate(targets):
        f = frame[frame.test_vehicle == vehicle].sort_values("segment")
        x = np.arange(len(f))
        axes[0, col].plot(x, f.reference_soh, "k.-", label="Field reference")
        axes[0, col].plot(x, f.predicted_soh, ".-", label="Proposed method estimate")
        outside = (f.reference_soh < train_lo) | (f.reference_soh > train_hi)
        if outside.any():
            axes[0, col].scatter(
                x[outside.to_numpy()], f.reference_soh[outside],
                color="red", marker="x", s=45, label="Outside training SOH range",
            )
        axes[0, col].set_title(
            f"Vehicle {int(vehicle)}; MAE={vehicle_mae.loc[vehicle]:.3f} points"
        )
        axes[0, col].set_ylabel("SOH (percentage points)")
        axes[1, col].axhline(0, color="black", linewidth=0.8)
        axes[1, col].bar(x, f.error, width=0.8)
        gaps = np.flatnonzero(np.diff(f.segment.to_numpy()) > 1) + 1
        for g in gaps:
            axes[0, col].axvline(g - 0.5, color="gray", linestyle=":", linewidth=0.8)
            axes[1, col].axvline(g - 0.5, color="gray", linestyle=":", linewidth=0.8)
        axes[1, col].set_ylabel("Signed error")
        axes[1, col].set_xlabel("Charging sessions in time order")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        f"Diagnostic cases: median and 90th-percentile vehicle MAE; {arm}; k={k}"
    )
    fig.tight_layout()
    out = OUT / f"diagnostic_{Path(path).stem}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def summarize_strict_results():
    frames = []
    for path in sorted(OUT.glob("strict_ds*_s*_car*_rep*.pkl")):
        result = pickle.load(open(path, "rb"))
        frames.append(result["metrics"])
    if not frames:
        raise FileNotFoundError("No strict single-vehicle result files found")
    metrics = pd.concat(frames, ignore_index=True)
    metrics.to_csv(OUT / "strict_per_vehicle_metrics.csv", index=False)
    summary = metrics.groupby(
        ["dataset", "split", "arm"], as_index=False
    ).agg(
        session_rmse_mean=("session_rmse", "mean"),
        session_rmse_sd=("session_rmse", "std"),
        session_mae_mean=("session_mae", "mean"),
        vehicle_macro_mae_mean=("vehicle_macro_mae", "mean"),
        vehicle_macro_mae_sd=("vehicle_macro_mae", "std"),
        n_vehicle_runs=("labeled_vehicle", "size"),
        n_unique_labeled_vehicles=("labeled_vehicle", "nunique"),
    )
    summary.to_csv(OUT / "strict_summary.csv", index=False)
    return metrics, summary


def run_requested(which):
    """Run one job: 2x2, leakage, k1, strict, pp_control, pp_k1, strict_pp, analysis, strict_summary."""
    if which == "pp_control":
        run_pp_controlled()
    elif which == "pp_k1":
        run_exhaustive_k1(
            arm_keys=("pp_control_FL", "pp_control_PL"),
            stem="pp_exhaustive_k1",
        )
    elif which == "strict_pp":
        run_strict_single_vehicle(
            repeats=SEEDS_PER_VEHICLE,
            arm_keys=("pp_control_FL", "pp_control_PL"),
            prefix="strict_pp",
        )
    elif which == "2x2":
        run_complete_2x2()
    elif which == "leakage":
        run_leakage_test()
    elif which == "k1":
        run_exhaustive_k1()
    elif which == "strict":
        run_strict_single_vehicle(repeats=SEEDS_PER_VEHICLE)
    elif which == "analysis":
        original = [
            str(Path(os.environ.get("OUT_DIR", "./outputs")) / f"ev_transformer_ds{d}_s{s}{suffix}.pkl")
            for s in SPLITS for d in DATASETS_TO_RUN
            for suffix in ("", "_nr_r_pt")
        ]
        new = [
            str(path) for path in OUT.glob("*.pkl")
            if not path.name.startswith("strict_")
        ]
        return analyze_saved_files(original + new)
    elif which == "strict_summary":
        return summarize_strict_results()
    else:
        raise ValueError("Choose: 2x2, leakage, k1, strict, pp_control, pp_k1, strict_pp, analysis, strict_summary")
