"""Corrected PP trajectory and signed-error diagnostic panels."""

from pathlib import Path
import pickle
import string

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

# Run after diagnostic_experiments.py, so OUT, PP_ARM, MIN_SEG_EV and
# _strict_session_frame are already available.
FIG_DIR = Path(OUT) / "figs_paper"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BLUE = "#4C78A8"
ORANGE = "#E5864A"
DARK = "#333333"
RED = "#C44E52"
GAP_COLOR = "#BDBDBD"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.1,
    "savefig.facecolor": "white",
})


def _diagnostic_frame(dataset, split):
    """Return saved PP session predictions and the training SOH range."""
    path = Path(OUT) / f"pp_controlled_ds{dataset}_s{split}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Missing saved result: {path}")

    with path.open("rb") as handle:
        state = pickle.load(handle)

    common = state["common"]
    unit = state["units"][("all", 0)]
    valid = common["ib"] & np.isfinite(common["rho_te"])

    frame = _strict_session_frame(
        unit["P"][PP_ARM],
        common["y"],
        common["seg"],
        common["car"],
        valid,
        PP_ARM,
        MIN_SEG_EV,
    ).copy()

    # Decode original vehicle IDs, e.g. 1000056 -> 56.
    frame["test_vehicle"] = (
        frame["test_vehicle"].astype(np.int64) % 1_000_000
    )
    frame["absolute_error"] = frame["error"].abs()

    selected_training = np.isin(common["car_tr"], unit["train_cars"])
    training_soh = 100.0 * np.asarray(
        common["y_tr"], dtype=float
    )[selected_training]
    training_soh = training_soh[np.isfinite(training_soh)]
    if training_soh.size == 0:
        raise ValueError(f"No training labels for D{dataset}, split {split}.")

    training_range = (float(training_soh.min()), float(training_soh.max()))
    return frame, training_range


def _select_cases(frame):
    """Use the original median and 90th-percentile vehicle-MAE rule."""
    vehicle_mae = (
        frame.groupby("test_vehicle")["absolute_error"]
        .mean()
        .sort_values()
    )
    last = len(vehicle_mae) - 1
    if last < 0:
        raise ValueError("No valid test vehicles were found.")

    median_id = vehicle_mae.index[int(round(0.50 * last))]
    p90_id = vehicle_mae.index[int(round(0.90 * last))]
    return [
        ("median", int(median_id), float(vehicle_mae.loc[median_id])),
        ("90th percentile", int(p90_id), float(vehicle_mae.loc[p90_id])),
    ]


def _extended_gaps(frame):
    """
    Return only unusually large gaps between retained session indices.

    These are retained-session index gaps, not claims about elapsed days.
    The 95th-percentile rule prevents dense shading at ordinary boundaries.
    """
    frame = frame.sort_values("segment")
    segments = frame["segment"].to_numpy(dtype=float)
    if len(segments) < 2:
        return []

    gaps = np.diff(segments)
    positive = gaps[gaps > 1.0]
    if positive.size == 0:
        return []

    cutoff = max(1.0, float(np.percentile(positive, 95)))
    positions = np.flatnonzero(gaps > cutoff) + 1
    return [int(position) for position in positions]


def _style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.6)
    ax.grid(False)
    ax.margins(x=0.02)


def _shade_gaps(ax, gaps):
    for position in gaps:
        ax.axvspan(
            position - 0.65,
            position - 0.35,
            color=GAP_COLOR,
            alpha=0.30,
            linewidth=0,
            zorder=0,
        )


def _save_panel(fig, path):
    fig.savefig(
        path, dpi=450, bbox_inches="tight", pad_inches=0.025
    )
    plt.close(fig)


def _trajectory_panel(record, soh_limits, path):
    frame = record["frame"]
    train_lo, train_hi = record["training_range"]
    x = np.arange(len(frame))

    fig, ax = plt.subplots(
        figsize=(3.15, 2.20), constrained_layout=True
    )
    _shade_gaps(ax, record["gaps"])

    ax.plot(
        x, frame["reference_soh"], color=DARK,
        marker="o", markersize=2.0, markeredgewidth=0,
    )
    ax.plot(
        x, frame["predicted_soh"], color=BLUE,
        marker="o", markersize=1.8, markeredgewidth=0,
    )

    outside = (
        (frame["reference_soh"] < train_lo)
        | (frame["reference_soh"] > train_hi)
    ).to_numpy()
    if outside.any():
        ax.scatter(
            x[outside],
            frame["reference_soh"].to_numpy()[outside],
            color=RED, marker="x", s=24, linewidths=0.9,
            zorder=4,
        )

    ax.set_title(
        f"Vehicle {record['vehicle']} ({record['case']})", pad=3
    )
    ax.set_xlabel("Chronological test session")
    ax.set_ylabel("SOH (%)")
    ax.set_ylim(*soh_limits)
    _style_axis(ax)
    _save_panel(fig, path)


def _residual_panel(record, residual_limit, path):
    frame = record["frame"]
    x = np.arange(len(frame))

    fig, ax = plt.subplots(
        figsize=(3.15, 2.20), constrained_layout=True
    )
    _shade_gaps(ax, record["gaps"])
    ax.axhline(0.0, color=DARK, linewidth=0.7, zorder=1)
    ax.plot(
        x, frame["error"], color=ORANGE,
        linewidth=0.9, zorder=2,
    )

    ax.set_xlabel("Chronological test session")
    ax.set_ylabel(r"PP $-$ reference (points)")
    ax.set_ylim(-residual_limit, residual_limit)
    _style_axis(ax)
    _save_panel(fig, path)


def _shared_legend(path, show_gaps, show_outside):
    handles = [
        plt.Line2D(
            [0], [0], color=DARK, marker="o", markersize=3,
            markeredgewidth=0, linewidth=1.1,
            label="Field reference",
        ),
        plt.Line2D(
            [0], [0], color=BLUE, marker="o", markersize=3,
            markeredgewidth=0, linewidth=1.1,
            label="PP estimate",
        ),
        plt.Line2D(
            [0], [0], color=ORANGE, linewidth=1.2,
            label="Signed error",
        ),
    ]
    if show_gaps:
        handles.append(Patch(
            facecolor=GAP_COLOR, alpha=0.30, edgecolor="none",
            label="Session-index gap",
        ))
    if show_outside:
        handles.append(plt.Line2D(
            [0], [0], color=RED, marker="x", linestyle="none",
            markersize=5, markeredgewidth=1.0,
            label="Outside training SOH range",
        ))

    fig, ax = plt.subplots(figsize=(8.0, 0.34))
    ax.axis("off")
    ax.legend(
        handles=handles, loc="center", ncol=len(handles),
        frameon=False, fontsize=8, handlelength=2.0,
        columnspacing=1.4, handletextpad=0.55, borderaxespad=0,
    )
    fig.savefig(path, dpi=450, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def _prepare_records(split):
    records = []
    selection_rows = []

    for dataset in (1, 2):
        frame, training_range = _diagnostic_frame(dataset, split)
        cases = _select_cases(frame)

        for case, vehicle, mae in cases:
            selected = frame.loc[
                frame["test_vehicle"] == vehicle
            ].sort_values("segment").copy()
            if selected.empty:
                raise ValueError(
                    f"No sessions for D{dataset}, split {split}, "
                    f"vehicle {vehicle}."
                )

            gaps = _extended_gaps(selected)
            train_lo, train_hi = training_range
            outside = (
                (selected["reference_soh"] < train_lo)
                | (selected["reference_soh"] > train_hi)
            ).to_numpy()

            records.append({
                "dataset": dataset,
                "frame": selected,
                "case": case,
                "vehicle": vehicle,
                "training_range": training_range,
                "gaps": gaps,
                "has_outside": bool(outside.any()),
            })
            selection_rows.append({
                "dataset": f"D{dataset}",
                "paper_split": {100: 1, 103: 2}[split],
                "case": case,
                "vehicle": vehicle,
                "mae": mae,
                "extended_gap_count": len(gaps),
                "outside_training_range_count": int(outside.sum()),
                "training_soh_min": train_lo,
                "training_soh_max": train_hi,
            })

    return records, selection_rows


def make_pp_diagnostic_panels(split):
    """Create one shared legend and eight independent panels per split."""
    paper_split = {100: 1, 103: 2}[split]
    stem = f"fig_pp_diagnostics_s{paper_split}"
    records, selection_rows = _prepare_records(split)

    # Common y-axes only within each fleet's two comparable cases.
    # Each vehicle retains its own x-range to avoid large empty regions.
    soh_limits = {}
    residual_limits = {}
    for dataset in (1, 2):
        fleet_records = [r for r in records if r["dataset"] == dataset]
        values = np.concatenate([
            np.concatenate([
                r["frame"]["reference_soh"].to_numpy(dtype=float),
                r["frame"]["predicted_soh"].to_numpy(dtype=float),
            ])
            for r in fleet_records
        ])
        values = values[np.isfinite(values)]
        low, high = float(values.min()), float(values.max())
        padding = max(0.5, 0.04 * (high - low))
        soh_limits[dataset] = (low - padding, high + padding)
        residual_limits[dataset] = max(
            1.0,
            1.05 * max(float(r["frame"]["error"].abs().max()) for r in fleet_records),
        )

    _shared_legend(
        FIG_DIR / f"{stem}_legend.png",
        show_gaps=any(record["gaps"] for record in records),
        show_outside=any(record["has_outside"] for record in records),
    )

    selection = pd.DataFrame(selection_rows)
    for index, record in enumerate(records):
        trajectory_letter = string.ascii_lowercase[2 * index]
        residual_letter = string.ascii_lowercase[2 * index + 1]

        _trajectory_panel(
            record, soh_limits[record["dataset"]],
            FIG_DIR / f"{stem}_{trajectory_letter}.png",
        )
        _residual_panel(
            record, residual_limits[record["dataset"]],
            FIG_DIR / f"{stem}_{residual_letter}.png",
        )

        selection.loc[index, "trajectory_panel"] = trajectory_letter
        selection.loc[index, "residual_panel"] = residual_letter

    selection.to_csv(
        FIG_DIR / f"{stem}_selection.csv", index=False
    )

    print(f"\nCreated shared legend and panels a--h for Split {paper_split}:")
    print(selection.to_string(index=False))
    print(f"Fleet-specific common SOH limits: {soh_limits}")
    print(f"Fleet-specific common signed-error limits: {residual_limits}")
    print(f"Files saved in: {FIG_DIR}")

