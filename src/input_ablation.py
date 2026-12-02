"""physics-guided transformer input-token group ablation."""

# ==================== Proposed method input-component ablation — FULL RUN ====================
# Is cell ma kuch change nahi karna — bas paste kar ke run kar dein.
# 3 naye arms (no physics / no pack / no waveform) train honge; Full (r) aur No-rho (nr)
# purani _nr_r_pt.pkl files sy reuse honge. Khatam hone par D1/D2 tables khud print hongi.
import os, pickle, time
import numpy as np, pandas as pd

QUICK = os.environ.get("QUICK", "0") == "1"
ABL_SUF = "_ablation_inputs"
ABL_ARMS = ["nophys", "nopack", "nowave"]

ARM_DEFS.update({
    "nophys": A("Proposed method field-only, no physics tokens",  abl=dict(phys=False), use_lab=False),
    "nopack": A("Proposed method field-only, no pack tokens",     abl=dict(pack=False), use_lab=False),
    "nowave": A("Proposed method field-only, no waveform tokens", abl=dict(chan=False), use_lab=False),
})

DATASETS_ABL, SPLITS_ABL = (1, 2), (100, 103)
KS_ABL = (1, 3, 10, 30, "all")
EV_DIR     = globals().get("EV_DIR", os.environ.get("EV_DIR", "./data/ev_cache"))
LAB_NPZ    = globals().get("LAB_NPZ", os.environ.get("LAB_NPZ", "./data/tju_snippets.npz"))
OUT_DIR_ABL = globals().get("OUT_DIR", os.environ.get("OUT_DIR", "./outputs"))


def run_ablation():
    lab_ = dict(np.load(LAB_NPZ))
    ks = ("all",) if QUICK else KS_ABL
    for s in (SPLITS_ABL[:1] if QUICK else SPLITS_ABL):
        for d in DATASETS_ABL:
            X, meta = load_ev(EV_DIR, d)
            path = f"{OUT_DIR_ABL}/ev_transformer_ds{d}_s{s}{ABL_SUF}{'_quick' if QUICK else ''}.pkl"
            print(f"\n#### ablation ds{d} | split {s} | arms {ABL_ARMS} | budgets {list(ks)} -> {path}", flush=True)
            t0 = time.time()
            run_ev_transformer(d, X, meta, lab_, ABL_ARMS, ks, s, (1 if QUICK else 20), path, use_mileage=False)
            print(f"ds{d} split {s} finished in {(time.time() - t0) / 3600:.2f} h", flush=True)
            del X


FULL = "Proposed method field-only + rho"
ORDER = [(FULL,                                "Full Proposed method (all inputs)"),
         ("Proposed method field-only, no rho",            "No rho token"),
         ("Proposed method field-only, no physics tokens", "No physics tokens"),
         ("Proposed method field-only, no pack tokens",    "No pack tokens"),
         ("Proposed method field-only, no waveform tokens","No waveform tokens")]


def report_ablation():
    frames = []
    for d in DATASETS_ABL:
        for s in SPLITS_ABL:
            jobs = [(f"{OUT_DIR_ABL}/ev_transformer_ds{d}_s{s}.pkl", {FULL, "Proposed method field-only, no rho"}),
                    (f"{OUT_DIR_ABL}/ev_transformer_ds{d}_s{s}_nr_r_pt.pkl", {FULL, "Proposed method field-only, no rho"}),
                    (f"{OUT_DIR_ABL}/ev_transformer_ds{d}_s{s}{ABL_SUF}.pkl", {n for n, _ in ORDER[2:]})]
            for p, keep in jobs:
                import glob
                paths = [p] if os.path.exists(p) else sorted(glob.glob(
                    os.path.join(os.path.dirname(p), os.path.basename(p).replace("ev_transformer_", "ev*_"))
                ))
                if not paths:
                    print(f"  [missing] {p}"); continue
                for path in paths:
                    df_, _ = evaluate_state(pickle.load(open(path, "rb")))
                    df_ = df_[df_.arm.isin(keep)].copy()
                    df_["ds"], df_["split"] = d, s
                    frames.append(df_)
    if not frames:
        print("no result files found"); return None
    df = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["ds", "split", "k", "run", "arm"], keep="first"
    )
    ks_order = [1, 3, 10, 30, "all"]
    summ = []
    for d in DATASETS_ABL:
        dfd = df[df.ds == d]
        if dfd.empty:
            continue
        per_split = dfd.groupby(["arm", "k", "split"], as_index=False).sess.mean()
        tab = per_split.groupby(["arm", "k"], as_index=False).sess.mean()
        print(f"\n===================== D{d} — session-level RMSE (SOH points), mean over splits {SPLITS_ABL} =====================")
        hdr = "Model".ljust(28) + "".join(f"k={k}".rjust(9) for k in ks_order)
        print(hdr + "\n" + "-" * len(hdr))
        for full_name, short in ORDER:
            row = tab[tab.arm == full_name].set_index("k").sess
            print(short.ljust(28) + "".join(f"{row.get(k, np.nan):9.3f}" for k in ks_order))
            for k in ks_order:
                summ.append(dict(ds=d, arm=short, k=k, sess_rmse=row.get(k, np.nan)))
        print(f"\n----- D{d} — paired difference vs Full: ablated - Full (positive = the removed input HELPS; bracket = % runs worse) -----")
        hdr = "Model".ljust(28) + "".join(f"k={k}".rjust(17) for k in ks_order)
        print(hdr + "\n" + "-" * len(hdr))
        full_df = dfd[dfd.arm == FULL].set_index(["split", "k", "run"]).sess
        for full_name, short in ORDER[1:]:
            abl_df = dfd[dfd.arm == full_name].set_index(["split", "k", "run"]).sess
            cells = []
            for k in ks_order:
                a_ = abl_df.xs(k, level="k", drop_level=True) if k in abl_df.index.get_level_values("k") else None
                b_ = full_df.xs(k, level="k", drop_level=True) if k in full_df.index.get_level_values("k") else None
                if a_ is None or b_ is None:
                    cells.append("        -       "); continue
                j = a_.index.intersection(b_.index)
                if len(j) == 0:
                    cells.append("        -       "); continue
                diff = (a_[j] - b_[j]).values
                cells.append(f"{diff.mean():+6.3f} ({100 * np.mean(diff > 0):3.0f}%)")
            print(short.ljust(28) + "".join(c.rjust(17) for c in cells))
    out = pd.DataFrame(summ)
    csv_path = f"{OUT_DIR_ABL}/ablation_inputs_summary.csv"
    out.to_csv(csv_path, index=False)
    print(f"\nsummary written to {csv_path}")
    return df


