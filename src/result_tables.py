"""RMSE and MAE tables from saved experiment states."""

import os

OUT_DIR_ABL = os.environ.get("OUT_DIR_ABL", os.environ.get("OUT_DIR", "./outputs"))


def report_result_tables():
    # ==================== RMSE + MAE tables: per split + mean (run now — ablation is finished) ====================
    # Koi training nahi — saved pkl files se dono metrics, har split alag + dono splits ka mean.
    import os, pickle
    import numpy as np, pandas as pd

    FULL = "Proposed method field-only + rho"
    MAIN_ORDER = [("Proposed method field-only, no rho",                   "nr (no lab knowledge)"),
                  (FULL,                                       "r (rho)"),
                  ("Proposed method lab-pretrain, fine-tune on field",     "pt (pretrain)")]
    ABL_ORDER = [(FULL,                                "Full Proposed method (all inputs)"),
                 ("Proposed method field-only, no rho",            "No rho token"),
                 ("Proposed method field-only, no physics tokens", "No physics tokens"),
                 ("Proposed method field-only, no pack tokens",    "No pack tokens"),
                 ("Proposed method field-only, no waveform tokens","No waveform tokens")]


    def evaluate_state2(state):
        """evaluate_state + MAE columns (session and snippet level, SOH points)."""
        df, info = evaluate_state(state)
        c = state["common"]
        y = c["y"].astype(np.float64)
        ib = c["ib"] & np.isfinite(c["rho_te"])
        codes, _ = pd.factorize(c["seg"])
        n = codes.max() + 1
        y_s = np.bincount(codes, weights=y, minlength=n) / np.maximum(np.bincount(codes, minlength=n), 1)
        vals = {}
        for (k, sub), u in state["units"].items():
            for name, P in u["P"].items():
                P = P.astype(np.float64)
                nv, p_s = _sess_mean(codes, n, ib, P)
                use = nv >= MIN_SEG_EV
                vals[(k, sub, canonical_method_name(name))] = (100 * float(np.mean(np.abs(p_s[use] - y_s[use]))),
                                                               100 * float(np.mean(np.abs(P - y))))
        df["sess_mae"] = [vals.get((k, r, a), (np.nan, np.nan))[0] for k, r, a in zip(df.k, df.run, df.arm)]
        df["snip_mae"] = [vals.get((k, r, a), (np.nan, np.nan))[1] for k, r, a in zip(df.k, df.run, df.arm)]
        return df, info


    def _load_frames(pairs_fn, datasets=(1, 2), splits=(100, 103)):
        frames = []
        for d in datasets:
            for s in splits:
                for p, keep in pairs_fn(d, s):
                    import glob
                    paths = [p] if os.path.exists(p) else sorted(glob.glob(
                        os.path.join(os.path.dirname(p), os.path.basename(p).replace("ev_transformer_", "ev*_"))
                    ))
                    if not paths:
                        print(f"  [missing] {p}"); continue
                    for path in paths:
                        df_, _ = evaluate_state2(pickle.load(open(path, "rb")))
                        df_ = df_[df_.arm.isin(keep)].copy()
                        df_["ds"], df_["split"] = d, s
                        frames.append(df_)
        if not frames:
            return None
        combined = pd.concat(frames, ignore_index=True)
        return combined.drop_duplicates(
            subset=["ds", "split", "k", "run", "arm"], keep="first"
        )


    def _print_rmse_mae(df, order, csv_name, datasets=(1, 2), splits=(100, 103)):
        ks_order = [1, 3, 10, 30, "all"]
        summ = []
        for d in datasets:
            dfd = df[df.ds == d]
            if dfd.empty:
                continue
            for s in list(splits) + ["mean"]:
                if s == "mean":
                    per_split = dfd.groupby(["arm", "k", "split"], as_index=False)[["sess", "sess_mae"]].mean()
                    tab = per_split.groupby(["arm", "k"], as_index=False)[["sess", "sess_mae"]].mean()
                    label = f"mean over splits {splits}"
                else:
                    tab = dfd[dfd.split == s].groupby(["arm", "k"], as_index=False)[["sess", "sess_mae"]].mean()
                    label = f"split {s}"
                print(f"\n================= D{d} — {label} — session level =================")
                sub = "Model".ljust(28) + "|" + "RMSE (SOH points)".center(47) + "|" + "MAE (SOH points)".center(47)
                cols = "".ljust(28) + "|" + "".join(f"k={k}".rjust(9) for k in ks_order) + "  |" + "".join(f"k={k}".rjust(9) for k in ks_order)
                print(sub + "\n" + cols + "\n" + "-" * len(cols))
                for full_name, short in order:
                    row = tab[tab.arm == full_name].set_index("k")
                    print(short.ljust(28) + "|" + "".join(f"{row.sess.get(k, np.nan):9.3f}" for k in ks_order) + "  |"
                                           + "".join(f"{row.sess_mae.get(k, np.nan):9.3f}" for k in ks_order))
                    for k in ks_order:
                        summ.append(dict(ds=d, split=s, arm=short, k=k,
                                         rmse=row.sess.get(k, np.nan), mae=row.sess_mae.get(k, np.nan)))
        out = pd.DataFrame(summ)
        out.to_csv(f"{OUT_DIR_ABL}/{csv_name}", index=False)
        print(f"\nwritten: {OUT_DIR_ABL}/{csv_name}")
        return out


    print("########## MAIN RESULTS (transfer arms) ##########")
    df_main = _load_frames(lambda d, s: [
        (f"{OUT_DIR_ABL}/ev_transformer_ds{d}_s{s}.pkl", {n for n, _ in MAIN_ORDER}),
        (f"{OUT_DIR_ABL}/ev_transformer_ds{d}_s{s}_nr_r_pt.pkl", {n for n, _ in MAIN_ORDER}),
    ])
    if df_main is not None:
        out_main = _print_rmse_mae(df_main, MAIN_ORDER, "main_results_rmse_mae.csv")

    print("\n\n########## INPUT-COMPONENT ABLATION ##########")
    df_abl = _load_frames(lambda d, s: [
        (f"{OUT_DIR_ABL}/ev_transformer_ds{d}_s{s}.pkl", {FULL, "Proposed method field-only, no rho"}),
        (f"{OUT_DIR_ABL}/ev_transformer_ds{d}_s{s}_nr_r_pt.pkl", {FULL, "Proposed method field-only, no rho"}),
        (f"{OUT_DIR_ABL}/ev_transformer_ds{d}_s{s}_ablation_inputs.pkl", {n for n, _ in ABL_ORDER[2:]}),
    ])
    if df_abl is not None:
        out_abl = _print_rmse_mae(df_abl, ABL_ORDER, "ablation_rmse_mae.csv")
