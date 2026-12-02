"""Paper figure generation jobs. Each function creates separate panels."""



def make_token_construction_figure():
    """Recovered final separate-panel Fig. B generator (Session 156, Line 40)."""
    if "save_panel" not in globals():
        raise SystemExit("Figure setup was not loaded.")
    if LAB is None or 1 not in EV:
        raise SystemExit("Fig. B requires the laboratory NPZ and D1 field cache.")
    save_panel("figB_token_construction_a.png", "a", pB_voltage, figsize=(4.2, 2.4))
    save_panel("figB_token_construction_b.png", "b", pB_current, figsize=(4.2, 2.4))
    save_panel("figB_token_construction_c.png", "c", pB_qv, figsize=(3.8, 4.0))
    save_panel("figB_token_construction_d.png", "d", pB_tokens, figsize=(6.4, 1.9))
    print("figB ke 4 separate panels ho gaye")


def make_distribution_and_physics_figures():
    # ================================================================
    # CELL 1 -- SECTION 2 figures: figC (distributions) + figD (physics features)
    # (figC_b: lab spike ki wajah se field distributions squash ho jati thin -- y-axis clip)
    # (figD c,d: D2 ke rho outliers (~50) panel squash kar rahe the -- robust y-limit)
    # pehle CELL 0 chalana zaroori hai
    # ================================================================
    if "save_panel" not in globals():
        raise SystemExit("pehle CELL 0 chalao (setup + data load), phir ye cell chalao")
    if LAB is None or not EV:
        raise SystemExit("lab ya field data nahi mila -- CELL 0 ke prints dekho (LAB_NPZ / EV_DIR sahi hai?)")

    def pC_crate(ax):
        """mean current / pack capacity; lab spike (~80) ko clip kar ke field distributions visible."""
        _hist3(ax, LAB["im"][LAB["okl"]],
               FFEATS[1]["i_mean"], FFEATS[2]["i_mean"], "Mean current / pack capacity (1/h)")
        ax.set_ylim(0, 8)

    def pD_rho_clip(d):
        """cell0 wala pD_rho + robust y-limit (D2 mein chand outliers rho~50 tak ja kar
        poora panel squash kar dete hain; 99.5% quantile tak view rakhte hain)."""
        base = pD_rho(d)
        def _f(ax):
            base(ax)
            vals = []
            for s in SPLITS:
                if (d, s) in SESS:
                    se = SESS[(d, s)]
                    m = se["ib"] & np.isfinite(se["rho_te"]) & (se["rho_te"] > 0)
                    vals.append(se["rho_te"][m])
            if vals:
                v = np.concatenate(vals)
                ax.set_ylim(0, float(np.nanquantile(v, 0.995)) * 1.05)
        return _f

    # ---- figC_distributions (3 panels + shared legend strip) ----
    save_panel("figC_distributions_a.png", "a", pC_v, figsize=(3.4, 3.0))
    save_panel("figC_distributions_b.png", "b", pC_crate, figsize=(3.4, 3.0))
    save_panel("figC_distributions_c.png", "c", pC_soh, figsize=(3.4, 3.0))
    save_legend("figC_distributions")

    # ---- figD_physics_features (4 panels) ----
    save_panel("figD_physics_features_a.png", "a", p_slopes_lab, figsize=(3.1, 3.0))
    save_panel("figD_physics_features_b.png", "b", pD_lab_rho, figsize=(3.1, 3.0))
    save_panel("figD_physics_features_c.png", "c", pD_rho_clip(1), figsize=(3.1, 3.0))
    save_panel("figD_physics_features_d.png", "d", pD_rho_clip(2), figsize=(3.1, 3.0))

    print("SECTION 2 figures ho gaye (figC 3 + figD 4 = 7 panels + 1 legend strip)")


def make_schematics():
    # ================================================================
    # CELL 2 -- SECTION 3 schematics: fig_pipeline, fig_architecture, fig_batches
    # (ye single PNG hain, in ke andar panels nahi)
    # ================================================================
    if "save_panel" not in globals():
        raise SystemExit("pehle CELL 0 chalao (setup + data load), phir ye cell chalao")

    save_panel("fig_pipeline.png", "", draw_pipeline, figsize=(10, 3.2))
    save_panel("fig_architecture.png", "", draw_architecture, figsize=(10, 4.6))
    save_panel("fig_batches.png", "", draw_batches, figsize=(10, 3.4))

    print("SECTION 3 schematics ho gaye (3 files)")


def make_data_motivation_figure():
    # ================================================================
    # CELL 3 -- fig1_data_motivation (9 panels)
    # ================================================================
    if "save_panel" not in globals():
        raise SystemExit("pehle CELL 0 chalao (setup + data load), phir ye cell chalao")
    if LAB is None or not EV:
        raise SystemExit("lab ya field data nahi mila -- CELL 0 ke prints dekho")

    save_panel("fig1_data_motivation_a.png", "a", p1_voltage)
    save_panel("fig1_data_motivation_b.png", "b", p1_current)
    save_panel("fig1_data_motivation_c.png", "c", p_slopes_lab)
    save_panel("fig1_data_motivation_d.png", "d", p_dist(1))
    save_panel("fig1_data_motivation_e.png", "e", p_dist(2))
    save_panel("fig1_data_motivation_f.png", "f", p_rho(1))
    save_panel("fig1_data_motivation_g.png", "g", p_rho(2))
    save_panel("fig1_data_motivation_h.png", "h", p_box(1, arms=(NR, R, PT)))
    save_panel("fig1_data_motivation_i.png", "i", p_box(2, arms=(NR, R, PT)))
    save_legend("fig1_data_motivation")

    print("fig1 ke 9 panels + legend strip ho gaye")


def make_ablation_figure():
    # ================================================================
    # CELL 4 -- fig5_ablation_physics (8 panels, ablation reference = r)
    # ================================================================
    if "save_panel" not in globals():
        raise SystemExit("pehle CELL 0 chalao (setup + data load), phir ye cell chalao")

    def _full_arm():
        """ablation ka reference = r arm (paper ki ablation table ka 'Full physics-guided transformer' r ke values hai).
        pp ko reference NAHI banana -- pp alag run se ho sakta hai, pairing ghalat ho jati hai."""
        for a in (R, PP, PT):
            if have(a):
                return a
        return None

    FS = (3.2, 2.6)
    save_panel("fig5_ablation_physics_a.png", "a", p_ablation(1, "rmse"), figsize=FS)
    save_panel("fig5_ablation_physics_b.png", "b", p_ablation(2, "rmse"), figsize=FS)
    save_panel("fig5_ablation_physics_c.png", "c", p_ablation(1, "mae"), figsize=FS)
    save_panel("fig5_ablation_physics_d.png", "d", p_ablation(2, "mae"), figsize=FS)
    save_panel("fig5_ablation_physics_e.png", "e", p_law(1), figsize=FS)
    save_panel("fig5_ablation_physics_f.png", "f", p_law(2), figsize=FS)
    save_panel("fig5_ablation_physics_g.png", "g", p_perveh(1, PP, "rmse"), figsize=FS)
    save_panel("fig5_ablation_physics_h.png", "h", p_perveh(2, PP, "rmse"), figsize=FS)
    save_legend("fig5_ablation_physics")

    print("fig5 ke 8 panels + legend strip ho gaye (ablation reference: r arm)")


def make_main_results_figure():
    # ================================================================
    # CELL 5 -- fig2_main_results (9 panels, split labels "split 1/2")
    # ================================================================
    if "save_panel" not in globals():
        raise SystemExit("pehle CELL 0 chalao (setup + data load), phir ye cell chalao")

    def p_consistency(d):
        """split-to-split consistency at k=all; axis labels paper ke naam (split 1/2) se."""
        def _f(ax):
            _need_runs()
            lo, hi = np.inf, -np.inf
            for a in (NR, R, PT, PP):
                if not have(a):
                    continue
                x = RUNS[(RUNS.d == d) & (RUNS.arm == a) & (RUNS.k == "all") & (RUNS.s == SPLITS[0])].set_index("run").rmse
                y = RUNS[(RUNS.d == d) & (RUNS.arm == a) & (RUNS.k == "all") & (RUNS.s == SPLITS[1])].set_index("run").rmse
                j = x.to_frame("x").join(y.to_frame("y"), how="inner")
                if len(j):
                    ax.plot(j.x, j.y, AMARK[a], color=ACOL[a], ms=4, alpha=0.8, label=SHORT[a])
                    lo, hi = min(lo, j.x.min(), j.y.min()), max(hi, j.x.max(), j.y.max())
            if np.isfinite(lo):
                pad = 0.05 * (hi - lo + 1e-9)
                ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "--", color="#888888", lw=0.9)
                ax.legend(loc="upper left")
                ax._share_leg = True
            ax.set_xlabel("Session RMSE, split 1 (points)")
            ax.set_ylabel("Session RMSE, split 2 (points)")
        return _f

    save_panel("fig2_main_results_a.png", "a", p_curves(1, "rmse"))
    save_panel("fig2_main_results_b.png", "b", p_curves(2, "rmse"))
    save_panel("fig2_main_results_c.png", "c", p_benefit(1, "rmse"))
    save_panel("fig2_main_results_d.png", "d", p_benefit(2, "rmse"))
    save_panel("fig2_main_results_e.png", "e", p_violin(1))
    save_panel("fig2_main_results_f.png", "f", p_violin(2))
    save_panel("fig2_main_results_g.png", "g", p_consistency(1))
    save_panel("fig2_main_results_h.png", "h", p_consistency(2))
    save_panel("fig2_main_results_i.png", "i", p_heat, figsize=(3.7, 3.0))
    save_legend("fig2_main_results")

    print("fig2 ke 9 panels + legend strip ho gaye (split labels: split 1 / split 2)")


def make_prediction_quality_figure():
    # ================================================================
    # CELL 6 -- fig3_prediction_quality (9 panels, r arm)
    # ================================================================
    if "save_panel" not in globals():
        raise SystemExit("pehle CELL 0 chalao (setup + data load), phir ye cell chalao")

    save_panel("fig3_prediction_quality_a.png", "a", p_cloud(1, "1"))
    save_panel("fig3_prediction_quality_b.png", "b", p_cloud(1, "10"))
    save_panel("fig3_prediction_quality_c.png", "c", p_cloud(1, "all"))
    save_panel("fig3_prediction_quality_d.png", "d", p_cloud(2, "1"))
    save_panel("fig3_prediction_quality_e.png", "e", p_cloud(2, "10"))
    save_panel("fig3_prediction_quality_f.png", "f", p_cloud(2, "all"))
    save_panel("fig3_prediction_quality_g.png", "g", p_bias(1))
    save_panel("fig3_prediction_quality_h.png", "h", p_bias(2))
    save_panel("fig3_prediction_quality_i.png", "i", p_cdf(2, "10"))
    save_legend("fig3_prediction_quality")

    print("fig3 ke 9 panels + legend strip ho gaye")


def make_external_comparison_figure():
    # ================================================================
    # CELL 7 -- fig4_external_comparison (9 panels)
    # ================================================================
    if "save_panel" not in globals():
        raise SystemExit("pehle CELL 0 chalao (setup + data load), phir ye cell chalao")

    save_panel("fig4_external_comparison_a.png", "a", p4_curves(1))
    save_panel("fig4_external_comparison_b.png", "b", p4_curves(2))
    save_panel("fig4_external_comparison_c.png", "c", p4_score)
    save_panel("fig4_external_comparison_d.png", "d", p4_wins)
    save_panel("fig4_external_comparison_e.png", "e", p4_winrate)
    save_panel("fig4_external_comparison_f.png", "f", p4_time(1))
    save_panel("fig4_external_comparison_g.png", "g", p4_time(2))
    save_panel("fig4_external_comparison_h.png", "h", p4_snipsess(1))
    save_panel("fig4_external_comparison_i.png", "i", p4_snipsess(2))
    save_legend("fig4_external_comparison")

    print("fig4 ke 9 panels + legend strip ho gaye")


def make_mae_figure_and_checks():
    # ================================================================
    # CELL 8 -- fig6_mae_supplementary (8 panels) + Table 2/3 number check
    # ================================================================
    if "save_panel" not in globals():
        raise SystemExit("pehle CELL 0 chalao (setup + data load), phir ye cell chalao")

    FS = (3.2, 2.6)
    save_panel("fig6_mae_supplementary_a.png", "a", p_curves(1, "mae"), figsize=FS)
    save_panel("fig6_mae_supplementary_b.png", "b", p_curves(2, "mae"), figsize=FS)
    save_panel("fig6_mae_supplementary_c.png", "c", p_benefit(1, "mae"), figsize=FS)
    save_panel("fig6_mae_supplementary_d.png", "d", p_benefit(2, "mae"), figsize=FS)
    save_panel("fig6_mae_supplementary_e.png", "e", p_cdf(1, "10"), figsize=FS)
    save_panel("fig6_mae_supplementary_f.png", "f", p_box(1, arms=(R,)), figsize=FS)
    save_panel("fig6_mae_supplementary_g.png", "g", p_box(2, arms=(R,)), figsize=FS)
    save_panel("fig6_mae_supplementary_h.png", "h", p_perveh(1, PP, "mae"), figsize=FS)
    save_legend("fig6_mae_supplementary")

    print("fig6 ke 8 panels + legend strip ho gaye")

    # ---------------- Table 2 / Table 3 ke numbers ka check ----------------
    def _row(d, a):
        out = []
        for k in KS:
            df = RUNS[(RUNS.d == d) & (RUNS.arm == a) & (RUNS.k == k)]
            out.append(f"{df.rmse.mean():5.2f}/{df.mae.mean():5.2f}" if len(df) else "    -    ")
        return " | ".join(out)

    print("\nTABLE 2 / TABLE 3 check -- session RMSE/MAE per k (SOH points, mean over splits 100 & 103)")
    for d in DS:
        print(f"\n D{d}:        " + " | ".join(f"k={k:>4s}   " for k in KS))
        for a in (NR, R, PT, PP, MEAN, GCNN, GPR):
            if have(a):
                print(f"   {SHORT[a]:>5s}:  " + _row(d, a))


def print_paper_value_checks():
    # ================================================================
    # CELL 9 -- fillme VALUES  (CELL 0 ke baad chalao; koi figure nahi banta)
    #    paper ke \fillme{...} markers mein se jo values data se nikal sakti
    #    hain, ye cell sab print karta hai:
    #      (1) D1/D2 ke vehicles (total + train/val/test) aur charging sessions
    #      (2) PCC(session rho, session SOH)  -- D1 aur D2
    #      (3) D2 k=10: kitne % sessions 2 points ke andar (r arm)
    #      (4) training time (seconds) ka range
    #      (5) session fusion se kitne % error kam hota hai
    #    baaki markers (pack Ah, period, GPU model, citations, funding,
    #    authors) data mein nahi hote -- wo aap ko khud likhne hain.
    # ================================================================
    if "SESS" not in globals():
        raise SystemExit("pehle CELL 0 chalao (setup + data load), phir ye cell chalao")

    # ---------- (1) vehicles + charging sessions ----------
    print("=" * 66)
    print("(1) VEHICLES aur CHARGING SESSIONS")
    print("    Section 2.1: 'D1 contains __ vehicles', '__ charging sessions'")
    print("    Section 4.1: 'D1 contains __/__/__ vehicles (train/val/test)'")
    print("=" * 66)

    # har (d, split) ki sab se bhari pkl file (train/val cars wahin se milte hain)
    _best = {}
    for _p in _find_result_files("pkl"):
        try:
            _st = pickle.load(open(_p, "rb"))
            if "units" not in _st or "common" not in _st:
                continue
        except Exception:
            continue
        _m = re.search(r"ds(\d+)[^\d]*_s(\d+)", os.path.basename(_p))
        if _m:
            _d, _s = int(_m.group(1)), int(_m.group(2))
        else:
            _d, _s = int(_st["meta"].get("dataset", 0)), int(_st["meta"].get("split", 0))
        if _d not in DS or _s not in SPLITS:
            continue
        if (_d, _s) not in _best or len(_st["units"]) > len(_best[(_d, _s)]["units"]):
            _best[(_d, _s)] = _st

    for d in DS:
        # fleet ke TOTAL vehicles + sessions (field cache ki meta se -- ye split se independent hai)
        if d in EV:
            _meta = EV[d][1]
            n_cars = int(_meta["car"].nunique())
            n_sess = int(_meta.groupby(["car", "charge_segment"]).ngroups)
            print(f"{DN[d]} TOTAL: {n_cars} vehicles, {n_sess} charging sessions   <-- Section 2.1 mein ye likho")
        # train/val/test (har split ki apni partition)
        for s in SPLITS:
            if (d, s) not in _best:
                continue
            _st = _best[(d, s)]
            _uall = None
            for (_k, _sub), _u in _st["units"].items():
                if str(_k) == "all":                       # k=all wali unit ka train pool = saare train cars
                    _uall = _u
                    break
            if _uall is None:                              # all na mile to sab se badi train list lo
                _uall = max(_st["units"].values(), key=lambda u: len(np.asarray(u["train_cars"])))
            tr = np.unique(np.asarray(_uall["train_cars"]))
            va = np.unique(np.asarray(_uall.get("val_cars", [])))
            se = SESS[(d, s)]
            te = np.unique(np.asarray(se["car_s"])[se["use"]])
            ov = len(set(tr.tolist()) & set(te.tolist()))
            print(f"{DN[d]} split {SPLITS.index(s) + 1}: train {len(tr)} / val {len(va)} / test {len(te)} vehicles"
                  f"   (train/test overlap = {ov}, 0 hona chahiye)")
        print(f"--> tex Section 4.1 mein {DN[d]} ke liye: train/val/test = upar wali teen values (donon splits ki same honi chahiye; warna split 1 wali lo)")

    # ---------- (2) PCC(session rho, session SOH) ----------
    print()
    print("=" * 66)
    print("(2) PCC(session rho, session SOH)")
    print("    Section 4.1: 'the PCC between the two quantities is __ for D1 and __ for D2'")
    print("=" * 66)
    for d in DS:
        _rho_all, _y_all = [], []
        for s in SPLITS:
            if (d, s) not in SESS:
                continue
            se = SESS[(d, s)]
            m = se["use"] & np.isfinite(se["rho_s"]) & (se["rho_s"] > 0)
            r_ = float(np.corrcoef(se["rho_s"][m], se["y_s"][m])[0, 1])
            print(f"{DN[d]} split {SPLITS.index(s) + 1}: PCC = {r_:.3f}  ({int(m.sum())} sessions)")
            _rho_all.append(se["rho_s"][m])
            _y_all.append(se["y_s"][m])
        if _rho_all:
            rp = float(np.corrcoef(np.concatenate(_rho_all), np.concatenate(_y_all))[0, 1])
            print(f"--> tex mein {DN[d]} ke liye: PCC = {rp:.2f}   (donon splits ke test sessions mila kar)")

    # ---------- (3) D2, k=10: sessions within 2 points ----------
    print()
    print("=" * 66)
    print("(3) D2, k=10: kitne % sessions 2 points ke andar")
    print("    Section 5.1: 'about __% of the D2 sessions are estimated within two points at k=10'")
    print("=" * 66)
    for arm, tag in [(R, "r"), (PT, "pt"), (PP, "pp")]:
        fr = []
        for (d_, s_, k_, run_, a_), (p_s, y_s, _c) in PS.items():
            if d_ == 2 and k_ == "10" and a_ == arm:
                fr.append(float(np.mean(np.abs(p_s - y_s) <= 0.02)))   # 2 percentage points = 0.02
        if fr:
            print(f"arm {tag}: {100 * np.mean(fr):.1f}% sessions within 2 points   ({len(fr)} runs, donon splits)")
    print("--> tex mein r arm wali value likho (sentence r arm ke bare mein hai)")

    # ---------- (4) training time ----------
    print()
    print("=" * 66)
    print("(4) TRAINING TIME")
    print("    Section 5.4: 'remains between __ s and __ s per run'")
    print("=" * 66)
    _df = RUNS[RUNS.arm.isin([R, PT, PP])].dropna(subset=["secs"])
    if len(_df):
        for d in DS:
            _dd = _df[_df.d == d]
            if len(_dd):
                print(f"{DN[d]}: min {_dd.secs.min():.0f} s, max {_dd.secs.max():.0f} s per run"
                      f"   (k=all par mean {_dd[_dd.k == 'all'].secs.mean():.0f} s)")
        print(f"--> tex mein: donon fleets mila kar min {_df.secs.min():.0f} s aur max {_df.secs.max():.0f} s")
        print("    k ke hisaab se mean seconds (linear growth ka check):")
        print(_df.groupby("k").secs.mean().reindex(KS).round(0).to_string())
    else:
        print("secs NAHI mili (training files mein time save nahi hua) -- ye value training log se khud likhni hogi")

    # ---------- (5) session fusion improvement ----------
    print()
    print("=" * 66)
    print("(5) SESSION FUSION improvement")
    print("    Section 5.4: 'the session fusion reduces the error by about __%'")
    print("=" * 66)
    _df = RUNS[RUNS.arm.isin([R, PT, PP])].dropna(subset=["snip"])
    if len(_df):
        _imp = 100 * (_df.snip - _df.rmse) / _df.snip                 # snippet RMSE -> session RMSE
        for d in DS:
            _m = (_df.d == d).values
            if _m.any():
                print(f"{DN[d]}: mean improvement {_imp[_m].mean():.1f}%")
        print(f"--> tex mein: donon fleets mila kar {_imp.mean():.1f}% (about {_imp.mean():.0f}%)")
    else:
        print("snip column NAHI mili (purani results files?) -- ye value nahi nikal sakti")

    # ---------- (6) jo values CODE se NAHI mil sakti ----------
    print()
    print("=" * 66)
    print("(6) ye markers aap ko KHUD likhne honge (data/code mein nahi hote):")
    print("=" * 66)
    print(" - pack Ah (D1 aur D2)            -- battery pack ki nominal capacity (BMS specs se)")
    print(" - observation period (D1, D2)    -- fleet data kis date se kis date tak hai")
    print(" - GPU model                      -- training jis GPU par hui (e.g. RTX 4090)")
    print(" - 5 citations (deng2022, che2023, liu2024, tao2024, d1d2data) -- Google Scholar se complete reference")
    print(" - funding number                 -- grant ka number")
    print(" - authors / emails / affiliations / CRediT roles")
    print(" - data availability statement    -- data kahan milega ya 'available on request'")
    print()
    print("CELL 9 complete -- upar '-->' wali lines ki values seedha tex ke \\fillme{...} mein likho")


def make_trajectory_figure():
    # CELL 10 — SOH trajectory figure (runs AFTER CELL 0, no editing needed)
    # Saves fig7_trajectory_a.png (D1) and fig7_trajectory_b.png (D2)
    import os
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT = os.environ.get("FIG_DIR", "./outputs/figs_paper")
    os.makedirs(OUT, exist_ok=True)

    KK, ARM = 10, "r"     # budget and arm to visualize
    N_CARS = 2            # example test vehicles per fleet

    def pick_ps(d, s):
        cands = sorted(k for k in PS if k[0] == d and k[1] == s
                       and k[2] == KK and k[4] == ARM)
        return PS[cands[0]] if cands else None

    for d, panel in [(1, "a"), (2, "b")]:
        meta, q0 = EV[d][1], EV[d][2]
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        shown = False
        for s in SPLITS:
            ent = pick_ps(d, s)
            if ent is None:
                print(f"D{d} split {s}: no {ARM} predictions at k={KK}, skipped")
                continue
            p_s, y_s, car_s = ent
            order = np.argsort(meta["mileage"].values)
            cars = [c for c in meta["car"].values[order]
                    if c in set(car_s)]
            for ci, car in enumerate(cars[:N_CARS]):
                mask = car_s == car
                if mask.sum() < 3:
                    continue
                cap = float(meta.loc[meta["car"] == car, "capacity"].iloc[0])
                true_soh = 100.0 * cap / q0
                mil = meta.loc[meta["car"] == car, "mileage"].mean()
                pred = 100.0 * np.asarray(p_s, dtype=float)[mask] / q0
                idx = np.arange(mask.sum())
                ax.plot(idx, np.full(mask.sum(), true_soh), "--",
                        color=f"C{ci}", lw=1.2,
                        label=("vehicle label" if not shown else None))
                ax.plot(idx, pred, "-", color=f"C{ci}", lw=1.4,
                        label=(f"car {car} pred. ({int(mil)} km)"
                               if not shown else None))
                shown = True
        ax.set_xlabel("session index (chronological)")
        ax.set_ylabel("SOH (%)")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        path = os.path.join(OUT, f"fig7_trajectory_{panel}.png")
        fig.savefig(path, dpi=300)
        plt.close(fig)
        print("saved", path)
    print("done. Files:", [f for f in os.listdir(OUT) if f.startswith("fig7")])
