"""Saved-result analyses for restricted supervision and operating conditions."""



def analyze_pp_exhaustive():
    # PP exhaustive k=1 analysis: no retraining
    from pathlib import Path

    pp_paths = [
        OUT / f"pp_exhaustive_k1_ds{d}_s{s}.pkl"
        for d in (1, 2)
        for s in (100, 103)
    ]

    for path in pp_paths:
        assert path.exists(), f"Missing file: {path}"

    # Existing saved-state reader
    pp_runs, pp_vehicles, pp_sessions = analyze_saved_files(pp_paths)

    assert not pp_runs.empty
    assert set(pp_runs["k"]) == {1}

    pp_runs["labeled_vehicle"] = (
        pp_runs["selected_training_vehicles"].astype(int)
    )

    # Save with PP-specific names
    pp_runs.to_csv(OUT / "pp_exhaustive_run_metrics.csv", index=False)
    pp_vehicles.to_csv(OUT / "pp_exhaustive_vehicle_metrics.csv", index=False)
    pp_sessions.to_csv(OUT / "pp_exhaustive_session_predictions.csv", index=False)

    # Confirm expected run counts
    print("\nRUN COUNTS")
    print(
        pp_runs.groupby(["dataset", "split", "arm"])
        .size()
        .rename("n_runs")
        .to_string()
    )

    # Main k=1 results
    pp_summary = (
        pp_runs.groupby(["dataset", "split", "arm"])
        .agg(
            n_runs=("run", "size"),
            n_vehicles=("labeled_vehicle", "nunique"),
            RMSE_mean=("session_rmse", "mean"),
            RMSE_sd=("session_rmse", "std"),
            RMSE_median=("session_rmse", "median"),
            MAE_mean=("session_mae", "mean"),
            MAE_sd=("session_mae", "std"),
            MAE_median=("session_mae", "median"),
            vehicle_macro_MAE=("vehicle_macro_mae", "mean"),
        )
        .reset_index()
    )

    pp_summary.to_csv(OUT / "pp_exhaustive_summary.csv", index=False)

    # Paired comparison: lab-pretrain minus field-only
    # Negative difference means laboratory pretraining is better.
    field_name = "PP field-only, physics loss on"
    pretrain_name = "PP lab-pretrain, physics loss on"

    pair_keys = ["dataset", "split", "run", "labeled_vehicle"]

    field = pp_runs[pp_runs.arm == field_name]
    pretrain = pp_runs[pp_runs.arm == pretrain_name]

    paired = pretrain.merge(
        field,
        on=pair_keys,
        suffixes=("_pretrain", "_field"),
        validate="one_to_one",
    )

    paired["delta_RMSE"] = (
        paired.session_rmse_pretrain - paired.session_rmse_field
    )
    paired["delta_MAE"] = (
        paired.session_mae_pretrain - paired.session_mae_field
    )
    paired["delta_vehicle_macro_MAE"] = (
        paired.vehicle_macro_mae_pretrain
        - paired.vehicle_macro_mae_field
    )

    paired.to_csv(OUT / "pp_exhaustive_paired_runs.csv", index=False)

    paired_summary = (
        paired.groupby(["dataset", "split"])
        .agg(
            n_pairs=("run", "size"),
            delta_RMSE_mean=("delta_RMSE", "mean"),
            delta_RMSE_median=("delta_RMSE", "median"),
            RMSE_pretrain_better=("delta_RMSE", lambda x: int((x < 0).sum())),
            delta_MAE_mean=("delta_MAE", "mean"),
            delta_MAE_median=("delta_MAE", "median"),
            MAE_pretrain_better=("delta_MAE", lambda x: int((x < 0).sum())),
            delta_macro_MAE_mean=("delta_vehicle_macro_MAE", "mean"),
        )
        .reset_index()
    )

    paired_summary.to_csv(
        OUT / "pp_exhaustive_paired_summary.csv", index=False
    )

    # Separate labelled-vehicle selection variability from optimization-seed variability
    variability_rows = []

    for (d, s, arm), group in pp_runs.groupby(["dataset", "split", "arm"]):
        for metric in (
            "session_rmse",
            "session_mae",
            "vehicle_macro_mae",
        ):
            vehicle_means = group.groupby("labeled_vehicle")[metric].mean()
            vehicle_variances = group.groupby("labeled_vehicle")[metric].var(ddof=1)

            variability_rows.append({
                "dataset": d,
                "split": s,
                "arm": arm,
                "metric": metric,
                "selection_sd_between_vehicles": vehicle_means.std(ddof=1),
                "optimization_sd_within_vehicles": np.sqrt(
                    vehicle_variances.mean()
                ),
            })

    variability = pd.DataFrame(variability_rows)
    variability.to_csv(
        OUT / "pp_exhaustive_selection_seed_variability.csv",
        index=False,
    )

    print("\nMAIN EXHAUSTIVE k=1 SUMMARY")
    print(pp_summary.round(4).to_string(index=False))

    print("\nPAIRED PRETRAINING EFFECT: PRETRAIN MINUS FIELD-ONLY")
    print("Negative delta = pretraining better")
    print(paired_summary.round(4).to_string(index=False))

    print("\nSELECTION VERSUS OPTIMIZATION VARIABILITY")
    print(variability.round(4).to_string(index=False))

    print("\nAnalysis files saved in:", OUT)
    return pp_summary


def analyze_pp_strict():
    # Strict PP k=1 analysis: saved files only
    strict_files = sorted(OUT.glob("pp_strict_ds*_s*_car*_rep*.pkl"))

    assert len(strict_files) == 768, (
        f"Expected 768 files, found {len(strict_files)}"
    )

    strict_states = [
        pickle.load(open(path, "rb"))
        for path in strict_files
    ]

    strict_metrics = pd.concat(
        [state["metrics"] for state in strict_states],
        ignore_index=True,
    )

    strict_sessions = pd.concat([
        state["session_results"].assign(
            dataset=state["metrics"]["dataset"].iloc[0],
            split=state["metrics"]["split"].iloc[0],
            labeled_vehicle=state["metrics"]["labeled_vehicle"].iloc[0],
            repeat=state["metrics"]["repeat"].iloc[0],
        )
        for state in strict_states
    ], ignore_index=True)

    strict_metrics.to_csv(
        OUT / "pp_strict_run_metrics.csv", index=False
    )
    strict_sessions.to_csv(
        OUT / "pp_strict_session_predictions.csv", index=False
    )

    # Main strict k=1 summary
    strict_summary = (
        strict_metrics.groupby(["dataset", "split", "arm"])
        .agg(
            n_runs=("repeat", "size"),
            n_vehicles=("labeled_vehicle", "nunique"),
            RMSE_mean=("session_rmse", "mean"),
            RMSE_sd=("session_rmse", "std"),
            RMSE_median=("session_rmse", "median"),
            MAE_mean=("session_mae", "mean"),
            MAE_sd=("session_mae", "std"),
            MAE_median=("session_mae", "median"),
            vehicle_macro_MAE=("vehicle_macro_mae", "mean"),
            mean_Qref_Ah=("q_ref_ah", "mean"),
            mean_train_sessions=("n_train_sessions", "mean"),
            mean_val_sessions=("n_val_sessions", "mean"),
        )
        .reset_index()
    )

    strict_summary.to_csv(
        OUT / "pp_strict_summary.csv", index=False
    )

    # Paired laboratory-pretraining effect under strict protocol
    strict_field = strict_metrics[
        strict_metrics.arm == "PP field-only, physics loss on"
    ]

    strict_pretrain = strict_metrics[
        strict_metrics.arm == "PP lab-pretrain, physics loss on"
    ]

    strict_paired = strict_pretrain.merge(
        strict_field,
        on=["dataset", "split", "labeled_vehicle", "repeat"],
        suffixes=("_pretrain", "_field"),
        validate="one_to_one",
    )

    strict_paired["delta_RMSE"] = (
        strict_paired.session_rmse_pretrain
        - strict_paired.session_rmse_field
    )
    strict_paired["delta_MAE"] = (
        strict_paired.session_mae_pretrain
        - strict_paired.session_mae_field
    )
    strict_paired["delta_macro_MAE"] = (
        strict_paired.vehicle_macro_mae_pretrain
        - strict_paired.vehicle_macro_mae_field
    )

    strict_paired.to_csv(
        OUT / "pp_strict_paired_runs.csv", index=False
    )

    strict_paired_summary = (
        strict_paired.groupby(["dataset", "split"])
        .agg(
            n_pairs=("repeat", "size"),
            delta_RMSE_mean=("delta_RMSE", "mean"),
            delta_RMSE_median=("delta_RMSE", "median"),
            RMSE_pretrain_better=(
                "delta_RMSE", lambda x: int((x < 0).sum())
            ),
            delta_MAE_mean=("delta_MAE", "mean"),
            delta_MAE_median=("delta_MAE", "median"),
            MAE_pretrain_better=(
                "delta_MAE", lambda x: int((x < 0).sum())
            ),
            delta_macro_MAE_mean=("delta_macro_MAE", "mean"),
        )
        .reset_index()
    )

    strict_paired_summary.to_csv(
        OUT / "pp_strict_paired_summary.csv", index=False
    )

    print("\nSTRICT k=1 SUMMARY")
    print(strict_summary.round(4).to_string(index=False))

    print("\nSTRICT PAIRED PRETRAINING EFFECT")
    print("Negative delta = pretraining better")
    print(strict_paired_summary.round(4).to_string(index=False))

    print("\nStrict analysis files saved in:", OUT)
    return strict_metrics


def analyze_stratified():
    # PP condition-stratified evaluation using saved k=all predictions
    PP_EVAL_ARMS = [
        "PP field-only, physics loss on",
        "PP lab-pretrain, physics loss on",
    ]

    def add_condition_bars(cond):
        cond = cond.copy()

        # Fixed SOC-percentage bins
        cond["soc_band"] = pd.cut(
            cond["soc_percent"],
            [-np.inf, 20, 40, 60, 80, np.inf],
            labels=["0-20", "20-40", "40-60", "60-80", "80-100+"],
        )

        # Dataset-split-specific tertiles; identical for both arms
        for value_col, band_col in [
            ("current_c_rate", "current_band"),
            ("temperature_c", "temperature_band"),
        ]:
            q1, q2 = cond[value_col].quantile([1 / 3, 2 / 3])
            band = pd.Series(index=cond.index, dtype=object)

            band.loc[cond[value_col] <= q1] = "Low"
            band.loc[
                (cond[value_col] > q1) & (cond[value_col] <= q2)
            ] = "Medium"
            band.loc[cond[value_col] > q2] = "High"
            cond[band_col] = band

        return cond


    stratified_sessions = []
    stratified_summaries = []

    for d in (1, 2):
        lab, X, meta = load_lab_and_field(d)

        for split in (100, 103):
            path = OUT / f"pp_controlled_ds{d}_s{split}.pkl"
            assert path.exists(), f"Missing file: {path}"

            state = pickle.load(open(path, "rb"))
            unit = state["units"][("all", 0)]
            c = state["common"]

            # Reconstruct exactly the same test ordering and features
            sp = make_splits_all(
                {d: meta}, seed=split, drop_anomaly=False
            )
            C0 = prep_field_cache2(
                {d: X}, {d: meta}, sp, 1, np.random.default_rng(0)
            )

            F_test = C0[d]["F"]["te"]
            assert len(F_test) == len(c["y"])

            codes, unique_segments = pd.factorize(c["seg"], sort=True)

            snippet_conditions = pd.DataFrame({
                "soc_percent": F_test["soc_mean"].to_numpy(),
                "current_c_rate": np.abs(
                    F_test["i_mean"].to_numpy(dtype=float)
                ),
                "temperature_c": (
                    F_test["t_max"].to_numpy(dtype=float)
                    + F_test["t_min"].to_numpy(dtype=float)
                ) / 2.0,
            })

            session_conditions = (
                snippet_conditions.groupby(codes)
                .mean()
                .reindex(range(len(unique_segments)))
            )
            session_conditions["segment"] = unique_segments
            session_conditions = add_condition_bars(session_conditions)

            valid = c["ib"] & np.isfinite(c["rho_te"])

            for arm in PP_EVAL_ARMS:
                frame = _strict_session_frame(
                    unit["P"][arm],
                    c["y"], c["seg"], c["car"],
                    valid, arm, MIN_SEG_EV,
                )

                frame = frame.merge(
                    session_conditions,
                    on="segment",
                    how="left",
                    validate="many_to_one",
                )
                frame["dataset"] = d
                frame["split"] = split
                frame["budget"] = "all"
                stratified_sessions.append(frame)

            print(f"Stratified evaluation completed: D{d}, split {split}")

            del state, C0, sp
            gc.collect()

        del lab, X, meta
        gc.collect()
        torch.cuda.empty_cache()


    stratified_sessions = pd.concat(
        stratified_sessions, ignore_index=True
    )

    condition_columns = {
        "soc_band": "soc_percent",
        "current_band": "current_c_rate",
        "temperature_band": "temperature_c",
    }

    for band_col, value_col in condition_columns.items():
        summary = (
            stratified_sessions.groupby(
                ["dataset", "split", "arm", band_col],
                observed=True,
            )
            .agg(
                n_sessions=("error", "size"),
                n_test_vehicles=("test_vehicle", "nunique"),
                condition_min=(value_col, "min"),
                condition_max=(value_col, "max"),
                RMSE=(
                    "error",
                    lambda x: float(np.sqrt(np.mean(np.square(x)))),
                ),
                MAE=("error", lambda x: float(np.mean(np.abs(x)))),
                bias=("error", "mean"),
            )
            .reset_index()
            .rename(columns={band_col: "stratum"})
        )
        summary.insert(3, "condition", band_col)
        stratified_summaries.append(summary)

    stratified_summary = pd.concat(
        stratified_summaries, ignore_index=True
    )

    stratified_sessions.to_csv(
        OUT / "pp_stratified_session_results.csv", index=False
    )
    stratified_summary.to_csv(
        OUT / "pp_stratified_summary.csv", index=False
    )

    print("\nSTRATIFIED RESULTS")
    print(stratified_summary.round(4).to_string(index=False))
    return stratified_summary


def analyze_vehicle_history(strict_metrics):
    # Corrected selected-vehicle labelled-history report
    history_rows = []

    for d in (1, 2):
        lab, X, meta = load_lab_and_field(d)

        for split in (100, 103):
            path = OUT / f"pp_exhaustive_k1_ds{d}_s{split}.pkl"
            assert path.exists(), f"Missing file: {path}"

            state = pickle.load(open(path, "rb"))

            # Convert encoded IDs back to original meta.car IDs
            selected_vehicles = sorted({
                int(unit["train_cars"][0]) % 1_000_000
                for (k, run), unit in state["units"].items()
                if k == 1
            })

            for vehicle in selected_vehicles:
                rows = rows_of(meta, [vehicle], only_labeled=True)

                assert len(rows) > 0, (
                    f"No labelled rows: dataset={d}, "
                    f"split={split}, vehicle={vehicle}"
                )

                capacities = (
                    meta.capacity.to_numpy()[rows].astype(float)
                )
                q_one = ref_capacity(meta, np.array([vehicle]))

                strict_one_vehicle = strict_metrics[
                    (strict_metrics.dataset == d)
                    & (strict_metrics.split == split)
                    & (strict_metrics.labeled_vehicle == vehicle)
                    & (
                        strict_metrics.arm
                        == "PP field-only, physics loss on"
                    )
                ]

                history_rows.append({
                    "dataset": d,
                    "split": split,
                    "labeled_vehicle": vehicle,
                    "n_labeled_snippets": len(rows),
                    "n_labeled_sessions": len(np.unique(
                        meta.charge_segment.to_numpy()[rows]
                    )),
                    "vehicle_Qref_Ah": q_one,
                    "SOH_min_percent": (
                        100 * capacities.min() / q_one
                    ),
                    "SOH_max_percent": (
                        100 * capacities.max() / q_one
                    ),
                    "capacity_min_Ah": capacities.min(),
                    "capacity_max_Ah": capacities.max(),
                    "mean_strict_train_sessions": (
                        strict_one_vehicle.n_train_sessions.mean()
                    ),
                    "mean_strict_val_sessions": (
                        strict_one_vehicle.n_val_sessions.mean()
                    ),
                })

            del state

        del lab, X, meta
        gc.collect()
        torch.cuda.empty_cache()

    vehicle_history = pd.DataFrame(history_rows)

    vehicle_history.to_csv(
        OUT / "pp_k1_selected_vehicle_history.csv",
        index=False,
    )

    print("\nSELECTED-VEHICLE HISTORY SUMMARY")
    print(
        vehicle_history.groupby(["dataset", "split"])[
            [
                "n_labeled_snippets",
                "n_labeled_sessions",
                "SOH_min_percent",
                "SOH_max_percent",
            ]
        ]
        .agg(["mean", "min", "max"])
        .round(3)
        .to_string()
    )
    return vehicle_history
