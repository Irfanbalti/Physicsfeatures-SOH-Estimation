"""Exhaustive and strict one-vehicle PP supervision experiments."""

# =============================================================================
# PP PRIMARY TRANSFER EXPERIMENTS
# Same PP architecture and physics loss; only pretraining differs.
# =============================================================================

PP_PRIMARY_KEYS = [
    "pp_control_FL",
    "pp_control_PL",
]

PP_K1_SEEDS_PER_VEHICLE = 3


# =============================================================================
# 1. EXHAUSTIVE k=1
# Every eligible vehicle is selected three times with different seeds.
# =============================================================================

def run_pp_exhaustive_k1():
    global _ENUM_DATASET, pick_k

    globals()["QUICK"] = False
    old_n1 = N_SUB[1]

    for split in SPLITS:
        for d in DATASETS_TO_RUN:
            lab, X, meta = load_lab_and_field(d)

            sp = make_splits_all(
                {d: meta},
                seed=split,
                drop_anomaly=False,
            )

            n_train_vehicles = len(sp[d]["train"])
            N_SUB[1] = (
                PP_K1_SEEDS_PER_VEHICLE * n_train_vehicles
            )

            _ENUM_DATASET = d
            pick_k = _enumerating_pick_k

            path = str(
                OUT / f"pp_exhaustive_k1_ds{d}_s{split}.pkl"
            )

            try:
                state = run_ev_transformer(
                    d=d,
                    X=X,
                    meta=meta,
                    lab=lab,
                    arm_keys=PP_PRIMARY_KEYS,
                    ks=(1,),
                    split_seed=split,
                    epochs=20,
                    path=path,
                    bs=512,
                    patience=5,
                    n_lab=100000,
                    stride=1,
                    val_off=_ENUM_VAL_OFF,
                    seed0=42,
                    lab_dom=(1,),
                    use_mileage=False,
                )

                assert state["meta"].get(
                    "complete", False
                ), path

                print(
                    "Completed exhaustive k=1:",
                    path,
                    flush=True,
                )

            finally:
                pick_k = _ORIGINAL_PICK_K
                N_SUB[1] = old_n1

            del lab, X, meta, sp, state
            gc.collect()
            torch.cuda.empty_cache()


# =============================================================================
# 2. STRICT SINGLE-VEHICLE PROTOCOL
# Qref, fitting and early stopping use only the selected vehicle.
# =============================================================================

def run_pp_strict_single_vehicle(
    epochs=20,
    patience=5,
    repeats=3,
):
    globals()["QUICK"] = False

    for split in SPLITS:
        for d in DATASETS_TO_RUN:
            lab, X, meta = load_lab_and_field(d)

            sp, ctx = _make_strict_context(
                d,
                X,
                meta,
                lab,
                split,
                n_lab=100000,
                stride=1,
            )

            eligible = np.asarray(
                sp[d]["train"],
                dtype=int,
            )

            for repeat in range(repeats):
                for vehicle_index, vehicle in enumerate(eligible):

                    out_path = OUT / (
                        f"pp_strict_ds{d}_s{split}"
                        f"_car{vehicle}_rep{repeat}.pkl"
                    )

                    if out_path.exists():
                        continue

                    started = time.time()

                    q_one = ref_capacity(
                        meta,
                        np.array([vehicle]),
                    )

                    W = build_world(
                        ctx,
                        q_over={d: q_one},
                    )

                    encoded_vehicle = (
                        vehicle + d * 10 ** 6
                    )

                    on_vehicle = (
                        W["car_tr"] == encoded_vehicle
                    )

                    sessions = np.unique(
                        W["seg_tr"][on_vehicle]
                    )

                    if len(sessions) < 4:
                        print(
                            f"Skip ds{d} car{vehicle}: "
                            "fewer than 4 sessions",
                            flush=True,
                        )
                        _free(W)
                        continue

                    # Same sessions across repeats; optimization seed changes.
                    rng = np.random.default_rng(
                        100000 * split + vehicle_index
                    )

                    shuffled = np.array(
                        sessions,
                        copy=True,
                    )
                    rng.shuffle(shuffled)

                    n_val = max(
                        1,
                        int(math.ceil(0.20 * len(shuffled))),
                    )

                    val_sessions = shuffled[:n_val]
                    train_sessions = shuffled[n_val:]

                    train_mask = (
                        on_vehicle
                        & np.isin(
                            W["seg_tr"],
                            train_sessions,
                        )
                    )

                    val_mask = (
                        on_vehicle
                        & np.isin(
                            W["seg_tr"],
                            val_sessions,
                        )
                    )

                    TRs = _sub(W["TR"], train_mask)
                    VAs = _sub(W["TR"], val_mask)

                    seed = 42 + repeat
                    frames = []

                    for arm_key in PP_PRIMARY_KEYS:
                        arm = ARM_DEFS[arm_key]

                        ABL.update(_ABL_FULL)
                        ABL.update(arm["abl"])

                        torch.manual_seed(seed)

                        model = _mk(
                            arm["kind"],
                            len(PACK_COLS),
                        )

                        if arm["pre"]:
                            fit_lab(
                                arm["kind"],
                                model,
                                W["LTR"],
                                max(1, epochs // 3),
                                512,
                                seed,
                            )

                            fit_joint(
                                arm["kind"],
                                model,
                                None,
                                TRs,
                                W["TR"],
                                False,
                                VAs,
                                epochs,
                                128,
                                patience,
                                seed,
                                use_lab=False,
                                lr=3e-4,
                            )

                        else:
                            fit_joint(
                                arm["kind"],
                                model,
                                None,
                                TRs,
                                W["TR"],
                                False,
                                VAs,
                                epochs,
                                128,
                                patience,
                                seed,
                                use_lab=False,
                                lr=1e-3,
                            )

                        pred = _predict_many(
                            arm["kind"],
                            model,
                            W["tes"],
                        )

                        frame = _strict_session_frame(
                            pred,
                            W["y_all"],
                            W["seg_all"],
                            W["car_all"],
                            W["ib_all"],
                            arm["name"],
                            MIN_SEG_EV,
                        )

                        frames.append(frame)

                        del model, pred
                        torch.cuda.empty_cache()

                    ABL.update(_ABL_FULL)

                    result = pd.concat(
                        frames,
                        ignore_index=True,
                    )

                    metrics = []

                    for arm_name, frame in result.groupby(
                        "arm",
                        sort=False,
                    ):
                        row = {
                            "dataset": d,
                            "split": split,
                            "labeled_vehicle": int(vehicle),
                            "repeat": repeat,
                            "q_ref_ah": float(q_one),
                            "n_train_sessions": int(
                                len(train_sessions)
                            ),
                            "n_val_sessions": int(
                                len(val_sessions)
                            ),
                            "n_train_snippets": int(
                                train_mask.sum()
                            ),
                            "n_val_snippets": int(
                                val_mask.sum()
                            ),
                            "arm": arm_name,
                        }

                        row.update(_strict_metrics(frame))
                        metrics.append(row)

                    _atomic_dump(
                        {
                            "metrics": pd.DataFrame(metrics),
                            "session_results": result,
                            "protocol": (
                                "One selected vehicle only: Qref, "
                                "field fitting and session-disjoint "
                                "early stopping use that same vehicle. "
                                "Both PP arms use physics loss."
                            ),
                        },
                        str(out_path),
                    )

                    print(
                        f"PP strict ds{d} s{split} "
                        f"car{vehicle} rep{repeat} "
                        f"finished in "
                        f"{(time.time() - started) / 60:.1f} min",
                        flush=True,
                    )

                    _free(W)

                    del W, TRs, VAs, result
                    gc.collect()
                    torch.cuda.empty_cache()

            del lab, X, meta, sp, ctx
            gc.collect()
            torch.cuda.empty_cache()


# =============================================================================
# 3. COMPUTATIONAL TIMING BENCHMARK
# Separate laboratory pretraining, field adaptation and inference timings.
# =============================================================================

def _sync_device():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_pp_timing_benchmark():
    globals()["QUICK"] = False
    rows = []

    for d in DATASETS_TO_RUN:
        lab, X, meta = load_lab_and_field(d)

        sp, ctx = _make_strict_context(
            d,
            X,
            meta,
            lab,
            100,
            n_lab=100000,
            stride=1,
        )

        W = build_world(ctx)

        arm = ARM_DEFS["pp_control_PL"]

        ABL.update(_ABL_FULL)
        ABL.update(arm["abl"])

        torch.manual_seed(42)

        model = _mk(
            arm["kind"],
            len(PACK_COLS),
        )

        # One-time laboratory pretraining.
        _sync_device()
        t0 = time.time()

        fit_lab(
            arm["kind"],
            model,
            W["LTR"],
            max(1, 20 // 3),
            512,
            42,
        )

        _sync_device()
        lab_seconds = time.time() - t0

        # Per-fleet field adaptation.
        _sync_device()
        t0 = time.time()

        fit_joint(
            arm["kind"],
            model,
            None,
            W["TR"],
            W["TR"],
            True,
            W["VA"],
            20,
            512,
            5,
            42,
            use_lab=False,
            lr=3e-4,
        )

        _sync_device()
        adaptation_seconds = time.time() - t0

        # Test-set inference.
        n_test = sum(
            len(t["y"]) for t in W["tes"]
        )

        _sync_device()
        t0 = time.time()

        prediction = _predict_many(
            arm["kind"],
            model,
            W["tes"],
        )

        _sync_device()
        inference_seconds = time.time() - t0

        hardware = (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "CPU"
        )

        rows.append({
            "dataset": d,
            "split": 100,
            "hardware": hardware,
            "lab_pretrain_seconds": lab_seconds,
            "field_adaptation_seconds": adaptation_seconds,
            "inference_seconds": inference_seconds,
            "n_test_snippets": n_test,
            "microseconds_per_test_snippet": (
                1e6 * inference_seconds / n_test
            ),
            "lab_batch_size": 512,
            "field_batch_size": 512,
            "inference_batch_size": 1024,
            "lab_epochs": max(1, 20 // 3),
            "max_field_epochs": 20,
        })

        pd.DataFrame(rows).to_csv(
            OUT / "pp_timing_benchmark.csv",
            index=False,
        )

        print(
            "Timing completed for dataset",
            d,
            flush=True,
        )

        ABL.update(_ABL_FULL)
        _free(W)

        del lab, X, meta, sp, ctx, W, model, prediction
        gc.collect()
        torch.cuda.empty_cache()

    return pd.DataFrame(rows)

def _PP_ARM(name, kind, pre=False):
    return {
        "name": name,
        "kind": kind,
        "abl": {},
        "use_lab": False,
        "w": 1.0,
        "lab_w": 1.0,
        "pre": pre,
        "cons": 0.0,
        "dh": False,
        "lb": False,
    }


ARM_DEFS.update({
    "pp_control_FL": _PP_ARM(
        "PP field-only, physics loss on",
        kind="PP",
        pre=False,
    ),
    "pp_control_PL": _PP_ARM(
        "PP lab-pretrain, physics loss on",
        kind="PP",
        pre=True,
    ),
})

PP_PRIMARY_KEYS = [
    "pp_control_FL",
    "pp_control_PL",
]

