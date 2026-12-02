"""GCNN (Lu 2024) and GPR (Li 2020) under the shared field protocol.

Recovered from the original executed IPython history. The final fast-GPR
implementation is retained. No result deletion or automatic training is
performed on import.
"""

# ===== literature_baselines.py : 2 MORE literature methods (2020-2025, non-Nature) under the IDENTICAL protocol of the main comparison =====
#   1) Lu et al. 2024 (eTransportation, "Towards real-world SOH estimation: Part 2") : GCNN = gated CNN over the 128-step charging snippet.
#      arms: "GCNN field-only (Lu 2024)" and "GCNN lab-pretrain, fine-tune on field (Lu 2024)"  (their FT-GCNN: pre-train on the source, fine-tune all weights, lr 3e-4)
#   2) Li et al. 2020 (Energy, GPR on partial-IC health features) : Gaussian process regression on the SAME 13 scalar features
#      (8 pack + 5 physics incl. rho) that every method receives here -- arm "GPR (Li 2020)" (GPR has no pre-training concept -> field-only).
# Same data prep as run_ev_transformer (same split seeds, same Q_ref, same healthy curve / rho / s_lab, same vehicle subsets per (k, sub),
# same training budget: MSE on the standardised label, Adam wd 1e-5, ReduceLROnPlateau(0.5, patience 3), early stopping patience 5
# on the validation RMSE, <= 20 epochs, batch 512 (128 below 30 000 rows), grad clip 1.0).  Resumable pkl: ev_transformer_r4_ds<d>_s<s>.pkl
# RUN ONLY AFTER the main ev_transformer.py file has been run in this kernel.  For a quick test run "QUICK = True" in a cell first.
import os, time, pickle, copy
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as _C, WhiteKernel

dev = globals().get("dev", "cuda" if torch.cuda.is_available() else "cpu")
R4_METHODS = ("GCNN field-only (Lu 2024)", "GCNN lab-pretrain, fine-tune on field (Lu 2024)", "GPR (Li 2020)")
R3_METHODS = ("Ada-CNN-GRU (Yang 2024)", "Physics-EncDec (Tang 2024)", "Transformer-GRU (Chen 2025)")   # for the combined table ordering
GPR_MAX = 8000      # GPR is O(n^3): the training set is subsampled (seeded) to at most this many rows
GPR_OPT = True      # True = kernel hyperparameters optimised by marginal likelihood (as in Li et al.); False = fixed kernel (much faster)


def _sc13(d, idx):
    """the 13 scalar features every literature method receives: 8 pack + 5 physics (v_mean, beta_n, b1_n, b2_n, rho); absent values are 0."""
    return torch.cat([d["f_pk"][idx], d["f_sh"][idx]], dim=-1)


# ------------------------------------------------------------------ Lu et al. 2024: gated CNN ------------------------------------------------------------------
class GCNNNet(nn.Module):
    """Gated CNN of Lu et al. 2024: conv blocks with gated activations tanh(a) * sigmoid(b) over the 128-step snippet,
    global mean pooling over time, plus the 13 scalar features through a small MLP.  Width ~76.5k params (physics-guided transformer: 73 922)."""
    def __init__(self, n_ch=7, n_sc=13, H=48):
        super().__init__()
        self.inp = nn.Conv1d(n_ch, H, 5, padding=2)
        self.g1 = nn.Conv1d(H, 2 * H, 5, padding=2)
        self.g2 = nn.Conv1d(H, 2 * H, 5, padding=2)
        self.g3 = nn.Conv1d(H, 2 * H, 5, padding=2)
        self.scal = nn.Sequential(nn.Linear(n_sc, H), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * H, H), nn.ReLU(), nn.Dropout(0.1), nn.Linear(H, 1))
    @staticmethod
    def _gate(x):
        a, b = x.chunk(2, dim=1)
        return torch.tanh(a) * torch.sigmoid(b)
    def forward(self, seq, sc):
        x = self.inp(seq.transpose(1, 2))
        x = x + self._gate(self.g1(x))
        x = x + self._gate(self.g2(x))
        x = x + self._gate(self.g3(x))
        h = x.mean(-1)
        return self.head(torch.cat([h, self.scal(sc)], dim=-1)).squeeze(-1)


# ------------------------------------------------------------------ training recipe (identical to fit_base / fit_joint, field-only) ------------------------------------------------------------------
def _fit4(m, TRs, VAs, epochs, bs, lr, seed, patience):
    """MSE on the standardised label; Adam wd 1e-5; ReduceLROnPlateau(0.5, patience 3); early stop on the validation RMSE (SOH units)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    yv = VAs["y"].cpu().numpy() * Y_SD + Y_MU
    n, best, best_sd, bad = len(TRs["y"]), 1e9, None, 0
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n, generator=g)
        for a in range(0, n, bs):
            b = perm[a:a + bs].to(dev)
            if len(b) < 8:
                continue
            loss = F.mse_loss(m(TRs["seq"][b], _sc13(TRs, b)), TRs["y"][b])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        v = float(np.sqrt(np.mean((_predict4(m, VAs) - yv) ** 2)))
        sched.step(v)
        if v < best - 1e-6:
            best, best_sd, bad = v, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_sd is not None:
        m.load_state_dict(best_sd)
    return best


def _fitlab4(m, LTR, epochs, bs, seed, lr=1e-3):
    """stage 1 of the pre-train arms: supervised training on the laboratory snippets only, fixed number of epochs (as fit_lab)."""
    g = torch.Generator().manual_seed(seed + 7)
    n = len(LTR["y"])
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n, generator=g)
        for a in range(0, n, bs):
            b = perm[a:a + bs].to(dev)
            if len(b) < 8:
                continue
            loss = F.mse_loss(m(LTR["seq"][b], _sc13(LTR, b)), LTR["y"][b])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()


def _predict4(m, d, bs=1024):
    m.eval(); out = []
    with torch.no_grad():
        for a in range(0, len(d["y"]), bs):
            out.append(m(d["seq"][a:a + bs], _sc13(d, slice(a, a + bs))).cpu().numpy())
    return np.concatenate(out).astype(np.float64) * Y_SD + Y_MU


def _predict4_many(m, ds):
    return np.concatenate([_predict4(m, t) for t in ds])


# ------------------------------------------------------------------ the three training entry points ------------------------------------------------------------------
def train_gcnn(TRs, VAs, tes, LTR, epochs, bs_f, patience, seed, pre):
    torch.manual_seed(seed)
    m = GCNNNet().to(dev)
    if pre:                                                     # FT-GCNN of Lu et al.: pre-train on the source data, then fine-tune all weights at lr 3e-4
        _fitlab4(m, LTR, max(1, epochs // 3), 512, seed)
        _fit4(m, TRs, VAs, epochs, bs_f, 3e-4, seed, patience)
    else:
        _fit4(m, TRs, VAs, epochs, bs_f, 1e-3, seed, patience)
    P = _predict4_many(m, tes)
    V = _predict4(m, VAs)
    del m
    torch.cuda.empty_cache()
    return P, V


def _gpr_np(d, idx=None):
    sc = _sc13(d, slice(None) if idx is None else idx).cpu().numpy()
    return sc


def _gpr_predict(gp, X, bs=10000):
    return np.concatenate([gp.predict(X[a:a + bs]) for a in range(0, len(X), bs)])


def train_gpr(TRs, VAs, tes, seed):
    """Li et al. 2020 (Energy): GPR on the health features -- here the same 13 scalars as every method; RBF(ARD) x Constant + WhiteKernel,
    hyperparameters by marginal likelihood (GPR_OPT), training rows subsampled to GPR_MAX for feasibility."""
    Xtr, ytr = _gpr_np(TRs), TRs["y"].cpu().numpy().astype(np.float64)
    if len(Xtr) > GPR_MAX:
        sel = np.sort(np.random.default_rng(seed).choice(len(Xtr), GPR_MAX, replace=False))
        Xtr, ytr = Xtr[sel], ytr[sel]
    if GPR_OPT:
        krn = _C(1.0, (1e-2, 1e2)) * RBF(length_scale=np.ones(Xtr.shape[1]), length_scale_bounds=(1e-1, 1e2)) + WhiteKernel(1e-2, (1e-4, 1e0))
        gp = GaussianProcessRegressor(kernel=krn, normalize_y=True, n_restarts_optimizer=0, random_state=seed)
    else:
        gp = GaussianProcessRegressor(kernel=_C(1.0) * RBF(np.ones(Xtr.shape[1])) + WhiteKernel(1e-2), optimizer=None,
                                      normalize_y=True, alpha=1e-6, random_state=seed)
    gp.fit(Xtr, ytr)
    P = _gpr_predict(gp, np.concatenate([_gpr_np(t) for t in tes])) * Y_SD + Y_MU
    V = _gpr_predict(gp, _gpr_np(VAs)) * Y_SD + Y_MU
    return P, V


# ------------------------------------------------------------------ world: EXACTLY the data preparation of run_ev_transformer ------------------------------------------------------------------
def build_world_r4(d, X, meta, lab, split_seed, stride=1, n_lab=100000, lab_dom=(1,)):
    sp = make_splits_all({d: meta}, seed=split_seed, drop_anomaly=False)
    Xs, metas = {d: X}, {d: meta}
    rng = np.random.default_rng(0)
    C0 = prep_field_cache2(Xs, metas, sp, stride, rng)                  # Q_ref = 95th percentile of the labels of ALL training vehicles
    ncm = np.flatnonzero(np.isin(lab["domain"], list(lab_dom)))         # laboratory: NCM cells only
    li = np.sort(rng.choice(ncm, size=min(n_lab, len(ncm)), replace=False))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl, dom, cell = lab["y"][li].astype(np.float64), lab["domain"][li], lab["cell"][li]
    okl = np.array(in_band(Fl), dtype=bool)
    cen, med = healthy_curve(Fl, yl, okl)
    ref = lambda v: np.interp(v, cen, med)
    with np.errstate(all="ignore"):
        rho_l = ref(Fl.v_mean.values) / Fl.beta_n.values
    m_law = okl & np.isfinite(rho_l) & (rho_l > 0) & (yl >= SOH_LAB_RANGE_EV[0]) & (yl <= SOH_LAB_RANGE_EV[1])
    xs_, ys_ = np.log(yl[m_law]), np.log(rho_l[m_law])
    s_lab = float(((xs_ - xs_.mean()) * (ys_ - ys_.mean())).sum() / ((xs_ - xs_.mean()) ** 2).sum())
    Fl["rho"] = rho_l
    for col in ("beta_n", "b1_n", "b2_n", "rho"):
        Fl.loc[~okl, col] = np.nan
    print(f"[ds{d} split {split_seed}] laboratory: {len(li)} NCM snippets of {len(np.unique(cell))} cells | s_lab = {s_lab:.3f} ({int(m_law.sum())} snippets) | "
          f"healthy slope curve {np.round(med, 3).tolist()}", flush=True)
    pack = list(PACK_COLS)
    ctx = dict(Xs=Xs, metas=metas, sp=sp, stride=stride, ds_ids=[d], pack=pack, Lc=Lc, Fl=Fl, yl=yl, dom=dom, cell=cell, ref=ref)
    W0 = build_world(ctx, C=C0)
    rho_te, rho_tr = _rho_arrays(C0, d, ref)
    common = dict(y=W0["y_all"].astype(np.float32), q=float(C0[d]["q"]), car=W0["car_all"], seg=W0["seg_all"], ib=W0["ib_all"], rho_te=rho_te.astype(np.float32),
                  y_tr=W0["y_tr"].astype(np.float32), seg_tr=W0["seg_tr"], car_tr=W0["car_tr"], rho_tr=rho_tr.astype(np.float32), s_lab=s_lab,
                  n_train_veh=len(np.unique(W0["car_tr"])), n_val_veh=len(np.unique(W0["car_va"])), n_test_veh=len(np.unique(W0["car_all"])))
    return W0, common


# ------------------------------------------------------------------ resumable runner (same layout as run_ev_transformer) ------------------------------------------------------------------
def run_r4(d, X, meta, lab, ks, split_seed, epochs, path, bs=512, patience=5, seed0=42, val_off=100, stride=1, n_lab=100000, lab_dom=(1,)):
    state = pickle.load(open(path, "rb")) if os.path.exists(path) else None
    if state is not None and state["meta"].get("complete") and set(ks) <= set(state["meta"]["ks"]):
        print("skip (finished):", path, flush=True); return state
    W0, common = build_world_r4(d, X, meta, lab, split_seed, stride, n_lab, lab_dom)
    if state is None:
        state = dict(common=common, units={}, names=["mean predictor"] + list(R4_METHODS),
                     meta=dict(dataset=d, split=split_seed, epochs=epochs, ks=list(ks), stride=stride, methods=list(R4_METHODS), complete=False))
    else:
        assert state["meta"]["epochs"] == epochs and state["meta"]["stride"] == stride, f"{path} was made with other epochs/stride: use the same settings or delete the file"
        state["common"] = common
        state["meta"]["ks"] = list(dict.fromkeys(list(state["meta"]["ks"]) + list(ks)))
        state["meta"]["complete"] = False
    print(f"[ds{d} split {split_seed}] vehicles train/val/test = {common['n_train_veh']}/{common['n_val_veh']}/{common['n_test_veh']} | test snippets {len(common['y'])} | "
          f"train snippets {len(common['y_tr'])} | Q_ref {common['q']:.2f} Ah", flush=True)
    t_all = time.time()
    n_tr_veh, n_va_veh = common["n_train_veh"], common["n_val_veh"]
    for k in ks:
        full = (k == "all") or (k >= n_tr_veh)
        n_sub = N_SUB[k] if not QUICK else 1
        for sub in range(n_sub):
            unit0 = state["units"].get((k, sub))
            todo = [nm for nm in R4_METHODS if unit0 is None or nm not in unit0["P"]]
            if not todo:
                continue
            if full:
                mtr = np.ones(len(W0["car_tr"]), bool); TRs, VAs = W0["TR"], W0["VA"]; mva = None
            else:
                mtr = pick_k(W0["car_tr"], k, sub * 1000 + d)
                kv = max(1, int(round(k * n_va_veh / n_tr_veh)))
                mva = pick_k(W0["car_va"], kv, (sub + val_off) * 1000 + d)
                TRs, VAs = _sub(W0["TR"], mtr), _sub(W0["VA"], mva)
            bs_f = bs if int(mtr.sum()) >= 30000 else 128
            seed = seed0 + sub
            ymean = float(W0["y_tr"][mtr].mean())
            unit = unit0 if unit0 is not None else dict(P={"mean predictor": np.full(len(common["y"]), ymean, np.float32)},
                        V={"mean predictor": np.full(len(W0["y_va"]), ymean, np.float32)},
                        train_cars=np.unique(W0["car_tr"][mtr]), val_cars=np.unique(W0["car_va"][(np.ones(len(W0["car_va"]), bool) if mva is None else mva)]),
                        n_train_rows=int(mtr.sum()), secs={})
            if unit0 is not None:
                assert np.array_equal(unit["train_cars"], np.unique(W0["car_tr"][mtr])), "the vehicle subset differs from the saved one"
            for nm in todo:
                t0 = time.time()
                if nm.startswith("GCNN"):
                    P, V = train_gcnn(TRs, VAs, W0["tes"], W0["LTR"], epochs, bs_f, patience, seed, pre=(nm != R4_METHODS[0]))
                else:
                    P, V = train_gpr(TRs, VAs, W0["tes"], seed)
                unit["P"][nm] = np.asarray(P, np.float32)
                unit["V"][nm] = np.asarray(V, np.float32)
                unit["secs"][nm] = time.time() - t0
                print(f"  [ds{d} s{split_seed}] k={k} run {sub + 1}/{n_sub} | {nm} done ({time.time() - t0:.0f}s) | total {(time.time() - t_all) / 60:.1f} min", flush=True)
            if not full:
                del TRs, VAs
            state["units"][(k, sub)] = unit
            _atomic_dump(state, path)
    state["meta"]["complete"] = True
    _atomic_dump(state, path)
    _free(W0)
    return state


# ------------------------------------------------------------------ evaluation: session level, RMSE and MAE (no R^2) ------------------------------------------------------------------
def evaluate_state4(state):
    """Per run and method: snippet + session RMSE and MAE in SOH points (sessions with >= MIN_SEG_EV valid snippets)."""
    c = state["common"]
    y, ib = c["y"].astype(np.float64), c["ib"] & np.isfinite(c["rho_te"])
    codes, uniq = pd.factorize(c["seg"])
    n = len(uniq)
    cnt = np.bincount(codes, minlength=n)
    y_s = np.bincount(codes, weights=y, minlength=n) / cnt
    nv, _ = _sess_mean(codes, n, ib, np.zeros(len(y)))
    use = nv >= MIN_SEG_EV
    rows = []
    for (k, sub), u in sorted(state["units"].items(), key=lambda t: (str(t[0][0]) == "all", t[0][0] if t[0][0] != "all" else 0, t[0][1])):
        for name, P in u["P"].items():
            P = P.astype(np.float64)
            _, p_s = _sess_mean(codes, n, ib, P)
            rows.append(dict(k=k, run=sub, arm=canonical_method_name(name),
                             snip=100 * float(np.sqrt(np.mean((P - y) ** 2))), sess=100 * float(np.sqrt(np.mean((p_s[use] - y_s[use]) ** 2))),
                             snip_mae=100 * float(np.mean(np.abs(P - y))), sess_mae=100 * float(np.mean(np.abs(p_s[use] - y_s[use])))))
    return pd.DataFrame(rows), dict(n_sessions=int(use.sum()))


def report_r4():
    """Combined table over all available result files: the main comparison (ev_transformer_ds*_s*.pkl), the r3 methods (ev_transformer_r3_*.pkl), this file (ev_transformer_r4_*.pkl)."""
    KS_ORDER = (1, 3, 10, 30, "all")
    frames = []
    suf_alt = "" if SUF else "_mil"
    import glob

    def state_paths(path):
        if os.path.exists(path):
            return [path]
        pattern = os.path.basename(path).replace("ev_transformer_", "ev*_")
        return sorted(glob.glob(os.path.join(os.path.dirname(path), pattern)))
    for d in DATASETS:
        for s in (100, 103):
            q = '_quick' if QUICK else ''
            cand = [f"{OUT_DIR}/ev_transformer_ds{d}_s{s}{SUF}{q}.pkl", f"{OUT_DIR}/ev_transformer_ds{d}_s{s}_nr_r_pt{q}.pkl", f"{OUT_DIR}/ev_transformer_ds{d}_s{s}{suf_alt}{q}.pkl"]
            p_main = next((p for p in cand if os.path.exists(p)), cand[0])
            for tag, p in (("main", p_main),
                           ("r3", f"{OUT_DIR}/ev_transformer_r3_ds{d}_s{s}{q}.pkl"),
                           ("r4", f"{OUT_DIR}/ev_transformer_r4_ds{d}_s{s}{q}.pkl")):
                for path in state_paths(p):
                    st = pickle.load(open(path, "rb"))
                    if st["units"]:
                        df, _ = evaluate_state4(st)
                        df["dataset"], df["split"], df["src"] = d, s, tag
                        frames.append(df)
    if not frames:
        print("no result files found yet"); return
    alldf = pd.concat(frames, ignore_index=True)
    alldf.to_csv(f"{OUT_DIR}/ev_transformer_r4_summary.csv", index=False)
    pref = [nm for nm in list(R4_METHODS) + list(R3_METHODS) if nm in set(alldf.arm)]
    rest = [a for a in dict.fromkeys(alldf.arm) if a not in pref and a != "mean predictor"] + (["mean predictor"] if (alldf.arm == "mean predictor").any() else [])
    order = pref + rest
    for d in DATASETS:
        dd = alldf[alldf.dataset == d]
        if not len(dd):
            continue
        ks_in = [k for k in KS_ORDER if k in set(dd.k)]
        for col, ttl in (("sess", "SESSION RMSE (SOH points), mean over splits and runs"), ("sess_mae", "SESSION MAE (SOH points), mean over splits and runs")):
            print(f"\n================ ds{d} | {ttl} ================")
            print("method".ljust(46) + "".join(f"k={str(k)}".rjust(10) for k in ks_in))
            for a in order:
                aa = dd[dd.arm == a]
                if not len(aa):
                    continue
                cells = []
                for k in ks_in:
                    v = aa[aa.k == k][col].dropna()
                    cells.append(f"{v.mean():9.3f}" if len(v) else "        -")
                print(a.ljust(46) + "".join(x.rjust(10) for x in cells))
    print(f"\nper-run table written to {OUT_DIR}/ev_transformer_r4_summary.csv", flush=True)


def main_r4():
    EV_DIR = globals().get("EV_DIR", os.environ.get("EV_DIR", "./data/ev_cache"))
    LAB_NPZ = globals().get("LAB_NPZ", os.environ.get("LAB_NPZ", "./data/tju_snippets.npz"))
    print("started: loading the laboratory data ...", flush=True)
    lab_ = dict(np.load(LAB_NPZ))
    ks = ("all",) if QUICK else (1, 3, 10, 30, "all")
    for s in ((100,) if QUICK else (100, 103)):
        for d in DATASETS:
            X, meta = load_ev(EV_DIR, d)
            print(f"\n################ r4 | ds{d} | split {s} | methods {list(R4_METHODS)} | budgets {list(ks)} ################", flush=True)
            path = f"{OUT_DIR}/ev_transformer_r4_ds{d}_s{s}{'_quick' if QUICK else ''}.pkl"
            t0 = time.time()
            run_r4(d, X, meta, lab_, ks, s, (1 if QUICK else 20), path)
            print(f"r4 ds{d} split {s} finished in {(time.time() - t0) / 3600:.2f} h  ->  {path}", flush=True)
            del X
    report_r4()



# Final fast-GPR configuration and implementation.
# Final fast GPR: isotropic squared-exponential kernel with three hyperparameters.
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)     # harmless bound-warnings hide
GPR_MAX = 5000        # GPR training rows subsampled to at most this many (Li et al. used far fewer)

def train_gpr(TRs, VAs, tes, seed):
    """Li et al. 2020 (Energy): GPR on the health features -- the same 13 scalars as every method; squared-exponential (RBF) kernel
    x Constant + WhiteKernel, hyperparameters by marginal likelihood (GPR_OPT), training rows subsampled to GPR_MAX for feasibility."""
    Xtr, ytr = _gpr_np(TRs), TRs["y"].cpu().numpy().astype(np.float64)
    if len(Xtr) > GPR_MAX:
        sel = np.sort(np.random.default_rng(seed).choice(len(Xtr), GPR_MAX, replace=False))
        Xtr, ytr = Xtr[sel], ytr[sel]
    if GPR_OPT:
        krn = _C(1.0, (1e-2, 1e2)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(1e-2, (1e-5, 1e1))
        gp = GaussianProcessRegressor(kernel=krn, normalize_y=True, n_restarts_optimizer=0, random_state=seed)
    else:
        gp = GaussianProcessRegressor(kernel=_C(1.0) * RBF(1.0) + WhiteKernel(1e-2), optimizer=None,
                                      normalize_y=True, alpha=1e-6, random_state=seed)
    gp.fit(Xtr, ytr)
    P = _gpr_predict(gp, np.concatenate([_gpr_np(t) for t in tes])) * Y_SD + Y_MU
    V = _gpr_predict(gp, _gpr_np(VAs)) * Y_SD + Y_MU
    return P, V
