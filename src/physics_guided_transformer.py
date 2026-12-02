"""physics-guided transformer and PP data pipeline, models, training and evaluation.

Consolidated from the supplied experiment source. This module intentionally
contains definitions only; use run_experiments.py to start a run.
"""

import os
# ---- settings of this run: ONLY split 100, both datasets, without and with mileage; NEW arms = physics-regularized transformer (pp = tokens + PINN-style time Transformer + physics loss,
#      ppn = the same without the physics loss, pp_pt = pp with lab-pretraining).  RUN THIS ONLY AFTER STAGE 3 HAS FINISHED (it writes into the same result files). ----
# ===== ev_transformer.py : physics-guided transformer on the two EV datasets ds1 and ds2 (see section 7 at the end of this file). Base = REVISION_BENEFIT.py (all earlier code is kept, only section 7 is new). =====
# ===== bench_all.py = final_all.py + transfer_bench.py : paste this WHOLE file into ONE cell and run it once (prints nothing). Then run_bench(...) =====
# =====================================================================================
# final_all.py  --  paste this WHOLE file into ONE cell and run it once (prints nothing).
# = data pipeline, slope features, physics-guided transformer, LSTM / CNN / Transformer baselines          (transformer_clean.py part)
# + multi-source chemistry-aware transfer experiments (run_transfer, run_transfer_budget)  (transfer_chem.py part)
# + run_history   : session / vehicle-history evaluation, ALL data, NO mileage            (history_net.py part)
# + run_final     : THE experiment of the objective: baselines vs physics-guided transformer, with and without lab transfer, several label budgets
#                   full_seeds=3 repeats the 100 % budget with 3 seeds;  use_mileage=True adds mileage as an input to ALL models
#                   and a "linear (mileage only)" reference
# =====================================================================================
# =====================================================================================
# chem_transfer_all.py  --  paste this WHOLE file into ONE cell and run it once (prints nothing).
# = transformer_clean.py (data pipeline, slope features, physics-guided transformer, LSTM/CNN/Transformer baselines, benchmarks)
#   + transfer_chem.py (multi-source, chemistry-aware lab-to-field transfer: run_transfer = all labels, run_transfer_budget = few labels)
# =====================================================================================
# =====================================================================================
# transformer_clean.py  --  paste this WHOLE file into ONE notebook cell and run it once (prints nothing).
# physics-guided transformer: Physics-Guided multi-modal Transfer Transformer, benchmarked against LSTM / CNN / Transformer on ALL the data,
# including the transfer-learning checks (no rho token / lab pre-training of the weights).
# =====================================================================================

# ---------- part 1: data pipeline ----------
"""
lab2field_data.py  --  data pipeline: TJU (lab, source)  ->  field data (field, target)
=====================================================================================

Both sides are brought to the SAME representation, so msdat_model.MSDAT(in_ch=2, n_domains=6) can use them:

    x       (128, 2)  [ (V - 3.8)/0.3 ,  charging current / Q_ref ]
    v       (128,)    raw voltage in volts (voltage-aware position embedding)
    phys    (32,)     Q(V) curve on a 3.77-4.05 V grid divided by Q_ref   (+ pmask (32,))
    Q_ref = reference WINDOW capacity: lab = the cell's own window capacity in its first cycles (~1 Ah),
            field = q0 of the dataset (~41 Ah).  Both sides therefore use the same unit as the label (y = Q_window/Q_ref),
            which avoids the noisy SOC-based pack-capacity estimate (estimate_qfull is kept only as a diagnostic).
    domain  int       0 TJU-NCA | 1 TJU-NCM | 2 TJU-NCM+NCA | 3,4,5 = field data dataset 1,2,3
    y       float     relative SOH = window capacity / reference  (NaN if unlabeled)
    veh     int       cell id (lab) / car id (field)
    mileage float     ordering key inside a vehicle: cycle number (lab) / charge_segment (field)

Facts this code relies on (all read from your own reports):
  TJU csv columns : 'time/s','Ecell/V','<I>/mA' (charge +, mA),'cycle number'; irregular time steps; no temperature.
  field data cache : X (N,128,8) = [avgV, I(A, charging NEGATIVE), SOC%, maxV, minV, maxT, minT, time(s)], 10 s step;
                    meta has car, charge_segment (chronological), mileage, capacity (0 = unlabeled), label_str.

The numpy parts were tested on synthetic data in the authoring environment; the torch Dataset wrappers
only need torch.utils.data.Dataset (default collate handles the returned numpy dicts).
"""
import glob
import os
import re

import numpy as np
import pandas as pd

try:
    from torch.utils.data import Dataset
except ImportError:                      # lets the numpy parts run/test without torch
    Dataset = object

V_LO, V_HI = 3.77, 4.05
CAP_MIN, CAP_MAX = 28.28, 46.23      # valid field capacity labels (Ah), from the field data dataset description
DT, L = 10.0, 128
V_MU, V_SD = 3.8, 0.3
N_GRID = 32


# ----------------------------------------------------------------------------------------------
# Q(V) physics features of one snippet (same as in msdat_model.py)
# ----------------------------------------------------------------------------------------------
def qv_features(v, i, dt=DT, n_grid=N_GRID, v_lo=V_LO, v_hi=V_HI):
    v = np.asarray(v, dtype=np.float64)
    i = np.asarray(i, dtype=np.float64)
    q = np.cumsum(i * dt) / 3600.0
    vm = np.maximum.accumulate(v)
    grid = np.linspace(v_lo, v_hi, n_grid)
    cov = (grid >= vm.min()) & (grid <= vm.max())
    phys = np.zeros(n_grid)
    if cov.sum() >= 2:
        qg = np.interp(grid[cov], vm, q)
        phys[cov] = qg - qg[0]
    return phys.astype(np.float32), cov.astype(np.float32)


# ----------------------------------------------------------------------------------------------
# LAB side: TJU
# ----------------------------------------------------------------------------------------------
TJU_COLS = {"t": "time/s", "V": "Ecell/V", "I": "<I>/mA", "cyc": "cycle number", "Qd": "Q discharge/mA.h"}


def _longest_block(mask):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return None
    blocks = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    b = max(blocks, key=len)
    return int(b[0]), int(b[-1]) + 1


def build_tju(folder, domain_id, q_nom_ah, snippets_per_cycle=6, seed=0, min_cycles=20, max_files=None):
    """
    folder    : e.g. .../TJU_datasets/Dataset_2_NCM_battery   (csv files inside, searched recursively)
    domain_id : 0 NCA, 1 NCM, 2 NCM+NCA        q_nom_ah: 3.5 (NCA/NCM), 2.5 (NCM+NCA)
    Per cycle: take the charging block, resample to a 10 s grid, compute the window capacity (3.77-4.05 V) from the
    FULL charge curve (label), then cut `snippets_per_cycle` random 128-point windows (the inputs).
    y     = window capacity / median(first 5 valid cycles of the same cell)       (same definition as the field label)
    yfull = discharge capacity / median(first 5 cycles of the same cell)           (standard lab SOH, auxiliary label)
    Cycles whose yfull lies outside [0.5, 1.1] are removed as measurement errors.
    """
    rng = np.random.default_rng(seed)
    files = sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True))
    if max_files:
        files = files[:max_files]
    keys = ["V", "I", "y", "yfull", "cell", "cycle", "temp", "crate", "ref"]
    out = {k: [] for k in keys}
    info = []
    for ci, fn in enumerate(files):
        mt = re.match(r"CY(\d+)-([\d.]+)_([\d.]+)-#(\d+)", os.path.basename(fn))
        temp = float(mt.group(1)) if mt else np.nan
        df = pd.read_csv(fn, usecols=list(TJU_COLS.values()))
        t = df[TJU_COLS["t"]].values.astype(float)
        V = df[TJU_COLS["V"]].values.astype(float)
        I = df[TJU_COLS["I"]].values.astype(float) / 1000.0            # mA -> A
        cyc = df[TJU_COLS["cyc"]].values
        Qd = df[TJU_COLS["Qd"]].values.astype(float)
        cycles = []
        for c in np.unique(cyc[~np.isnan(cyc)]):
            s = np.flatnonzero(cyc == c)
            blk = _longest_block(I[s] > 0.05 * q_nom_ah)                # charging rows (> 0.05 C)
            if blk is None:
                continue
            tb, Vb, Ib = t[s][blk[0]:blk[1]], V[s][blk[0]:blk[1]], I[s][blk[0]:blk[1]]
            if tb[-1] - tb[0] < DT * L:
                continue
            q = np.concatenate([[0.0], np.cumsum(0.5 * (Ib[1:] + Ib[:-1]) * np.diff(tb))]) / 3600.0
            vm = np.maximum.accumulate(Vb)
            qw = np.nan
            if vm[0] <= V_LO and vm[-1] >= V_HI:
                qw = float(np.interp(V_HI, vm, q) - np.interp(V_LO, vm, q))
            tg = np.arange(tb[0], tb[-1], DT)
            cycles.append((int(c), np.interp(tg, tb, Vb).astype(np.float32),
                           np.interp(tg, tb, Ib).astype(np.float32), qw,
                           float(np.median(Ib[Ib > 0.5 * Ib.max()])) / q_nom_ah,
                           float(np.nanmax(Qd[s])) / 1000.0))                # discharge capacity of this cycle (Ah)
        good = [x for x in cycles if x[5] > 0.2 * q_nom_ah]
        ref_full = float(np.median([x[5] for x in good[:5]])) if len(good) >= 5 else np.nan
        if np.isfinite(ref_full):
            cycles = [x for x in cycles if 0.5 <= x[5] / ref_full <= 1.1]
        valid = [x[3] for x in cycles if np.isfinite(x[3])]
        if len(valid) < min_cycles:
            info.append(dict(file=os.path.basename(fn), cell=ci, used=False, n_valid=len(valid)))
            continue
        ref = float(np.median(valid[:5]))
        n_before = len(out["y"])
        for (c, Vg, Ig, qw, crate, cdis) in cycles:
            if not np.isfinite(qw):
                continue
            for _ in range(snippets_per_cycle):
                a = int(rng.integers(0, len(Vg) - L + 1))
                out["V"].append(Vg[a:a + L]); out["I"].append(Ig[a:a + L])
                out["y"].append(qw / ref); out["yfull"].append(cdis / ref_full); out["cell"].append(ci); out["cycle"].append(c)
                out["temp"].append(temp); out["crate"].append(crate); out["ref"].append(ref)
        info.append(dict(file=os.path.basename(fn), cell=ci, used=True, temp=temp, n_valid=len(valid),
                         ref_window_Ah=ref, last_over_first=valid[-1] / ref, ref_full_Ah=ref_full,
                         last_over_first_full=cycles[-1][5] / ref_full, n_snip=len(out["y"]) - n_before))
    arr = {k: np.asarray(v) for k, v in out.items()}
    arr["domain"] = np.full(len(arr["y"]), domain_id, dtype=np.int64)
    arr["qnom"] = np.full(len(arr["y"]), q_nom_ah, dtype=np.float32)
    arr["qref"] = arr.pop("ref").astype(np.float32)
    return arr, pd.DataFrame(info)


def concat_lab(parts):
    """Concatenate several build_tju outputs (cell ids are made globally unique)."""
    keys = parts[0].keys()
    off, res = 0, {k: [] for k in keys}
    for p in parts:
        for k in keys:
            res[k].append(p[k] + off if k == "cell" else p[k])
        off += int(p["cell"].max()) + 1 if len(p["cell"]) else 0
    return {k: np.concatenate(v) for k, v in res.items()}


# ----------------------------------------------------------------------------------------------
# FIELD side: field data cache (from build_cache)
# ----------------------------------------------------------------------------------------------
def load_ev(out_dir, d, clean=True):
    """clean=True: capacity labels outside [CAP_MIN, CAP_MAX] are treated as recording errors (-> unlabeled)."""
    X = np.load(f"{out_dir}/ds{d}_X.npy", mmap_mode="r")
    meta = pd.read_csv(f"{out_dir}/ds{d}_meta.csv", dtype={"label_str": str})
    meta["anom"] = meta.label_str.str[0] == "1"
    if clean:
        bad = (meta.capacity > 0) & ((meta.capacity < CAP_MIN) | (meta.capacity > CAP_MAX))
        meta.loc[bad, "capacity"] = 0.0
        meta.attrs["n_removed_labels"] = int(bad.sum())
    return X, meta


def estimate_qfull(X, chunk=100000):
    """Pack full capacity (Ah) = integral(|I| dt) / dSOC over snippets with dSOC > 5 %. Returns (median, p10, p90)."""
    vals = []
    for a in range(0, len(X), chunk):
        x = np.asarray(X[a:a + chunk], dtype=np.float64)
        dq = (-x[:, :, 1]).sum(1) * DT / 3600.0
        ds = x[:, -1, 2] - x[:, 0, 2]
        ok = (ds > 5) & (dq > 0)
        vals.append(dq[ok] / (ds[ok] / 100.0))
    v = np.concatenate(vals)
    return float(np.median(v)), float(np.percentile(v, 10)), float(np.percentile(v, 90))


def early_q0(meta):
    """Reference window capacity of a dataset: median over labeled cars of their early (first 10 %) capacity."""
    lab = meta[meta.capacity > 0].sort_values(["car", "charge_segment"])
    vals = [g.capacity.iloc[:max(3, len(g) // 10)].median() for _, g in lab.groupby("car") if len(g) >= 10]
    return float(np.median(vals))


def ref_capacity(meta, cars, pct=95):
    """Q_ref,d = pct-th percentile of the labels of `cars` (use TRAINING cars only).  SOH[%] = 100 * Q / Q_ref,d."""
    lab = meta[(meta.capacity > 0) & meta.car.isin(cars)]
    return float(np.percentile(lab.capacity.values, pct))


def labeled_train_cars(meta, split):
    """Labeled, non-anomalous cars that are not test cars (their labels may define Q_ref,d)."""
    cars = meta.loc[(meta.capacity > 0) & (~meta.anom), "car"].unique()
    return np.setdiff1d(cars, split["test"])


def segment_keys(meta, rows):
    """One integer per charging segment (car, charge_segment) for the given rows."""
    rows = np.asarray(rows)
    return meta.car.values[rows].astype(np.int64) * 100000 + meta.charge_segment.values[rows].astype(np.int64)


def soh_metrics(pred_q, true_q, qref, seg=None):
    """RMSE / MAE / MAPE in SOH[%] (SOH = 100*Q/Qref); optional segment-level RMSE (predictions averaged per segment)."""
    pred_q, true_q = np.asarray(pred_q, float), np.asarray(true_q, float)
    ok = ~np.isnan(true_q)
    p, t = 100.0 * pred_q[ok] / qref, 100.0 * true_q[ok] / qref
    e = p - t
    out = {"rmse_%": np.sqrt(np.mean(e ** 2)), "mae_%": np.mean(np.abs(e)), "mape_%": 100.0 * np.mean(np.abs(e) / t),
           "bias_%": e.mean(), "rmse_Ah": np.sqrt(np.mean((pred_q[ok] - true_q[ok]) ** 2)), "n": int(ok.sum())}
    if seg is not None:
        m = pd.Series(e).groupby(np.asarray(seg)[ok]).mean()
        out["seg_rmse_%"] = np.sqrt(np.mean(m.values ** 2))
        out["n_seg"] = int(len(m))
    return {k: (round(float(v), 3) if not isinstance(v, int) else v) for k, v in out.items()}


def make_splits(meta, seed=0, n_ft=15, n_val=10, drop_anomaly=True):
    """
    Car-level split. test cars are NEVER used for adaptation (inductive protocol).
      ft    : labeled cars whose few labels are used for fine-tuning
      val   : labeled cars for model selection
      test  : remaining labeled cars
      adapt : all cars except test (unlabeled snippets are used in stage 2)
    """
    per_car = meta.groupby("car").agg(n_lab=("capacity", lambda s: int((s > 0).sum())), anom=("anom", "first"))
    if drop_anomaly:
        per_car = per_car[~per_car.anom]
    lab_cars = per_car.index[per_car.n_lab > 0].to_numpy().copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(lab_cars)
    ft, val, test = lab_cars[:n_ft], lab_cars[n_ft:n_ft + n_val], lab_cars[n_ft + n_val:]
    adapt = np.setdiff1d(per_car.index.to_numpy(), test)
    return dict(ft=ft, val=val, test=test, adapt=adapt)


def rows_of(meta, cars, only_labeled=False):
    m = meta.car.isin(cars).to_numpy()
    if only_labeled:
        m = m & (meta.capacity > 0).to_numpy()
    return np.flatnonzero(m)


def sample_labels(meta, rows, n_labels, seed=0):
    """Pick a fixed number of labeled snippets (fixed counts, e.g. 50 / 200 / 1000) from `rows`."""
    rows = np.asarray(rows)
    rows = rows[(meta.capacity.values[rows] > 0)]
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(rows, size=min(n_labels, len(rows)), replace=False))


# ----------------------------------------------------------------------------------------------
# Datasets (return numpy dicts; torch default collate converts them)
# ----------------------------------------------------------------------------------------------
class _Base(Dataset):
    def __getitem__(self, i):
        V, I, qf, dom, y, veh, order = self._get(i)
        V = np.array(V, dtype=np.float32)          # copies (memmap rows are read-only -> torch warning otherwise)
        I = np.array(I, dtype=np.float32)
        phys, pmask = qv_features(V, I, DT)
        d = {"x": np.stack([(V - V_MU) / V_SD, I / qf], -1).astype(np.float32), "v": V,
             "phys": (phys / qf).astype(np.float32), "pmask": pmask,
             "domain": np.int64(dom), "y": np.float32(y), "veh": np.int64(veh), "mileage": np.float32(order)}
        if hasattr(self, "_extra"):
            d.update(self._extra(i))
        return d


class LabSet(_Base):
    def __init__(self, arr, idx=None):
        self.a = arr
        self.idx = np.arange(len(arr["y"])) if idx is None else np.asarray(idx)
        self.veh = arr["cell"][self.idx]

    def __len__(self):
        return len(self.idx)

    def _extra(self, i):
        return {"y_full": np.float32(self.a["yfull"][self.idx[i]])} if "yfull" in self.a else {}

    def _get(self, i):
        j, a = self.idx[i], self.a
        return a["V"][j], a["I"][j], a["qref"][j], a["domain"][j], a["y"][j], a["cell"][j], a["cycle"][j]


class EVSet(_Base):
    """X: memmap (N,128,8).  q0 = Q_ref,d of the dataset (ref_capacity(meta, training cars), 95th percentile)
    -> label y = capacity/q0 (SOH as a fraction) AND input scale."""

    def __init__(self, X, meta, idx, domain, q0, use_labels=True):
        self.X, self.idx = X, np.asarray(idx)
        cap = meta.capacity.values.astype(float)
        self.y = np.where(cap > 0, cap / q0, np.nan) if use_labels else np.full(len(cap), np.nan)
        self.car, self.seg = meta.car.values, meta.charge_segment.values
        self.domain, self.qref = int(domain), float(q0)
        self.veh = self.car[self.idx]

    def __len__(self):
        return len(self.idx)

    def _get(self, i):
        j = self.idx[i]
        x = np.asarray(self.X[j])
        return x[:, 0], -x[:, 1], self.qref, self.domain, self.y[j], self.car[j], self.seg[j]


class CarGroupedBatchSampler:
    """Batches made of several snippets from the SAME few cars -> needed by mileage_order_loss.
    Use:  DataLoader(ds, batch_sampler=CarGroupedBatchSampler(ds.veh, n_batches=500))"""

    def __init__(self, car_ids, n_batches, batch_size=64, cars_per_batch=8, seed=0):
        car_ids = np.asarray(car_ids)
        g = {c: np.flatnonzero(car_ids == c) for c in np.unique(car_ids)}
        self.groups = {c: ix for c, ix in g.items() if len(ix) >= 2}
        self.n_batches, self.bs, self.cpb, self.seed, self.epoch = n_batches, batch_size, cars_per_batch, seed, 0

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        cars = list(self.groups)
        k = max(2, self.bs // self.cpb)
        for _ in range(self.n_batches):
            chosen = rng.choice(len(cars), size=min(self.cpb, len(cars)), replace=False)
            b = []
            for ci in chosen:
                ix = self.groups[cars[ci]]
                b.extend(rng.choice(ix, size=min(k, len(ix)), replace=False).tolist())
            yield b


# ----------------------------------------------------------------------------------------------
# Trivial baselines (no neural network) -- every model must beat these
# ----------------------------------------------------------------------------------------------
def trivial_baselines(meta, split):
    """RMSE (Ah) on TEST cars of: train-mean predictor, linear-in-mileage, linear-in-life-fraction (charge_segment/max)."""
    m = meta.copy()
    m["life"] = m.charge_segment / m.groupby("car").charge_segment.transform("max")
    lab = m[m.capacity > 0]
    tr = lab[lab.car.isin(np.concatenate([split["ft"], split["val"]]))]
    te = lab[lab.car.isin(split["test"])]
    rmse = lambda p: float(np.sqrt(np.mean((te.capacity.values - p) ** 2)))
    res = {"n_train_snip": len(tr), "n_test_snip": len(te), "n_test_cars": te.car.nunique(),
           "test capacity std (Ah)": float(te.capacity.std()),
           "RMSE mean-predictor": rmse(tr.capacity.mean()),
           "RMSE median-predictor": rmse(tr.capacity.median())}
    for name in ("mileage", "life"):
        a, b = np.polyfit(tr[name].values, tr.capacity.values, 1)
        res[f"RMSE linear({name})"] = rmse(a * te[name].values + b)
    return res


# ---------- common imports ----------
import copy
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- part 2: slope features and lab reference ----------
BAND = (3.75, 4.10)
PACK_COLS = ["i_mean", "i_std", "t_max", "t_min", "soc_mean", "dsoc", "spread", "dq_n"]
SLOPE_COLS = ["v_mean", "beta_n", "b1_n", "b2_n"]


# ----------------------------------------------------------------------------------------------
# features and helpers (numpy / pandas)
# ----------------------------------------------------------------------------------------------
def slope_feats(V, I, qref, dt=10.0):
    """Scale-free slope features: charge measured in window units (divided by the healthy window capacity qref)."""
    q = np.cumsum(I / qref[:, None] * dt / 3600.0, axis=1)

    def slope(sl):
        qq, vv = q[:, sl], V[:, sl]
        qm, vm = qq.mean(1, keepdims=True), vv.mean(1, keepdims=True)
        return ((qq - qm) * (vv - vm)).sum(1) / np.maximum(((qq - qm) ** 2).sum(1), 1e-12)

    dv = V[:, -1] - V[:, 0]
    out = {"v_mean": V.mean(1)}
    for name, sl in (("beta_n", slice(0, 128)), ("b1_n", slice(0, 64)), ("b2_n", slice(64, 128))):
        s = slope(sl)
        out[name] = np.where((dv >= 0.005) & (s > 0), s, np.nan)
    return pd.DataFrame(out)


def field_features(X, meta, rows, q_ref, chunk=20000):
    out = []
    for a in range(0, len(rows), chunk):
        x = np.asarray(X[rows[a:a + chunk]], dtype=np.float64)                          # (n,128,8)
        V, I, soc, vmax, vmin, tmax, tmin = (x[:, :, k] for k in range(7))
        I = -I
        sf = slope_feats(V, I, np.full(len(x), q_ref))
        pk = pd.DataFrame(dict(i_mean=I.mean(1) / q_ref, i_std=I.std(1) / q_ref, t_max=tmax.mean(1), t_min=tmin.mean(1),
                               soc_mean=soc.mean(1), dsoc=soc[:, -1] - soc[:, 0], spread=(vmax - vmin).mean(1),
                               dq_n=np.abs(x[:, :127, 1]).sum(1) * 10.0 / 3600.0 / q_ref))
        out.append(pd.concat([sf, pk], axis=1))
    df = pd.concat(out, ignore_index=True)
    df["mileage"] = meta.mileage.values[rows] / 1e5
    return df


def in_band(F_):
    return (F_.beta_n.notna() & (F_.v_mean >= BAND[0]) & (F_.v_mean < BAND[1])).values


def healthy_curve(Fl, yl, ok, width=0.025, q=0.8):
    """Median slope of the healthiest 20 % lab snippets per voltage bin  ->  (bin centres, medians)."""
    thr = np.quantile(yl[ok], q)
    cen, med = [], []
    for lo in np.arange(BAND[0], BAND[1] - 1e-9, width):
        m = ok & (Fl.v_mean.values >= lo) & (Fl.v_mean.values < lo + width) & (yl >= thr)
        if m.sum() >= 20:
            cen.append(lo + width / 2)
            med.append(float(np.median(Fl.beta_n.values[m])))
    if len(cen) < 2:
        cen, med = [BAND[0], BAND[1]], [0.29, 0.29]
    return np.array(cen), np.array(med)

# ---------- part 3: self-supervised pre-training of the biLSTM encoder ----------
T_LEN, D_F, D_H = 128, 32, 128
CH_NAMES = ["V", "I(window units)", "SOC", "Vmax", "Vmin", "Tmax", "Tmin"]


# ----------------------------------------------------------------------------------------------
# data helpers (numpy)
# ----------------------------------------------------------------------------------------------
def geo_mask(n, T, ratio=0.5, lm=3.0, rng=None):
    """Geometric masking (Zerveas et al., TST): alternating masked / kept runs, mean masked run = lm, overall masked fraction = ratio.
    Returns an (n, T) float array: 1 = keep, 0 = masked."""
    rng = rng or np.random.default_rng()
    lu = lm * (1.0 - ratio) / ratio
    p_leave_masked, p_leave_keep = 1.0 / lm, 1.0 / lu
    keep = rng.random(n) > ratio
    out = np.empty((n, T), dtype=np.float32)
    for t in range(T):
        out[:, t] = keep
        r = rng.random(n)
        flip = np.where(keep, r < p_leave_keep, r < p_leave_masked)
        keep = np.where(flip, ~keep, keep)
    return out


def field_channels(X, rows, q_ref, chunk=20000):
    """(n, 128, 7): V, charging current / q_ref, SOC, Vmax, Vmin, Tmax, Tmin  (raw units)."""
    out = []
    for a in range(0, len(rows), chunk):
        x = np.asarray(X[rows[a:a + chunk]], dtype=np.float32)
        out.append(np.stack([x[:, :, 0], -x[:, :, 1] / q_ref, x[:, :, 2], x[:, :, 3], x[:, :, 4], x[:, :, 5], x[:, :, 6]], -1))
    return np.concatenate(out)


def lab_channels(lab, idx, seed=0):
    """(n, 128, 2): V (made field-like: 0.5 mV noise + 1 mV quantisation), current / own window capacity (raw units)."""
    rng = np.random.default_rng(seed)
    V = np.round(lab["V"][idx].astype(np.float64) + rng.normal(0, 0.0005, (len(idx), 128)), 3).astype(np.float32)
    I = (lab["I"][idx] / lab["qref"][idx][:, None]).astype(np.float32)
    return np.stack([V, I], -1)


def make_slow_lab(lab, factor=4.0, seed=0, dt=10.0):
    """Field-like RATE view of the lab snippets (physically: a slower charge shows a shorter piece of the same V(q) curve).
    Each lab snippet is converted to charge coordinates q = cumsum(I/qref*dt/3600), a random sub-range of 1/factor of its charge span is
    cropped and re-sampled to 128 points, and the current is divided by `factor`.  Labels / qref / cell ids are unchanged.
    NOT modelled: the IR / polarisation voltage offset of a different rate and the temperature (stay lab-like).
    factor is fixed a priori from the measured median C-rate ratio field/lab (~1.7 / 0.4 = 4.2); it is not tuned."""
    rng = np.random.default_rng(seed)
    V = np.asarray(lab["V"], np.float64); I = np.asarray(lab["I"], np.float64); qr = np.asarray(lab["qref"], np.float64)
    n, T = V.shape
    q = np.cumsum(I / qr[:, None] * dt / 3600.0, axis=1)
    Vn, In = np.empty((n, T), np.float32), np.empty((n, T), np.float32)
    g = np.linspace(0.0, 1.0, T)
    for i in range(n):
        span = q[i, -1] - q[i, 0]
        qi = q[i] + np.arange(T) * 1e-12                                   # keep strictly increasing for interp
        if not np.isfinite(span) or span <= 1e-9:
            Vn[i], In[i] = V[i], I[i] / factor
            continue
        w = span / factor
        q0 = q[i, 0] + rng.random() * (span - w)
        qg = q0 + w * g
        Vn[i] = np.interp(qg, qi, V[i]); In[i] = np.interp(qg, qi, I[i]) / factor
    out = dict(lab); out["V"], out["I"] = Vn, In
    return out


def lab_pack_frame(Lc, temp, mode, pack_cols):
    """Pack-token table for LAB snippets (default: all NaN = tokens absent, as before).
    mode "cur"      : i_mean, i_std, dq_n computed from the lab snippet exactly as field_features does (same units: I / q_window)
    mode "cur+temp" : additionally t_max = t_min = the cell's test temperature (lab `temp`), only where it is a finite number
    soc_mean, dsoc, spread (and mileage) stay absent for lab: the lab has no such quantity."""
    n = len(Lc); I = Lc[:, :, 1].astype(np.float64)
    d = {c: np.full(n, np.nan) for c in pack_cols}
    d["i_mean"] = I.mean(1); d["i_std"] = I.std(1); d["dq_n"] = np.abs(I[:, :127]).sum(1) * 10.0 / 3600.0
    if mode == "cur+temp":
        t = np.asarray(temp, np.float64); d["t_max"] = t; d["t_min"] = t.copy()
    return pd.DataFrame(d)


def inband_raw(Vraw, lo=3.75, hi=4.10):
    vm = Vraw.mean(1)
    return (vm >= lo) & (vm < hi) & ((Vraw[:, -1] - Vraw[:, 0]) >= 0.005)


# ----------------------------------------------------------------------------------------------
# the networks
# ----------------------------------------------------------------------------------------------
class SSLNet(nn.Module):
    def __init__(self, T=T_LEN, d_f=D_F, d_h=D_H):
        super().__init__()
        self.lstm = nn.LSTM(1, d_f // 2, num_layers=1, batch_first=True, bidirectional=True)     # encoder f
        self.proj = nn.Linear(T * d_f, d_h)                                                      # projector h
        self.dec = nn.Linear(d_f, 1)                                                             # decoder d
        self.log_var = nn.Parameter(torch.zeros(2))                                              # homoscedastic weights

    def encode(self, s):                                  # s: (M, T) -> (M, T, d_f)
        return self.lstm(s.unsqueeze(-1))[0]


def ssl_loss(model, series, series_masked, tau=0.1):
    """series, series_masked: (M, T) aligned rows. Returns total loss, L_r, L_c."""
    M = series.size(0)
    X = torch.cat([series, series_masked], 0)                                   # (2M, T)
    P = model.encode(X)                                                         # (2M, T, d_f)
    Pf = P.flatten(1)
    S = F.normalize(model.proj(Pf), dim=-1)                                     # (2M, d_h)
    D = (S @ S.t()) / tau
    D = D.masked_fill(torch.eye(2 * M, dtype=torch.bool, device=D.device), float("-inf"))
    pos = torch.cat([torch.arange(M, 2 * M), torch.arange(0, M)]).to(D.device)  # counterpart of every series
    Lc = F.cross_entropy(D, pos)                                                # snippet-wise contrastive loss
    W = torch.softmax(D, dim=-1)                                                # similarity weights, zero on the diagonal
    Phat = (W @ Pf).view_as(P)                                                  # similarity-weighted point-wise representation
    Xhat = model.dec(Phat).squeeze(-1)                                          # (2M, T)
    Lr = F.mse_loss(Xhat, torch.cat([series, series], 0))
    lv = model.log_var
    loss = 0.5 * torch.exp(-lv[0]) * Lr + 0.5 * lv[0] + 0.5 * torch.exp(-lv[1]) * Lc + 0.5 * lv[1]
    return loss, Lr, Lc


def pretrain(Xp, Xl=None, epochs=5, bs_f=32, bs_l=16, lr=1e-3, tau=0.1, ratio=0.5, seed=0, tag=""):
    """Xp: (N,128,7) standardised field snippets (labels NOT used); Xl: optional (N,128,2) standardised lab snippets."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SSLNet().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = len(Xp) // bs_f
    t0 = time.time()
    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(Xp))
        tot = np.zeros(3)
        model.train()
        for st in range(steps):
            xf = Xp[perm[st * bs_f:(st + 1) * bs_f]]
            series = xf.transpose(0, 2, 1).reshape(-1, T_LEN)
            if Xl is not None:
                xl = Xl[rng.integers(0, len(Xl), bs_l)]
                series = np.concatenate([series, xl.transpose(0, 2, 1).reshape(-1, T_LEN)], 0)
            masked = series * geo_mask(len(series), T_LEN, ratio, 3.0, rng)
            loss, Lr, Lc = ssl_loss(model, torch.as_tensor(series, device=dev), torch.as_tensor(masked, device=dev), tau)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += [loss.item(), Lr.item(), Lc.item()]
        tot /= steps
        print(f"  pre-training {tag} epoch {ep}/{epochs}: loss {tot[0]:.3f}  recon {tot[1]:.4f}  contrastive {tot[2]:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    return copy.deepcopy(model.lstm.state_dict())

# ---------- part 4: physics-guided transformer and benchmarks ----------
SHARED = ["v_mean", "beta_n", "b1_n", "b2_n", "rho"]          # exist in lab AND field
Y_MU, Y_SD = 0.90, 0.08                                        # fixed scaling of the SOH fraction (lab and field alike)


# ----------------------------------------------------------------------------------------------
# the network
# ----------------------------------------------------------------------------------------------
class PhysicsGuidedTransformer(nn.Module):
    def __init__(self, n_ch=7, n_shared=5, n_pack=8, d=64, heads=4, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(1, 16, num_layers=1, batch_first=True, bidirectional=True)      # same shape as the SSL encoder
        self.ch_proj = nn.Linear(32, d)
        self.ch_emb = nn.Parameter(torch.randn(n_ch, d) * 0.02)
        self.w_sh = nn.Parameter(torch.randn(n_shared, d) * 0.1); self.b_sh = nn.Parameter(torch.zeros(n_shared, d))
        self.w_pk = nn.Parameter(torch.randn(n_pack, d) * 0.1); self.b_pk = nn.Parameter(torch.zeros(n_pack, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))

    def forward(self, seq, f_sh, f_pk, ch, m_sh, m_pk):
        B, T, C = seq.shape
        out = self.lstm(seq.permute(0, 2, 1).reshape(B * C, T).unsqueeze(-1))[0]             # (B*C, T, 32)
        ch_tok = self.ch_proj(out.mean(1)).view(B, C, -1) + self.ch_emb                       # one token per variable
        tok = torch.cat([self.cls.expand(B, -1, -1), ch_tok,
                         f_sh.unsqueeze(-1) * self.w_sh + self.b_sh,                          # physics (shared) tokens
                         f_pk.unsqueeze(-1) * self.w_pk + self.b_pk], dim=1)                  # pack tokens
        present = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=seq.device), ch, m_sh, m_pk], dim=1)
        h = self.enc(tok, src_key_padding_mask=~present)                                      # absent tokens are masked
        o = self.head(h[:, 0])
        return o[:, 0], o[:, 1].clamp(-6.0, 3.0)                                              # mean, log-variance


# ablation switches (all True = the full physics-guided transformer). Used only by the ablation cell; masks tokens at forward time, so training AND prediction see the same input.
ABL = dict(phys=True, pack=True, chan=True, rho=True, nll=True)


def _nll(mu, lv, y):
    if not ABL["nll"]:                                             # ablation: plain squared error instead of the heteroscedastic Gaussian NLL
        return F.mse_loss(mu, y)
    return (0.5 * torch.exp(-lv) * (y - mu) ** 2 + 0.5 * lv).mean()


# ----------------------------------------------------------------------------------------------
# input construction (numpy / pandas)
# ----------------------------------------------------------------------------------------------
def _tok(df, cols, mu, sd, n):
    """Standardise numerical features; NaN or absent -> 0 with mask False."""
    if df is None:
        return np.zeros((n, len(cols)), np.float32), np.zeros((n, len(cols)), bool)
    a = df[cols].values.astype(np.float64)
    m = np.isfinite(a)
    return np.where(m, (a - mu) / sd, 0.0).astype(np.float32), m


def build_inputs(seq, ch_present, shared_df, pack_df, y, stats, pack_cols=None):
    """seq: (n,128,c) standardised channels (c = 7 field, 2 lab -> zero-padded to 7). Returns a dict of numpy arrays."""
    n = len(seq)
    if seq.shape[-1] < 7:
        seq = np.concatenate([seq, np.zeros((n, seq.shape[1], 7 - seq.shape[-1]), np.float32)], -1)
    f_sh, m_sh = _tok(shared_df, SHARED, stats["mu_sh"], stats["sd_sh"], n)
    f_pk, m_pk = _tok(pack_df, pack_cols or PACK_COLS, stats["mu_pk"], stats["sd_pk"], n)
    ch = np.tile(np.asarray(ch_present, bool), (n, 1))
    yy = ((np.asarray(y, np.float64) - Y_MU) / Y_SD).astype(np.float32)
    return dict(seq=seq.astype(np.float32), f_sh=f_sh, f_pk=f_pk, ch=ch, m_sh=m_sh, m_pk=m_pk, y=yy)


def _to_t(d):
    return {k: torch.as_tensor(v, device=dev) for k, v in d.items()}


def _fwd(m, d, idx):
    m_sh, m_pk, ch = d["m_sh"][idx], d["m_pk"][idx], d["ch"][idx]
    if not ABL["phys"]:
        m_sh = torch.zeros_like(m_sh)                              # ablation: all physics tokens masked
    elif not ABL["rho"]:
        m_sh = m_sh.clone(); m_sh[:, SHARED.index("rho")] = False  # ablation: only the lab-derived rho token masked
    if not ABL["pack"]:
        m_pk = torch.zeros_like(m_pk)                              # ablation: all pack tokens masked
    if not ABL["chan"]:
        ch = torch.zeros_like(ch)                                  # ablation: all channel (waveform) tokens masked
    return m(d["seq"][idx], d["f_sh"][idx], d["f_pk"][idx], ch, m_sh, m_pk)


def predict_transformer(m, d, bs=1024):
    """Returns (mean, sigma) in SOH-fraction units."""
    m.eval(); mus, sig = [], []
    n = len(d["y"])
    with torch.no_grad():
        for a in range(0, n, bs):
            mu, lv = _fwd(m, d, slice(a, a + bs))
            mus.append(mu.cpu().numpy()); sig.append(torch.exp(0.5 * lv).cpu().numpy())
    return np.concatenate(mus).astype(np.float64) * Y_SD + Y_MU, np.concatenate(sig).astype(np.float64) * Y_SD


def fit_transformer(model, tr, va, groups, epochs=40, bs=128, patience=8, seed=0, wd=1e-4):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(groups, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    n, best, best_sd, bad = len(tr["y"]), 1e9, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for a in range(0, n, bs):
            b = perm[a:a + bs].to(dev)
            mu, lv = _fwd(model, tr, b)
            loss = _nll(mu, lv, tr["y"][b])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        mu_v, _ = predict_transformer(model, va)
        v = float(np.sqrt(np.mean((mu_v - (va["y"].cpu().numpy() * Y_SD + Y_MU)) ** 2)))
        sched.step(v)
        if v < best - 1e-6:
            best, best_sd, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_sd)
    return best


# ----------------------------------------------------------------------------------------------
# experiment
# ----------------------------------------------------------------------------------------------
def run_transformer(X, meta, lab, budgets=(3, 10, 20), n_subsets=5, n_ft=60, n_val=10, n_pre=40000, n_lab=60000,
            ssl_epochs=5, lab_epochs=6, include_lab=False):
    """
    Proposed method scratch | Proposed method + SSL (main model) | ablations of the main model:
      Proposed method + SSL (no rho)            - the lab-reference token rho is hidden        -> what does the lab reference give?
      Proposed method + SSL (no physics tokens) - all slope / voltage-level tokens are hidden  -> what do the physics tokens give?
    [| Proposed method + SSL + lab-supervised pre-training, only if include_lab=True; it did not help in the first full run].
    """
    sp = make_splits(meta, seed=0, n_ft=n_ft, n_val=n_val)
    q = ref_capacity(meta, labeled_train_cars(meta, sp))
    rng = np.random.default_rng(0)
    pack = list(PACK_COLS)

    # ---- laboratory side: slope features, healthy reference curve, rho ----
    li = np.sort(rng.choice(len(lab["y"]), size=min(n_lab, len(lab["y"])), replace=False))
    Lc = lab_channels(lab, li)                                                            # (n,128,2) raw: V, I/qref
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl = lab["y"][li].astype(np.float64)
    okl = in_band(Fl)
    cen, med = healthy_curve(Fl, yl, okl)
    ref_h = lambda v: np.interp(v, cen, med)
    Fl["rho"] = ref_h(Fl.v_mean.values) / Fl.beta_n.values
    for c in ("beta_n", "b1_n", "b2_n", "rho"):
        Fl.loc[~okl, c] = np.nan                                                          # physics tokens only inside the band

    # ---- field side ----
    def fdata(cars, st):
        rows = rows_of(meta, cars, only_labeled=True)[::st]
        F_ = field_features(X, meta, rows, q)
        ib = in_band(F_)
        F_["rho"] = ref_h(F_.v_mean.values) / F_.beta_n.values
        for c in ("beta_n", "b1_n", "b2_n", "rho"):
            F_.loc[~ib, c] = np.nan
        return rows, F_, ib, meta.capacity.values[rows] / q, meta.car.values[rows]

    rows_p, Fp, ib_p, yp, cp = fdata(sp["ft"], 4)
    rows_v, Fv, ib_v, yv, _ = fdata(sp["val"], 8)
    rows_t, Ft, ib_t, yt, _ = fdata(sp["test"], 3)
    rows_pre = np.sort(rng.choice(rows_of(meta, sp["adapt"]), size=n_pre, replace=False))
    Xpre = field_channels(X, rows_pre, q)
    mu_c, sd_c = Xpre.reshape(-1, 7).mean(0), Xpre.reshape(-1, 7).std(0) + 1e-6
    norm_seq = lambda a: ((a - mu_c[: a.shape[-1]]) / sd_c[: a.shape[-1]]).astype(np.float32)
    stats = dict(mu_sh=np.nanmean(Fp[SHARED].values, 0), sd_sh=np.nanstd(Fp[SHARED].values, 0) + 1e-6,
                 mu_pk=Fp[pack].values.mean(0), sd_pk=Fp[pack].values.std(0) + 1e-6)

    full = [True] * 7
    P_np = build_inputs(norm_seq(field_channels(X, rows_p, q)), full, Fp, Fp, yp, stats)
    D_v = _to_t(build_inputs(norm_seq(field_channels(X, rows_v, q)), full, Fv, Fv, yv, stats))
    D_t = _to_t(build_inputs(norm_seq(field_channels(X, rows_t, q)), full, Ft, Ft, yt, stats))
    rho_i = SHARED.index("rho")

    def hide(d, which):                                           # ablations: hide tokens (mask + zero value)
        e = {k: v.clone() for k, v in d.items()}
        cols = [rho_i] if which == "rho" else list(range(len(SHARED)))
        e["m_sh"][:, cols] = False
        e["f_sh"][:, cols] = 0.0
        return e

    D_v_ab = {w: hide(D_v, w) for w in ("rho", "phys")}
    D_t_ab = {w: hide(D_t, w) for w in ("rho", "phys")}
    print(f"field: pool {len(yp)} | val {len(yv)} | test {len(yt)} snippets ({ib_t.mean()*100:.0f}% in the 3.75-4.10 V band) | Q_ref {q:.2f} Ah")

    # ---- stage A: self-supervised pre-training of the biLSTM (field series, no labels) ----
    Xpre_n = norm_seq(Xpre)
    sd_field = pretrain(Xpre_n, None, epochs=ssl_epochs, tag="field only")

    # ---- optional stage B: supervised pre-training on LAB snippets ----
    lab_sd = None
    if include_lab:
        Xl_n = norm_seq(Lc[: min(20000, len(Lc))])
        sd_both = pretrain(Xpre_n, Xl_n, epochs=ssl_epochs, tag="field + lab")
        cell = lab["cell"][li]
        trm, vam = cell % 10 != 0, cell % 10 == 0
        lab_in = build_inputs(norm_seq(Lc), [True, True] + [False] * 5, Fl, None, yl, stats)
        D_l_tr = _to_t({k: v[trm] for k, v in lab_in.items()})
        D_l_va = _to_t({k: v[vam] for k, v in lab_in.items()})
        torch.manual_seed(0)
        lab_model = PhysicsGuidedTransformer().to(dev)
        lab_model.lstm.load_state_dict(sd_both)
        best = fit_transformer(lab_model, D_l_tr, D_l_va, [{"params": lab_model.parameters(), "lr": 1e-3}],
                       epochs=lab_epochs, bs=256, patience=4)
        print(f"stage B (lab supervised pre-training): lab validation RMSE {100 * best:.2f} % SOH")
        lab_sd = copy.deepcopy(lab_model.state_dict())

    # ---- stage C: fine-tuning on a few labeled field vehicles ----
    variants = [("Proposed method scratch", None, None, None), ("Proposed method + SSL", sd_field, None, None),
                ("Proposed method + SSL (no rho)", sd_field, None, "rho"), ("Proposed method + SSL (no physics tokens)", sd_field, None, "phys")]
    if include_lab:
        variants.append(("Proposed method + SSL + lab", None, lab_sd, None))
    names = ["mean predictor"] + [v[0] for v in variants]
    pct = lambda P, m=None: 100.0 * float(np.sqrt(np.mean(((P - yt) if m is None else (P - yt)[m]) ** 2)))
    results = {}
    for k in budgets:
        R_all = {n: [] for n in names}; R_in = {n: [] for n in names}; COV, SIG, COV_CAL, WID = [], [], [], []
        for s in range(n_subsets if k < len(sp["ft"]) else 1):
            cars = np.random.default_rng(s).choice(sp["ft"], size=min(k, len(sp["ft"])), replace=False)
            m = np.isin(cp, cars)
            if m.sum() < 30:
                continue
            tr = _to_t({kk: v[m] for kk, v in P_np.items()})
            tr_ab = {w: hide(tr, w) for w in ("rho", "phys")}
            preds = {"mean predictor": np.full_like(yt, yp[m].mean())}
            for name, init, pre, ab in variants:
                torch.manual_seed(s)
                mdl = PhysicsGuidedTransformer().to(dev)
                if pre is not None:
                    mdl.load_state_dict(pre)
                    new = [mdl.w_pk, mdl.b_pk]
                    old = [p for p in mdl.parameters() if all(p is not z for z in new)]
                    groups = [{"params": old, "lr": 3e-4}, {"params": new, "lr": 2e-3}]
                else:
                    if init is not None:
                        mdl.lstm.load_state_dict(init)
                    groups = [{"params": mdl.parameters(), "lr": 1e-3}]
                d_tr, d_va, d_te = (tr, D_v, D_t) if ab is None else (tr_ab[ab], D_v_ab[ab], D_t_ab[ab])
                fit_transformer(mdl, d_tr, d_va, groups, seed=s)
                mu_t, sg_t = predict_transformer(mdl, d_te)
                preds[name] = mu_t
                if name == "Proposed method + SSL":                                                     # uncertainty of the main model
                    COV.append(float((np.abs(yt - mu_t) <= 1.645 * sg_t)[ib_t].mean())); SIG.append(float(sg_t[ib_t].mean() * 100))
                    mu_v, sg_v = predict_transformer(mdl, D_v)                                      # split-conformal scaling on the val vehicles
                    z = np.abs((D_v["y"].cpu().numpy() * Y_SD + Y_MU) - mu_v) / np.maximum(sg_v, 1e-6)
                    c = float(np.quantile(z, 0.90))
                    COV_CAL.append(float((np.abs(yt - mu_t) <= c * sg_t)[ib_t].mean()))
                    WID.append(float(2 * c * sg_t[ib_t].mean() * 100))
            for n in names:
                R_all[n].append(pct(preds[n])); R_in[n].append(pct(preds[n], ib_t))
        if not R_all[names[0]]:
            continue
        results[k] = (R_all, R_in)
        print(f"\n{k} labeled vehicles (mean over {len(R_all[names[0]])} random vehicle subsets), RMSE in SOH %:")
        print(f"   {'':22s}" + "".join(f"{n:>30s}" for n in names))
        print(f"   {'all test snippets':22s}" + "".join(f"{np.mean(R_all[n]):30.3f}" for n in names))
        print(f"   {'inside 3.75-4.10 V':22s}" + "".join(f"{np.mean(R_in[n]):30.3f}" for n in names))
        print(f"   uncertainty of Proposed method + SSL (inside the band): mean sigma {np.mean(SIG):.2f} % SOH | raw 90 % interval covers "
              f"{100 * np.mean(COV):.0f} % | after conformal calibration {100 * np.mean(COV_CAL):.0f} % (ideal 90 %), "
              f"mean interval width {np.mean(WID):.1f} SOH points", flush=True)
        pairs = [("mean predictor", "Proposed method + SSL"), ("Proposed method scratch", "Proposed method + SSL"), ("Proposed method + SSL (no rho)", "Proposed method + SSL"),
                 ("Proposed method + SSL (no physics tokens)", "Proposed method + SSL")]
        if include_lab:
            pairs.append(("Proposed method + SSL", "Proposed method + SSL + lab"))
        for a_, b_ in pairs:
            wins = sum(y < x for x, y in zip(R_in[a_], R_in[b_]))
            gain = 100 * (np.mean(R_in[a_]) - np.mean(R_in[b_])) / np.mean(R_in[a_])
            print(f"   {b_} vs {a_}: {gain:+.1f} % (better in {wins}/{len(R_in[a_])} subsets, in-band snippets)")
    return results



# ----------------------------------------------------------------------------------------------
# benchmark against the usual deep-learning baselines (same data, same labels, same split, same metrics)
# ----------------------------------------------------------------------------------------------
class SeqBaseline(nn.Module):
    """Literature-style baselines: LSTM / 1D-CNN / Transformer on the 7-channel snippet, plus a scalar encoder for the pack
    features (the same inputs that the paper-1 baselines received)."""

    def __init__(self, kind, n_ch=7, n_sc=8, T=128):
        super().__init__()
        self.kind = kind
        if kind == "LSTM":
            self.enc = nn.LSTM(n_ch, 32, num_layers=1, batch_first=True)
        elif kind == "CNN":
            self.enc = nn.Sequential(nn.Conv1d(n_ch, 32, 5, padding=2), nn.ReLU(), nn.Conv1d(32, 32, 5, padding=2), nn.ReLU())
        elif kind == "Transformer":
            self.inp = nn.Linear(n_ch, 32)
            self.pos = nn.Parameter(torch.zeros(1, T, 32))
            layer = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.1, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        else:
            raise ValueError(kind)
        self.scal = nn.Sequential(nn.Linear(n_sc, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, seq, sc):
        if self.kind == "LSTM":
            h = self.enc(seq)[0][:, -1]
        elif self.kind == "CNN":
            h = self.enc(seq.transpose(1, 2)).mean(-1)
        else:
            h = self.enc(self.inp(seq) + self.pos).mean(1)
        return self.head(torch.cat([h, self.scal(sc)], dim=-1)).squeeze(-1)


# BASE_PHYS = True: the LSTM / CNN / Transformer baselines ALSO receive the 5 physics features (v_mean, beta_n, b1_n, b2_n, rho) next to the 8 pack
# features (fair-comparison variant). False = standard baselines (pack features only), as in all earlier runs.
BASE_PHYS = False


def _sc(d, idx):
    """scalar input of the baselines: pack features (+ physics features when BASE_PHYS). Absent values are 0 (as for physics-guided transformer, which masks them)."""
    s_ = d["f_pk"][idx]
    return torch.cat([s_, d["f_sh"][idx]], dim=-1) if BASE_PHYS else s_


def _predict_base(m, d, bs=1024):
    m.eval(); out = []
    with torch.no_grad():
        for a in range(0, len(d["y"]), bs):
            out.append(m(d["seq"][a:a + bs], _sc(d, slice(a, a + bs))).cpu().numpy())
    return np.concatenate(out).astype(np.float64) * Y_SD + Y_MU


def fit_base(m, tr, va, epochs=40, bs=256, patience=8, lr=1e-3, seed=0):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    yv = va["y"].cpu().numpy() * Y_SD + Y_MU
    n, best, best_sd, bad = len(tr["y"]), 1e9, None, 0
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n, generator=g)
        for a in range(0, n, bs):
            b = perm[a:a + bs].to(dev)
            loss = F.mse_loss(m(tr["seq"][b], _sc(tr, b)), tr["y"][b])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        v = float(np.sqrt(np.mean((_predict_base(m, va) - yv) ** 2)))
        sched.step(v)
        if v < best - 1e-6:
            best, best_sd, bad = v, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_sd)
    return best


LIT_NOTE = ("   literature for orientation (different splits / protocols, NOT the same experiment): field data benchmark RMSE 1.73-1.88 Ah "
            "(all datasets, 5-fold CV, LSTM best); Arunan et al. (10 % of the labeled vehicles of one manufacturer) RMSE 1.16-1.40 Ah, MAPE 2.4-2.6 %; "
            "van den Hoven & Rankovic (Energy Systems 2026) best LSTM RMSE 1.42, MAPE 2.70 %")


def run_benchmark(X, meta, lab, use_mileage=False, budgets=(10, 60), n_subsets=3, n_ft=60, n_val=10, n_pre=40000, ssl_epochs=5):
    """
    Same inputs, same vehicle-disjoint split, same metrics for: LSTM | CNN | Transformer | Proposed method scratch | Proposed method + SSL.
    use_mileage=True adds the accumulated mileage as one more pack feature for ALL models.
    Headline numbers = ALL test snippets (as in the literature); the 3.75-4.10 V columns are shown additionally.
    """
    sp = make_splits(meta, seed=0, n_ft=n_ft, n_val=n_val)
    q = ref_capacity(meta, labeled_train_cars(meta, sp))
    rng = np.random.default_rng(0)
    pack = list(PACK_COLS) + (["mileage"] if use_mileage else [])

    li = np.sort(rng.choice(len(lab["y"]), size=min(60000, len(lab["y"])), replace=False))      # lab -> healthy slope reference (rho)
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    okl = in_band(Fl)
    cen, med = healthy_curve(Fl, lab["y"][li].astype(np.float64), okl)
    ref_h = lambda v: np.interp(v, cen, med)

    def fdata(cars, st):
        rows = rows_of(meta, cars, only_labeled=True)[::st]
        F_ = field_features(X, meta, rows, q)
        ib = in_band(F_)
        F_["rho"] = ref_h(F_.v_mean.values) / F_.beta_n.values
        for c in ("beta_n", "b1_n", "b2_n", "rho"):
            F_.loc[~ib, c] = np.nan
        return rows, F_, ib, meta.capacity.values[rows] / q, meta.car.values[rows]

    rows_p, Fp, _, yp, cp = fdata(sp["ft"], 4)
    rows_v, Fv, _, yv, _ = fdata(sp["val"], 8)
    rows_t, Ft, ib_t, yt, _ = fdata(sp["test"], 3)
    seg_t = segment_keys(meta, rows_t)
    rows_pre = np.sort(rng.choice(rows_of(meta, sp["adapt"]), size=n_pre, replace=False))
    Xpre = field_channels(X, rows_pre, q)
    mu_c, sd_c = Xpre.reshape(-1, 7).mean(0), Xpre.reshape(-1, 7).std(0) + 1e-6
    norm_seq = lambda a: ((a - mu_c) / sd_c).astype(np.float32)
    stats = dict(mu_sh=np.nanmean(Fp[SHARED].values, 0), sd_sh=np.nanstd(Fp[SHARED].values, 0) + 1e-6,
                 mu_pk=Fp[pack].values.mean(0), sd_pk=Fp[pack].values.std(0) + 1e-6)
    full = [True] * 7
    P_np = build_inputs(norm_seq(field_channels(X, rows_p, q)), full, Fp, Fp, yp, stats, pack)
    D_v = _to_t(build_inputs(norm_seq(field_channels(X, rows_v, q)), full, Fv, Fv, yv, stats, pack))
    D_t = _to_t(build_inputs(norm_seq(field_channels(X, rows_t, q)), full, Ft, Ft, yt, stats, pack))
    print(f"mileage as an input: {use_mileage} | field: pool {len(yp)} | val {len(yv)} | test {len(yt)} snippets "
          f"({ib_t.mean()*100:.0f}% in the 3.75-4.10 V band) | Q_ref {q:.2f} Ah")
    sd_field = pretrain(norm_seq(Xpre), None, epochs=ssl_epochs, tag="field only")

    names = ["mean predictor", "LSTM", "CNN", "Transformer", "Proposed method scratch", "Proposed method + SSL"]
    results = {}
    for k in budgets:
        M = {n: [] for n in names}
        for s in range(n_subsets if k < len(sp["ft"]) else 1):
            cars = np.random.default_rng(s).choice(sp["ft"], size=min(k, len(sp["ft"])), replace=False)
            m = np.isin(cp, cars)
            if m.sum() < 30:
                continue
            tr = _to_t({kk: v[m] for kk, v in P_np.items()})
            preds = {"mean predictor": np.full_like(yt, yp[m].mean())}
            for kind in ("LSTM", "CNN", "Transformer"):
                torch.manual_seed(s)
                mdl = SeqBaseline(kind, n_sc=len(pack)).to(dev)
                fit_base(mdl, tr, D_v, seed=s)
                preds[kind] = _predict_base(mdl, D_t)
            for name, init in (("Proposed method scratch", None), ("Proposed method + SSL", sd_field)):
                torch.manual_seed(s)
                mdl = PhysicsGuidedTransformer(n_pack=len(pack)).to(dev)
                if init is not None:
                    mdl.lstm.load_state_dict(init)
                fit_transformer(mdl, tr, D_v, [{"params": mdl.parameters(), "lr": 1e-3}], seed=s)
                preds[name] = predict_transformer(mdl, D_t)[0]
            for n in names:
                a = soh_metrics(preds[n] * q, yt * q, q, seg=seg_t)
                b = soh_metrics(preds[n][ib_t] * q, yt[ib_t] * q, q)
                M[n].append(dict(a, rmse_band=b["rmse_%"], ah_band=b["rmse_Ah"]))
        if not M[names[0]]:
            continue
        results[k] = M
        mean = lambda n, key: float(np.mean([r[key] for r in M[n]]))
        print(f"\n{k} labeled vehicles (mean over {len(M[names[0]])} random vehicle subsets); metrics on ALL test snippets unless stated")
        print(f"   {'model':16s} {'RMSE %':>8s} {'MAE %':>8s} {'MAPE %':>8s} {'RMSE Ah':>9s} {'segment RMSE %':>15s} {'RMSE % 3.75-4.10V':>19s} {'RMSE Ah 3.75-4.10V':>19s}")
        for n in names:
            print(f"   {n:16s} {mean(n, 'rmse_%'):8.3f} {mean(n, 'mae_%'):8.3f} {mean(n, 'mape_%'):8.3f} {mean(n, 'rmse_Ah'):9.3f} "
                  f"{mean(n, 'seg_rmse_%'):15.3f} {mean(n, 'rmse_band'):19.3f} {mean(n, 'ah_band'):19.3f}")
        print(LIT_NOTE, flush=True)
    return results



# ----------------------------------------------------------------------------------------------
# FULL-DATA benchmark: all three manufacturers, all labeled vehicles, ALL snippets (no sub-sampling, no label budgets)
# ----------------------------------------------------------------------------------------------
def make_splits_all(metas, seed=0, frac=(0.70, 0.15), drop_anomaly=False, mode="random"):
    """Vehicle-level split stratified by manufacturer (70 / 15 / 15). metas: {dataset_id: meta}.
    Every labeled vehicle is used (also the flagged ones) unless drop_anomaly=True.
    mode="extrap": the test vehicles are the ones with the LOWEST mean capacity (the most aged ones); train / validation vehicles are drawn at random
    (seed) from the others -- the laboratory data cover a SOH range that the training vehicles do not reach."""
    out = {}
    for d, meta in metas.items():
        lab_cars = meta.loc[meta.capacity > 0].groupby("car").anom.first()
        if drop_anomaly:
            lab_cars = lab_cars[~lab_cars]
        ids = lab_cars.index.to_numpy().copy()
        np.random.default_rng(seed + d).shuffle(ids)
        n = len(ids)
        n_tr = max(1, int(round(frac[0] * n)))
        n_va = max(1, int(round(frac[1] * n)))
        if n_tr + n_va >= n:                                   # tiny manufacturers: keep at least one test vehicle
            n_tr, n_va = max(1, n - 2), 1
        if mode == "extrap":
            mc = meta.loc[meta.capacity > 0].groupby("car").capacity.mean().reindex(ids)
            order = np.argsort(mc.values)
            n_te = n - n_tr - n_va
            te, rest = ids[order[:n_te]].copy(), ids[order[n_te:]].copy()
            np.random.default_rng(seed + d).shuffle(rest)
            out[d] = dict(train=rest[:n_tr], val=rest[n_tr:n_tr + n_va], test=te)
            cap = meta.loc[meta.capacity > 0]
            ctr = cap.loc[cap.car.isin(out[d]["train"]), "capacity"].values
            cte = cap.loc[cap.car.isin(te), "capacity"].values
            print(f"[extrap split] vehicles train/val/test = {n_tr}/{n_va}/{n_te} | mean capacity train {ctr.mean():.2f} Ah, test {cte.mean():.2f} Ah | "
                  f"share of test snippets below the 5th percentile of the training capacity: {100 * float(np.mean(cte < np.quantile(ctr, 0.05))):.1f} %", flush=True)
            continue
        out[d] = dict(train=ids[:n_tr], val=ids[n_tr:n_tr + n_va], test=ids[n_tr + n_va:])
    return out


def _agg(P, y, qv, seg, mask=None):
    """RMSE / MAE / MAPE in SOH %, RMSE in Ah, segment-level RMSE (predictions of one charging segment averaged)."""
    if mask is not None:
        P, y, qv, seg = P[mask], y[mask], qv[mask], seg[mask]
    e = P - y
    sm = pd.Series(e).groupby(seg).mean().values
    return {"rmse_%": 100 * float(np.sqrt(np.mean(e ** 2))), "mae_%": 100 * float(np.mean(np.abs(e))),
            "mape_%": 100 * float(np.mean(np.abs(e) / y)), "rmse_Ah": float(np.sqrt(np.mean((e * qv) ** 2))),
            "seg_rmse_%": 100 * float(np.sqrt(np.mean(sm ** 2)))}


def run_full(Xs, metas, lab, use_mileage=False, seeds=(42,), epochs=20, bs=512, patience=5, n_pre=300000, ssl_epochs=3, lab_epochs=6,
             models=("LSTM", "CNN", "Transformer", "Proposed method scratch", "Proposed method + SSL", "Proposed method (no rho)", "Proposed method + lab pretrain"),
             drop_anomaly=False, stride=1):
    """
    ALL data.  Xs / metas: {1: ..., 2: ..., 3: ...} (field data manufacturers).  One joint model per architecture, vehicle-disjoint
    70/15/15 split stratified by manufacturer, SOH = Q / Q_ref,d (Q_ref,d = 95th percentile of the training labels of manufacturer d),
    every domain standardised with its own training statistics, ALL labeled snippets of the training vehicles for fine-tuning and
    ALL snippets of the non-validation / non-test vehicles (also unlabeled vehicles) for the self-supervised pre-training.
    TRANSFER-LEARNING variants (what does the laboratory give?):
      Proposed method scratch        - lab knowledge only through the rho token (healthy-slope reference measured on lab cells)
      Proposed method (no rho)       - the rho token is hidden: NO lab information at all
      Proposed method + lab pretrain - the whole network is first trained on LAB snippets (weights transferred), then fine-tuned on the field
      Proposed method + SSL          - self-supervised pre-training on unlabeled FIELD snippets (not a lab transfer)
    stride > 1 only for quick smoke tests.
    """
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, drop_anomaly=drop_anomaly)
    pack = list(PACK_COLS) + (["mileage"] if use_mileage else [])
    rng = np.random.default_rng(0)
    full = [True] * 7

    # ---- lab -> healthy slope reference (rho) ----
    li = np.sort(rng.choice(len(lab["y"]), size=min(150000, len(lab["y"])), replace=False))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl = lab["y"][li].astype(np.float64)
    okl = in_band(Fl)
    cen, med = healthy_curve(Fl, yl, okl)
    ref_h = lambda v: np.interp(v, cen, med)
    Fl["rho"] = ref_h(Fl.v_mean.values) / Fl.beta_n.values
    for c in ("beta_n", "b1_n", "b2_n", "rho"):
        Fl.loc[~okl, c] = np.nan

    D, pre_pool, tr_list, va_list = {}, [], [], []
    st_list, mu_list, sd_list = [], [], []
    for d in ds_ids:
        meta, X, s_ = metas[d], Xs[d], sp[d]
        q = ref_capacity(meta, s_["train"])

        def prep(rows, stats=None, mu_c=None, sd_c=None):
            F_ = field_features(X, meta, rows, q)
            ib = in_band(F_)
            F_["rho"] = ref_h(F_.v_mean.values) / F_.beta_n.values
            for c in ("beta_n", "b1_n", "b2_n", "rho"):
                F_.loc[~ib, c] = np.nan
            seq = field_channels(X, rows, q)
            if stats is None:
                sub = rng.choice(len(seq), size=min(30000, len(seq)), replace=False)
                mu_c, sd_c = seq[sub].reshape(-1, 7).mean(0), seq[sub].reshape(-1, 7).std(0) + 1e-6
                stats = dict(mu_sh=np.nanmean(F_[SHARED].values, 0), sd_sh=np.nanstd(F_[SHARED].values, 0) + 1e-6,
                             mu_pk=F_[pack].values.mean(0), sd_pk=F_[pack].values.std(0) + 1e-6)
            y = meta.capacity.values[rows] / q
            inp = build_inputs(((seq - mu_c) / sd_c).astype(np.float32), full, F_, F_, y, stats, pack)
            return inp, ib, y, stats, mu_c, sd_c

        rows_tr = rows_of(meta, s_["train"], only_labeled=True)[::stride]
        tr, _, y_tr, stats, mu_c, sd_c = prep(rows_tr)
        rows_va = rows_of(meta, s_["val"], only_labeled=True)[::stride]
        rows_te = rows_of(meta, s_["test"], only_labeled=True)[::stride]
        va = prep(rows_va, stats, mu_c, sd_c)[0]
        te, ib_t, y_t, _, _, _ = prep(rows_te, stats, mu_c, sd_c)
        adapt = np.setdiff1d(meta.car.unique(), np.concatenate([s_["val"], s_["test"]]))
        rows_all = rows_of(meta, adapt)
        rows_pre = np.sort(rng.choice(rows_all, size=min(n_pre // len(ds_ids), len(rows_all)), replace=False))
        pre_pool.append(((field_channels(X, rows_pre, q) - mu_c) / sd_c).astype(np.float32))
        D[d] = dict(q=q, te=_to_t(te), ib=ib_t, y=y_t, qv=np.full(len(y_t), q), ymean=float(y_tr.mean()),
                    seg=segment_keys(meta, rows_te) + d * 10 ** 10, car=meta.car.values[rows_te].astype(np.int64) + d * 10 ** 6)
        tr_list.append(tr); va_list.append(va)
        st_list.append(stats); mu_list.append(mu_c); sd_list.append(sd_c)
        print(f"dataset {d}: Q_ref {q:.2f} Ah | vehicles train/val/test = {len(s_['train'])}/{len(s_['val'])}/{len(s_['test'])} | "
              f"snippets train {len(y_tr)}, val {len(rows_va)}, test {len(rows_te)} | SSL pool {len(pre_pool[-1])}", flush=True)

    cat = lambda L: {k: np.concatenate([x[k] for x in L]) for k in L[0]}
    TR, VA = _to_t(cat(tr_list)), _to_t(cat(va_list))
    del tr_list, va_list
    rho_i = SHARED.index("rho")

    def hide_rho(dct):
        e = dict(dct)
        e["m_sh"], e["f_sh"] = dct["m_sh"].clone(), dct["f_sh"].clone()
        e["m_sh"][:, rho_i] = False
        e["f_sh"][:, rho_i] = 0.0
        return e

    TR_h, VA_h = hide_rho(TR), hide_rho(VA)
    for d in ds_ids:
        D[d]["te_h"] = hide_rho(D[d]["te"])
    sd_field = pretrain(np.concatenate(pre_pool), None, epochs=ssl_epochs, tag="all vehicles") if "Proposed method + SSL" in models else None
    del pre_pool
    lab_sd = None
    if "Proposed method + lab pretrain" in models:
        mu_a, sd_a = np.mean(mu_list, axis=0), np.mean(sd_list, axis=0)
        st_a = {k: np.mean([st[k] for st in st_list], axis=0) for k in st_list[0]}
        lab_in = build_inputs(((Lc - mu_a[:2]) / sd_a[:2]).astype(np.float32), [True, True] + [False] * 5, Fl, None, yl, st_a, pack)
        cell = lab["cell"][li]
        trm, vam = cell % 10 != 0, cell % 10 == 0
        D_l_tr = _to_t({k: v[trm] for k, v in lab_in.items()})
        D_l_va = _to_t({k: v[vam] for k, v in lab_in.items()})
        torch.manual_seed(0)
        lm = PhysicsGuidedTransformer(n_pack=len(pack)).to(dev)
        best = fit_transformer(lm, D_l_tr, D_l_va, [{"params": lm.parameters(), "lr": 1e-3}], epochs=lab_epochs, bs=256, patience=3)
        print(f"lab pre-training of the whole network: lab validation RMSE {100 * best:.2f} % SOH", flush=True)
        lab_sd = copy.deepcopy(lm.state_dict())
        del lm, D_l_tr, D_l_va

    y_all = np.concatenate([D[d]["y"] for d in ds_ids]); q_all = np.concatenate([D[d]["qv"] for d in ds_ids])
    seg_all = np.concatenate([D[d]["seg"] for d in ds_ids]); ib_all = np.concatenate([D[d]["ib"] for d in ds_ids])
    ds_all = np.concatenate([np.full(len(D[d]["y"]), d) for d in ds_ids])
    car_all = np.concatenate([D[d]["car"] for d in ds_ids])
    names = ["mean predictor"] + list(models)
    results = {n: [] for n in names}
    all_preds = {n: [] for n in names}
    for seed in seeds:
        for name in names:
            if name == "mean predictor":
                P = np.concatenate([np.full(len(D[d]["y"]), D[d]["ymean"]) for d in ds_ids])
            else:
                torch.manual_seed(seed)
                t0 = time.time()
                if name in ("LSTM", "CNN", "Transformer"):
                    mdl = SeqBaseline(name, n_sc=len(pack)).to(dev)
                    fit_base(mdl, TR, VA, epochs=epochs, bs=bs, patience=patience, seed=seed)
                    P = np.concatenate([_predict_base(mdl, D[d]["te"]) for d in ds_ids])
                else:
                    mdl = PhysicsGuidedTransformer(n_pack=len(pack)).to(dev)
                    d_tr, d_va, tes = TR, VA, [D[d]["te"] for d in ds_ids]
                    groups = [{"params": mdl.parameters(), "lr": 1e-3}]
                    if name == "Proposed method + SSL":
                        mdl.lstm.load_state_dict(sd_field)
                    elif name == "Proposed method (no rho)":
                        d_tr, d_va, tes = TR_h, VA_h, [D[d]["te_h"] for d in ds_ids]
                    elif name == "Proposed method + lab pretrain":
                        mdl.load_state_dict(lab_sd)
                        new = [mdl.w_pk, mdl.b_pk]
                        old = [p for p in mdl.parameters() if all(p is not z for z in new)]
                        groups = [{"params": old, "lr": 3e-4}, {"params": new, "lr": 2e-3}]
                    fit_transformer(mdl, d_tr, d_va, groups, epochs=epochs, bs=bs, patience=patience, seed=seed)
                    P = np.concatenate([predict_transformer(mdl, t)[0] for t in tes])
                del mdl
                torch.cuda.empty_cache()
                print(f"  seed {seed}: {name} trained and evaluated ({time.time() - t0:.0f}s)", flush=True)
            all_preds[name].append(P)
            r = _agg(P, y_all, q_all, seg_all)
            r["rmse_band"] = _agg(P, y_all, q_all, seg_all, ib_all)["rmse_%"]
            for d in ds_ids:
                r[f"rmse_d{d}"] = _agg(P, y_all, q_all, seg_all, ds_all == d)["rmse_%"]
                r[f"ah_d{d}"] = _agg(P, y_all, q_all, seg_all, ds_all == d)["rmse_Ah"]
            results[name].append(r)

    mean = lambda n, key: float(np.mean([r[key] for r in results[n]]))
    sd_ = lambda n, key: float(np.std([r[key] for r in results[n]]))
    print(f"\nALL DATA, mileage as an input: {use_mileage}, {len(seeds)} seed(s), test = all snippets of the held-out vehicles "
          f"({len(y_all)} snippets), SOH in %")
    print(f"   {'model':20s} {'RMSE %':>8s} {'MAE %':>8s} {'MAPE %':>8s} {'RMSE Ah':>9s} {'segment RMSE %':>15s} {'RMSE % 3.75-4.10V':>19s}")
    for n in names:
        print(f"   {n:20s} {mean(n, 'rmse_%'):8.3f} {mean(n, 'mae_%'):8.3f} {mean(n, 'mape_%'):8.3f} {mean(n, 'rmse_Ah'):9.3f} "
              f"{mean(n, 'seg_rmse_%'):15.3f} {mean(n, 'rmse_band'):19.3f}" + (f"   (+-{sd_(n, 'rmse_%'):.3f})" if len(seeds) > 1 else ""))
    print(f"\n   per manufacturer (RMSE % | RMSE Ah)")
    print(f"   {'model':20s}" + "".join(f"{'dataset ' + str(d):>22s}" for d in ds_ids))
    for n in names:
        print(f"   {n:20s}" + "".join(f"{mean(n, f'rmse_d{d}'):12.3f} | {mean(n, f'ah_d{d}'):6.3f}" for d in ds_ids))
    print(LIT_NOTE, flush=True)
    results["_data"] = dict(y=y_all, q=q_all, car=car_all, ds=ds_all, ib=ib_all, preds=all_preds)
    return results


def vehicle_bootstrap(results, a, b, n_boot=4000, seed=0):
    """
    Vehicle-level bootstrap of the RMSE gain of model b over model a (in %, positive = b better).
    Snippets of one vehicle are strongly correlated, so whole test VEHICLES are resampled (stratified by manufacturer).
    Seeds are averaged at the level of per-vehicle squared errors.
    Returns (mean gain, (2.5 %, 97.5 %) interval, fraction of bootstrap samples in which b is better).
    """
    dat = results["_data"]
    y, car, ds = dat["y"], dat["car"], dat["ds"]
    vid, inv = np.unique(car, return_inverse=True)
    n_v = np.bincount(inv).astype(np.float64)
    veh_ds = np.zeros(len(vid), dtype=int)
    veh_ds[inv] = ds

    def sse(name):
        out = np.zeros(len(vid))
        for P in dat["preds"][name]:
            out += np.bincount(inv, weights=(P - y) ** 2, minlength=len(vid))
        return out / len(dat["preds"][name])

    sa, sb = sse(a), sse(b)
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(veh_ds == d) for d in np.unique(veh_ds)]
    gains = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        ra, rb = np.sqrt(sa[idx].sum() / n_v[idx].sum()), np.sqrt(sb[idx].sum() / n_v[idx].sum())
        gains[i] = 100.0 * (ra - rb) / ra
    return float(gains.mean()), tuple(np.percentile(gains, [2.5, 97.5])), float((gains > 0).mean())


def bootstrap_table(results, target="Proposed method scratch", others=("mean predictor", "LSTM", "CNN", "Transformer")):
    print(f"RMSE gain of {target} over each model, vehicle-level bootstrap (test vehicles resampled, stratified by manufacturer)")
    print(f"   {'compared with':16s} {'mean gain %':>12s} {'95 % interval':>20s} {'P(gain > 0)':>12s}")
    for o in others:
        if o in results["_data"]["preds"] and target in results["_data"]["preds"]:
            m, ci, p = vehicle_bootstrap(results, o, target)
            print(f"   {o:16s} {m:12.1f} {f'[{ci[0]:+.1f}, {ci[1]:+.1f}]':>20s} {100 * p:11.0f}%")


# ================= transfer_chem.py =================
"""
transfer_chem.py  --  multi-source, heterogeneous lab-to-field transfer learning with chemistry awareness
=========================================================================================================
Source = laboratory cells of SEVERAL chemistries (TJU: NCA, NCM, NCM+NCA; single 18650 cells, only V and I, one cell).
Target = real EV packs of ONE chemistry (field data: NCM; 7 variables + pack signals).

Two ways in which the lab can help, both tested for several SOURCE SETS:
  "rho only"          : the lab only provides the healthy-slope reference curve (rho token) of the chosen source set
  "weights + token"   : the whole physics-guided transformer is first trained on the lab snippets of the source set (absent tokens masked, a
                        CHEMISTRY token tells the network which chemistry a snippet comes from; field snippets get the NCM token),
                        then fine-tuned on ALL field data
  "weights, no token" : same without the chemistry token  (shows whether chemistry-awareness avoids negative transfer)
and the reference without any lab information: "no lab (no rho)".

Source sets (default): NCM only | NCA only | all three | without NCM (NCA + NCM+NCA: pure cross-chemistry transfer).
Everything is evaluated on ALL test snippets of the held-out vehicles (all three manufacturers, 70/15/15 vehicle split) with the same
metrics as run_full(); gains over "no lab" come with vehicle-level bootstrap intervals.

Needs the clean bundle (transformer_clean.py): load_ev, make_splits_all, rows_of, ref_capacity, field_features, field_channels, lab_channels,
slope_feats, in_band, healthy_curve, build_inputs, PhysicsGuidedTransformer, fit_transformer, predict_transformer, _to_t, _agg, vehicle_bootstrap, SHARED, PACK_COLS.
Usage:   res = run_transfer(Xs, metas, lab)
"""
import sys

CHEM_ID = {"NCA": 0, "NCM": 1, "NCM+NCA": 2}
CHEM_FIELD = 1                                            # the field packs are NCM
DEFAULT_SETS = {"NCM only": [1], "NCA only": [0], "all three": [0, 1, 2], "without NCM": [0, 2]}


class ChemistryTransformer(PhysicsGuidedTransformer):
    """physics-guided transformer with one extra CHEMISTRY token."""

    def __init__(self, n_chem=4, **kw):
        super().__init__(**kw)
        self.use_chem = True
        self.chem_emb = nn.Embedding(n_chem, self.cls.shape[-1])

    def forward(self, seq, f_sh, f_pk, ch, m_sh, m_pk, chem=None):
        B, T, C = seq.shape
        out = self.lstm(seq.permute(0, 2, 1).reshape(B * C, T).unsqueeze(-1))[0]
        ch_tok = self.ch_proj(out.mean(1)).view(B, C, -1) + self.ch_emb
        toks = [self.cls.expand(B, -1, -1), ch_tok, f_sh.unsqueeze(-1) * self.w_sh + self.b_sh,
                f_pk.unsqueeze(-1) * self.w_pk + self.b_pk]
        pres = [torch.ones(B, 1, dtype=torch.bool, device=seq.device), ch, m_sh, m_pk]
        if chem is not None:
            toks.append(self.chem_emb(chem).unsqueeze(1))
            pres.append(torch.ones(B, 1, dtype=torch.bool, device=seq.device))
        h = self.enc(torch.cat(toks, 1), src_key_padding_mask=~torch.cat(pres, 1))
        o = self.head(h[:, 0])
        return o[:, 0], o[:, 1].clamp(-6.0, 3.0)


def _fwd(m, d, idx):                                       # redefined: passes the chemistry id to chemistry-aware models only
    m_sh, m_pk, ch = d["m_sh"][idx], d["m_pk"][idx], d["ch"][idx]
    if not ABL["phys"]:
        m_sh = torch.zeros_like(m_sh)                              # ablation switches (all True = full model), see ABL
    elif not ABL["rho"]:
        m_sh = m_sh.clone(); m_sh[:, SHARED.index("rho")] = False
    if not ABL["pack"]:
        m_pk = torch.zeros_like(m_pk)
    if not ABL["chan"]:
        ch = torch.zeros_like(ch)
    if getattr(m, "use_chem", False) and "chem" in d:
        return m(d["seq"][idx], d["f_sh"][idx], d["f_pk"][idx], ch, m_sh, m_pk, d["chem"][idx])
    return m(d["seq"][idx], d["f_sh"][idx], d["f_pk"][idx], ch, m_sh, m_pk)


# ----------------------------------------------------------------------------------------------
# field data, built once (heavy part) and turned into tensors for every source set (rho differs)
# ----------------------------------------------------------------------------------------------
def prep_field_cache(Xs, metas, sp, stride, rng):
    C = {}
    for d in sorted(Xs):
        meta, X, s_ = metas[d], Xs[d], sp[d]
        q = ref_capacity(meta, s_["train"])
        rows = {k: rows_of(meta, s_[n], only_labeled=True)[::stride] for k, n in (("tr", "train"), ("va", "val"), ("te", "test"))}
        F_ = {k: field_features(X, meta, r, q) for k, r in rows.items()}
        ib = {k: in_band(F_[k]) for k in rows}
        seq = {k: field_channels(X, r, q) for k, r in rows.items()}
        sub = rng.choice(len(seq["tr"]), size=min(30000, len(seq["tr"])), replace=False)
        mu_c, sd_c = seq["tr"][sub].reshape(-1, 7).mean(0), seq["tr"][sub].reshape(-1, 7).std(0) + 1e-6
        seq = {k: ((v - mu_c) / sd_c).astype(np.float32) for k, v in seq.items()}
        y = {k: meta.capacity.values[r] / q for k, r in rows.items()}
        C[d] = dict(q=q, F=F_, ib=ib, seq=seq, y=y, mu_c=mu_c, sd_c=sd_c, ymean=float(y["tr"].mean()),
                    car_tr=meta.car.values[rows["tr"]].astype(np.int64) + d * 10 ** 6,
                    car_va=meta.car.values[rows["va"]].astype(np.int64) + d * 10 ** 6,
                    seg=segment_keys(meta, rows["te"]) + d * 10 ** 10, car=meta.car.values[rows["te"]].astype(np.int64) + d * 10 ** 6)
        print(f"dataset {d}: Q_ref {q:.2f} Ah | vehicles train/val/test = {len(s_['train'])}/{len(s_['val'])}/{len(s_['test'])} | "
              f"snippets train {len(y['tr'])}, val {len(y['va'])}, test {len(y['te'])}", flush=True)
    return C


def field_tensors(C, ref_fn, pack):
    """Tokens for all manufacturers with the rho of one source set. Returns (TR, VA, test tensors per dataset, per-dataset stats)."""
    full, TRl, VAl, tes, sts = [True] * 7, [], [], {}, []
    for d in sorted(C):
        c = C[d]
        Fs = {}
        for k in ("tr", "va", "te"):
            F_ = c["F"][k].copy()
            F_["rho"] = ref_fn(F_.v_mean.values) / F_.beta_n.values
            for col in ("beta_n", "b1_n", "b2_n", "rho"):
                F_.loc[~c["ib"][k], col] = np.nan
            Fs[k] = F_
        stats = dict(mu_sh=np.nanmean(Fs["tr"][SHARED].values, 0), sd_sh=np.nanstd(Fs["tr"][SHARED].values, 0) + 1e-6,
                     mu_pk=Fs["tr"][pack].values.mean(0), sd_pk=Fs["tr"][pack].values.std(0) + 1e-6)
        inp = {k: build_inputs(c["seq"][k], full, Fs[k], Fs[k], c["y"][k], stats, pack) for k in Fs}
        for k in inp:
            inp[k]["chem"] = np.full(len(c["y"][k]), CHEM_FIELD, np.int64)
        TRl.append(inp["tr"]); VAl.append(inp["va"]); tes[d] = _to_t(inp["te"]); sts.append(stats)
    cat = lambda L: {k: np.concatenate([x[k] for x in L]) for k in L[0]}
    return _to_t(cat(TRl)), _to_t(cat(VAl)), tes, sts


def hide_rho_t(d):
    e = dict(d)
    e["m_sh"], e["f_sh"] = d["m_sh"].clone(), d["f_sh"].clone()
    e["m_sh"][:, SHARED.index("rho")] = False
    e["f_sh"][:, SHARED.index("rho")] = 0.0
    return e


def pretrain_lab(lab_in, cell, token, epochs, n_pack, seed=0):
    trm, vam = cell % 10 != 0, cell % 10 == 0
    tr = _to_t({k: v[trm] for k, v in lab_in.items()})
    va = _to_t({k: v[vam] for k, v in lab_in.items()})
    torch.manual_seed(seed)
    m = (ChemistryTransformer(n_chem=4, n_pack=n_pack) if token else PhysicsGuidedTransformer(n_pack=n_pack)).to(dev)
    best = fit_transformer(m, tr, va, [{"params": m.parameters(), "lr": 1e-3}], epochs=epochs, bs=256, patience=3)
    return copy.deepcopy(m.state_dict()), best


def finetune_field(TR, VA, tes, kind, sd, n_pack, seed, epochs, bs, patience):
    torch.manual_seed(seed)
    m = (ChemistryTransformer(n_chem=4, n_pack=n_pack) if kind == "token" else PhysicsGuidedTransformer(n_pack=n_pack)).to(dev)
    if sd is not None:
        m.load_state_dict(sd)
        new = [m.w_pk, m.b_pk]
        old = [p for p in m.parameters() if all(p is not z for z in new)]
        groups = [{"params": old, "lr": 3e-4}, {"params": new, "lr": 2e-3}]
    else:
        groups = [{"params": m.parameters(), "lr": 1e-3}]
    fit_transformer(m, TR, VA, groups, epochs=epochs, bs=bs, patience=patience, seed=seed)
    P = np.concatenate([predict_transformer(m, t)[0] for t in tes])
    del m
    torch.cuda.empty_cache()
    return P


def run_transfer(Xs, metas, lab, sets=None, no_token_sets=("all three",), use_mileage=False, seeds=(42,), epochs=20, bs=512,
                 patience=5, lab_epochs=6, n_lab=100000, stride=1, drop_anomaly=False):
    sets = sets or DEFAULT_SETS
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, drop_anomaly=drop_anomaly)
    pack = list(PACK_COLS) + (["mileage"] if use_mileage else [])
    n_pack = len(pack)
    rng = np.random.default_rng(0)
    C = prep_field_cache(Xs, metas, sp, stride, rng)

    # ---- lab snippets of all chemistries (V, I only), made field-like ----
    li = np.sort(rng.choice(len(lab["y"]), size=min(n_lab, len(lab["y"])), replace=False))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl, dom, cell = lab["y"][li].astype(np.float64), lab["domain"][li], lab["cell"][li]
    okl = in_band(Fl)
    mu_a = np.mean([C[d]["mu_c"] for d in ds_ids], axis=0)[:2]
    sd_a = np.mean([C[d]["sd_c"] for d in ds_ids], axis=0)[:2]

    y_all = np.concatenate([C[d]["y"]["te"] for d in ds_ids]); q_all = np.concatenate([np.full(len(C[d]["y"]["te"]), C[d]["q"]) for d in ds_ids])
    seg_all = np.concatenate([C[d]["seg"] for d in ds_ids]); car_all = np.concatenate([C[d]["car"] for d in ds_ids])
    ib_all = np.concatenate([C[d]["ib"]["te"] for d in ds_ids]); ds_all = np.concatenate([np.full(len(C[d]["y"]["te"]), d) for d in ds_ids])
    preds, first = {}, True

    for sname, S in sets.items():
        sel = np.isin(dom, S)
        FlS, yS = Fl[sel].reset_index(drop=True), yl[sel]
        cen, med = healthy_curve(FlS, yS, okl[sel])
        ref_S = lambda v, cen=cen, med=med: np.interp(v, cen, med)
        FlS["rho"] = ref_S(FlS.v_mean.values) / FlS.beta_n.values
        for col in ("beta_n", "b1_n", "b2_n", "rho"):
            FlS.loc[~okl[sel], col] = np.nan
        print(f"\nsource set '{sname}': {sel.sum()} lab snippets ({len(np.unique(cell[sel]))} cells), healthy slope curve {np.round(med, 3).tolist()}", flush=True)

        TR, VA, tes_d, sts = field_tensors(C, ref_S, pack)
        tes = [tes_d[d] for d in ds_ids]
        st_a = {k: np.mean([st[k] for st in sts], axis=0) for k in sts[0]}
        lab_in = build_inputs(((Lc[sel] - mu_a) / sd_a).astype(np.float32), [True, True] + [False] * 5, FlS, None, yS, st_a, pack)
        lab_in["chem"] = dom[sel].astype(np.int64)
        sd_tok, b1 = pretrain_lab(lab_in, cell[sel], True, lab_epochs, n_pack)
        print(f"   lab pre-training with chemistry token: lab validation RMSE {100 * b1:.2f} % SOH", flush=True)
        sd_no = None
        if sname in no_token_sets:
            sd_no, b2 = pretrain_lab(lab_in, cell[sel], False, lab_epochs, n_pack)
            print(f"   lab pre-training without token:        lab validation RMSE {100 * b2:.2f} % SOH", flush=True)

        for seed in seeds:
            t0 = time.time()
            if first:                                                       # reference without any lab information
                preds.setdefault("no lab (no rho)", []).append(
                    finetune_field(hide_rho_t(TR), hide_rho_t(VA), [hide_rho_t(t) for t in tes], "plain", None, n_pack, seed, epochs, bs, patience))
            preds.setdefault(f"{sname}: rho only", []).append(finetune_field(TR, VA, tes, "plain", None, n_pack, seed, epochs, bs, patience))
            preds.setdefault(f"{sname}: weights + token", []).append(finetune_field(TR, VA, tes, "token", sd_tok, n_pack, seed, epochs, bs, patience))
            if sd_no is not None:
                preds.setdefault(f"{sname}: weights, no token", []).append(finetune_field(TR, VA, tes, "plain", sd_no, n_pack, seed, epochs, bs, patience))
            print(f"   seed {seed}: fine-tuned on all field data ({time.time() - t0:.0f}s)", flush=True)
        first = False
        del TR, VA, tes_d, tes, lab_in
        torch.cuda.empty_cache()

    names = list(preds)
    results = {n: [] for n in names}
    for n in names:
        for P in preds[n]:
            r = _agg(P, y_all, q_all, seg_all)
            r["rmse_band"] = _agg(P, y_all, q_all, seg_all, ib_all)["rmse_%"]
            for d in ds_ids:
                r[f"rmse_d{d}"] = _agg(P, y_all, q_all, seg_all, ds_all == d)["rmse_%"]
            results[n].append(r)
    mean = lambda n, key: float(np.mean([r[key] for r in results[n]]))
    print(f"\nMULTI-SOURCE LAB-TO-FIELD TRANSFER, ALL field data, mileage as an input: {use_mileage}, {len(seeds)} seed(s), "
          f"{len(y_all)} test snippets, SOH in %")
    print(f"   {'model':30s} {'RMSE %':>8s} {'MAE %':>8s} {'MAPE %':>8s} {'segment RMSE %':>15s} {'RMSE % 3.75-4.10V':>19s}" +
          "".join(f"{'D' + str(d) + ' RMSE %':>11s}" for d in ds_ids))
    for n in names:
        print(f"   {n:30s} {mean(n, 'rmse_%'):8.3f} {mean(n, 'mae_%'):8.3f} {mean(n, 'mape_%'):8.3f} {mean(n, 'seg_rmse_%'):15.3f} "
              f"{mean(n, 'rmse_band'):19.3f}" + "".join(f"{mean(n, f'rmse_d{d}'):11.3f}" for d in ds_ids))
    results["_data"] = dict(y=y_all, q=q_all, car=car_all, ds=ds_all, ib=ib_all, preds=preds)
    print("\nRMSE gain over 'no lab (no rho)', vehicle-level bootstrap (positive = lab helps)")
    print(f"   {'model':30s} {'mean gain %':>12s} {'95 % interval':>20s} {'P(gain > 0)':>12s}")
    for n in names:
        if n != "no lab (no rho)":
            m, ci, p = vehicle_bootstrap(results, "no lab (no rho)", n)
            print(f"   {n:30s} {m:12.1f} {f'[{ci[0]:+.1f}, {ci[1]:+.1f}]':>20s} {100 * p:11.0f}%")
    return results



# ----------------------------------------------------------------------------------------------
# LABEL-SCARCE transfer: only a fraction of the labeled TRAINING vehicles (and of the validation vehicles) is used
# ----------------------------------------------------------------------------------------------
def pick_mask(car_rows, ds_rows, frac, seed, ds_ids):
    """Boolean mask over the concatenated rows: per manufacturer a random fraction (at least one vehicle) of the vehicles."""
    m = np.zeros(len(car_rows), bool)
    for d in ds_ids:
        in_d = ds_rows == d
        cars = np.unique(car_rows[in_d])
        k = max(1, int(round(frac * len(cars))))
        chosen = np.random.default_rng(seed * 1000 + d).choice(cars, size=k, replace=False)
        m |= in_d & np.isin(car_rows, chosen)
    return m


def _sub(dct, mask):
    mt = torch.as_tensor(mask, device=dev)
    return {k: v[mt] for k, v in dct.items()}


def run_transfer_budget(Xs, metas, lab, fracs=(0.05, 0.10, 0.20), n_subsets=5, sets=None, no_token_sets=("all three",),
                        use_mileage=False, seed=42, epochs=20, bs=128, patience=5, lab_epochs=6, n_lab=100000, stride=1,
                        drop_anomaly=False):
    """
    Same variants as run_transfer(), but the field model sees only a FRACTION of the labeled vehicles (per manufacturer, at least
    one; the validation vehicles are reduced in the same way), drawn at random n_subsets times.  Test = ALL snippets of ALL held-out
    vehicles, always.  This is the realistic situation for a new vehicle model: few labeled vehicles, plenty of lab data.
    """
    sets = sets or DEFAULT_SETS
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, drop_anomaly=drop_anomaly)
    pack = list(PACK_COLS) + (["mileage"] if use_mileage else [])
    n_pack = len(pack)
    rng = np.random.default_rng(0)
    C = prep_field_cache(Xs, metas, sp, stride, rng)

    li = np.sort(rng.choice(len(lab["y"]), size=min(n_lab, len(lab["y"])), replace=False))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl, dom, cell = lab["y"][li].astype(np.float64), lab["domain"][li], lab["cell"][li]
    okl = in_band(Fl)
    mu_a = np.mean([C[d]["mu_c"] for d in ds_ids], axis=0)[:2]
    sd_a = np.mean([C[d]["sd_c"] for d in ds_ids], axis=0)[:2]

    car_tr = np.concatenate([C[d]["car_tr"] for d in ds_ids]); ds_tr = np.concatenate([np.full(len(C[d]["car_tr"]), d) for d in ds_ids])
    car_va = np.concatenate([C[d]["car_va"] for d in ds_ids]); ds_va = np.concatenate([np.full(len(C[d]["car_va"]), d) for d in ds_ids])
    y_all = np.concatenate([C[d]["y"]["te"] for d in ds_ids]); q_all = np.concatenate([np.full(len(C[d]["y"]["te"]), C[d]["q"]) for d in ds_ids])
    seg_all = np.concatenate([C[d]["seg"] for d in ds_ids]); car_all = np.concatenate([C[d]["car"] for d in ds_ids])
    ib_all = np.concatenate([C[d]["ib"]["te"] for d in ds_ids]); ds_all = np.concatenate([np.full(len(C[d]["y"]["te"]), d) for d in ds_ids])
    preds = {f: {} for f in fracs}
    first = True

    for sname, S in sets.items():
        sel = np.isin(dom, S)
        FlS, yS = Fl[sel].reset_index(drop=True), yl[sel]
        cen, med = healthy_curve(FlS, yS, okl[sel])
        ref_S = lambda v, cen=cen, med=med: np.interp(v, cen, med)
        FlS["rho"] = ref_S(FlS.v_mean.values) / FlS.beta_n.values
        for col in ("beta_n", "b1_n", "b2_n", "rho"):
            FlS.loc[~okl[sel], col] = np.nan
        print(f"\nsource set '{sname}': {sel.sum()} lab snippets ({len(np.unique(cell[sel]))} cells)", flush=True)

        TR, VA, tes_d, sts = field_tensors(C, ref_S, pack)
        tes = [tes_d[d] for d in ds_ids]
        st_a = {k: np.mean([st[k] for st in sts], axis=0) for k in sts[0]}
        lab_in = build_inputs(((Lc[sel] - mu_a) / sd_a).astype(np.float32), [True, True] + [False] * 5, FlS, None, yS, st_a, pack)
        lab_in["chem"] = dom[sel].astype(np.int64)
        sd_tok, b1 = pretrain_lab(lab_in, cell[sel], True, lab_epochs, n_pack)
        sd_no = pretrain_lab(lab_in, cell[sel], False, lab_epochs, n_pack)[0] if sname in no_token_sets else None
        print(f"   lab pre-training done (lab validation RMSE {100 * b1:.2f} % SOH with token)", flush=True)

        for f in fracs:
            t0 = time.time()
            for sub in range(n_subsets):
                mtr = pick_mask(car_tr, ds_tr, f, sub, ds_ids)
                mva = pick_mask(car_va, ds_va, f, sub + 100, ds_ids)
                TRs, VAs = _sub(TR, mtr), _sub(VA, mva)
                sd_seed = seed + sub
                if first:
                    preds[f].setdefault("no lab (no rho)", []).append(
                        finetune_field(hide_rho_t(TRs), hide_rho_t(VAs), [hide_rho_t(t) for t in tes], "plain", None, n_pack, sd_seed, epochs, bs, patience))
                preds[f].setdefault(f"{sname}: rho only", []).append(finetune_field(TRs, VAs, tes, "plain", None, n_pack, sd_seed, epochs, bs, patience))
                preds[f].setdefault(f"{sname}: weights + token", []).append(finetune_field(TRs, VAs, tes, "token", sd_tok, n_pack, sd_seed, epochs, bs, patience))
                if sd_no is not None:
                    preds[f].setdefault(f"{sname}: weights, no token", []).append(finetune_field(TRs, VAs, tes, "plain", sd_no, n_pack, sd_seed, epochs, bs, patience))
                del TRs, VAs
            print(f"   {int(100 * f)} % of the labeled vehicles: {n_subsets} random subsets done ({time.time() - t0:.0f}s)", flush=True)
        first = False
        del TR, VA, tes_d, tes, lab_in
        torch.cuda.empty_cache()

    results = {}
    for f in fracs:
        names = list(preds[f])
        res_f = {n: [] for n in names}
        for n in names:
            for P in preds[f][n]:
                r = _agg(P, y_all, q_all, seg_all)
                r["rmse_band"] = _agg(P, y_all, q_all, seg_all, ib_all)["rmse_%"]
                for d in ds_ids:
                    r[f"rmse_d{d}"] = _agg(P, y_all, q_all, seg_all, ds_all == d)["rmse_%"]
                res_f[n].append(r)
        res_f["_data"] = dict(y=y_all, q=q_all, car=car_all, ds=ds_all, ib=ib_all, preds=preds[f])
        results[f] = res_f
        n_veh = {d: max(1, int(round(f * len(sp[d]["train"])))) for d in ds_ids}
        mean = lambda n, key: float(np.mean([r[key] for r in res_f[n]]))
        print(f"\n=== {int(100 * f)} % of the labeled vehicles (vehicles per manufacturer: {n_veh}), {n_subsets} random subsets, "
              f"{len(y_all)} test snippets, SOH in % ===")
        print(f"   {'model':30s} {'RMSE %':>8s} {'MAE %':>8s} {'segment RMSE %':>15s} {'RMSE % 3.75-4.10V':>19s}" +
              "".join(f"{'D' + str(d) + ' RMSE %':>11s}" for d in ds_ids))
        for n in names:
            print(f"   {n:30s} {mean(n, 'rmse_%'):8.3f} {mean(n, 'mae_%'):8.3f} {mean(n, 'seg_rmse_%'):15.3f} {mean(n, 'rmse_band'):19.3f}" +
                  "".join(f"{mean(n, f'rmse_d{d}'):11.3f}" for d in ds_ids))
        print(f"   RMSE gain over 'no lab (no rho)', vehicle-level bootstrap (positive = lab helps)")
        print(f"   {'model':30s} {'mean gain %':>12s} {'95 % interval':>20s} {'P(gain > 0)':>12s}")
        for n in names:
            if n != "no lab (no rho)":
                m, ci, p = vehicle_bootstrap(res_f, "no lab (no rho)", n)
                print(f"   {n:30s} {m:12.1f} {f'[{ci[0]:+.1f}, {ci[1]:+.1f}]':>20s} {100 * p:11.0f}%")
        sys.stdout.flush()
    return results


# ================= history_net.py =================
"""
history_net.py  --  physics-guided transformer + vehicle-history model, ALL data, NO mileage
=========================================================================
Stage 1  snippet model: physics-guided transformer (physics tokens + lab healthy-slope reference rho, all three lab chemistries), trained on ALL labeled
         snippets of the training vehicles of all three manufacturers, an ensemble of n_seeds seeds.   Input: ONE charging snippet.
Stage 2  history model: a tiny GRU that reads the SEQUENCE of per-segment predictions of ONE vehicle (in the order of its charging
         segments) together with a few summary statistics (spread of the predictions, number of snippets, share of snippets inside the
         3.75-4.10 V band, temperature, current, SOC) and corrects each segment estimate.  It is trained on the VALIDATION vehicles
         only (their snippet predictions come from a model that never saw them, so there is no leakage; vehicle-level 4-fold CV with
         early stopping, the folds are averaged), and evaluated on the held-out TEST vehicles.
         The model sees the earlier charging records of the same vehicle (causal variant) or all of them (retrospective variant),
         but NEVER the mileage and NEVER a label of a test vehicle.
This is a different setting from the single-snippet "cold-start" setting: it needs the charging history of the vehicle.
Compared inside one table: snippet ensemble | mean of one segment | causal rolling mean | retrospective median | learned GRU (causal)
| learned GRU (retrospective).    Vehicle-level bias share of the error is printed for every row.

Needs the bundle (chem_transfer_all.py): prep_field_cache, field_tensors, finetune_field, hide_rho_t, _agg, make_splits_all, rows_of,
segment_keys, lab_channels, slope_feats, in_band, healthy_curve, PACK_COLS.         Usage:   res = run_history(Xs, metas, lab)
"""
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------------------------
# numpy helpers (tested without torch)
# ----------------------------------------------------------------------------------------------
def seg_table(P, y, seg, car, ib, t_max, i_mean, soc):
    """One row per charging segment (sorted by dataset, vehicle, charge segment = chronological order inside a vehicle)."""
    codes, inv = np.unique(seg, return_inverse=True)
    n = np.bincount(inv).astype(float)
    mean = lambda a: np.bincount(inv, weights=np.asarray(a, float)) / n
    pm = mean(P)
    ps = np.sqrt(np.maximum(mean(P ** 2) - pm ** 2, 0.0))
    car_seg = np.zeros(len(codes), np.int64); car_seg[inv] = car
    feats = np.stack([(pm - 0.90) / 0.08, ps / 0.02, np.log(n), mean(ib.astype(float)), mean(t_max), mean(i_mean), mean(soc)], 1)
    return dict(inv=inv, n=n, y=mean(y), pm=pm, car=car_seg, feats=feats)


def vehicle_slices(car_seg):
    return [np.flatnonzero(car_seg == c) for c in np.unique(car_seg)]


def smooth_baselines(pm, car_seg, W=10):
    """Two simple, label-free smoothers of the per-segment predictions (no learning)."""
    causal, retro = np.empty_like(pm), np.empty_like(pm)
    for idx in vehicle_slices(car_seg):
        s = pd.Series(pm[idx])
        causal[idx] = s.rolling(W, min_periods=1).mean().values
        retro[idx] = s.rolling(W, center=True, min_periods=1).median().values
    return causal, retro


def bias_share(P, y, car):
    """Share of the squared error that is a constant offset of the whole vehicle."""
    vid, inv = np.unique(car, return_inverse=True)
    n_v = np.bincount(inv).astype(float)
    e = P - y
    b = np.bincount(inv, weights=e) / n_v
    return float(np.sum(n_v * b ** 2) / len(y) / np.mean(e ** 2))


def assign_folds(car_seg, ds_seg, K, seed=0):
    """Vehicle -> fold (0..K-1); manufacturers with fewer than K vehicles are always in the training part (fold -1)."""
    rng = np.random.default_rng(seed)
    fold = {}
    for d in np.unique(ds_seg):
        cars = np.unique(car_seg[ds_seg == d])
        if len(cars) < K:
            for c in cars:
                fold[int(c)] = -1
            continue
        for i, c in enumerate(rng.permutation(cars)):
            fold[int(c)] = i % K
    return fold


# ----------------------------------------------------------------------------------------------
# torch part
# ----------------------------------------------------------------------------------------------
class SegGRU(nn.Module):
    """Residual corrector on top of the per-segment prediction (starts as the identity)."""

    def __init__(self, d_in, hid=16, bi=False):
        super().__init__()
        self.gru = nn.GRU(d_in, hid, batch_first=True, bidirectional=bi)
        self.head = nn.Linear(hid * (2 if bi else 1), 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward(self, x):                                         # x: (1, T, d_in); channel 0 = standardised segment prediction
        out, _ = self.gru(x)
        return x[:, :, 0] * 0.08 + 0.90 + 0.08 * self.head(out).squeeze(-1)


def _seq_list(tab, idx_list, std):
    out = []
    for idx in idx_list:
        x = torch.as_tensor(((tab["feats"][idx] - std[0]) / std[1]).astype(np.float32), device=dev)
        x[:, 0] = torch.as_tensor(tab["feats"][idx][:, 0].astype(np.float32), device=dev)          # keep the fixed scale of channel 0
        out.append((x, torch.as_tensor(tab["y"][idx].astype(np.float32), device=dev),
                    torch.as_tensor(tab["n"][idx].astype(np.float32), device=dev)))
    return out


def _wloss(model, seqs):
    tot, ws = 0.0, 0.0
    for x, y, w in seqs:
        p = model(x.unsqueeze(0)).squeeze(0)
        tot = tot + (w * (p - y) ** 2).sum(); ws = ws + w.sum()
    return tot / ws


def fit_hist(train, held, d_in, bi, hid, seed, max_epochs=400, patience=40, lr=5e-3, wd=1e-3):
    torch.manual_seed(seed)
    m = SegGRU(d_in, hid, bi).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    best, best_sd, bad = 1e9, None, 0
    for ep in range(max_epochs):
        m.train(); opt.zero_grad()
        _wloss(m, train).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()
        with torch.no_grad():
            v = float(_wloss(m, held).sqrt())
        if v < best - 1e-6:
            best, best_sd, bad = v, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_sd)
    return m, best


def predict_hist(models, tab, idx_list, std):
    """Average of the fold models for every segment of the given vehicles."""
    out = np.zeros(len(tab["y"]))
    seqs = _seq_list(tab, idx_list, std)
    for idx, (x, _, _) in zip(idx_list, seqs):
        ps = []
        for m in models:
            m.eval()
            with torch.no_grad():
                ps.append(m(x.unsqueeze(0)).squeeze(0).cpu().numpy())
        out[idx] = np.mean(ps, axis=0)
    return out


# ----------------------------------------------------------------------------------------------
# experiment
# ----------------------------------------------------------------------------------------------
def run_history(Xs, metas, lab, n_seeds=3, epochs=20, bs=512, patience=5, n_lab=100000, stride=1, use_rho=True,
                K=4, seed0=42, hid=16, drop_anomaly=False):
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, drop_anomaly=drop_anomaly)
    pack = list(PACK_COLS)                                        # NO mileage
    n_pack = len(pack)
    rng = np.random.default_rng(0)
    C = prep_field_cache(Xs, metas, sp, stride, rng)

    # ---- healthy-slope reference from ALL lab chemistries ----
    li = np.sort(rng.choice(len(lab["y"]), size=min(n_lab, len(lab["y"])), replace=False))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    cen, med = healthy_curve(Fl, lab["y"][li].astype(np.float64), in_band(Fl))
    ref = lambda v: np.interp(v, cen, med)
    TR, VA, tes_d, _ = field_tensors(C, ref, pack)
    tes = [tes_d[d] for d in ds_ids]
    if not use_rho:
        TR, VA, tes = hide_rho_t(TR), hide_rho_t(VA), [hide_rho_t(t) for t in tes]
    n_va = len(VA["y"])

    # ---- stage 1: snippet ensemble ----
    preds = []
    for s in range(n_seeds):
        t0 = time.time()
        P = finetune_field(TR, VA, [VA] + tes, "plain", None, n_pack, seed0 + s, epochs, bs, patience)
        preds.append(P)
        print(f"  snippet model seed {seed0 + s} trained ({time.time() - t0:.0f}s)", flush=True)
    P_va, P_te = np.mean([p[:n_va] for p in preds], 0), np.mean([p[n_va:] for p in preds], 0)
    del TR, VA, tes, tes_d

    # ---- per-row information of the validation and test vehicles ----
    def rows_info(split, name):
        car, seg, dsid, y, ibm, tm, im, soc, qv = ([] for _ in range(9))
        for d in ds_ids:
            meta = metas[d]
            rows = rows_of(meta, sp[d][name], only_labeled=True)[::stride]
            F_ = C[d]["F"][split]
            car.append(meta.car.values[rows].astype(np.int64) + d * 10 ** 6); seg.append(segment_keys(meta, rows) + d * 10 ** 10)
            dsid.append(np.full(len(rows), d)); y.append(C[d]["y"][split]); ibm.append(C[d]["ib"][split])
            tm.append(F_.t_max.values); im.append(F_.i_mean.values); soc.append(F_.soc_mean.values); qv.append(np.full(len(rows), C[d]["q"]))
        return [np.concatenate(a) for a in (car, seg, dsid, y, ibm, tm, im, soc, qv)]

    car_v, seg_v, ds_v, y_v, ib_v, tm_v, im_v, soc_v, q_v = rows_info("va", "val")
    car_t, seg_t, ds_t, y_t, ib_t, tm_t, im_t, soc_t, q_t = rows_info("te", "test")
    assert len(y_v) == n_va and len(y_t) == len(P_te)
    tab_v = seg_table(P_va, y_v, seg_v, car_v, ib_v, tm_v, im_v, soc_v)
    tab_t = seg_table(P_te, y_t, seg_t, car_t, ib_t, tm_t, im_t, soc_t)
    std = (tab_v["feats"].mean(0), tab_v["feats"].std(0) + 1e-6)
    veh_v, veh_t = vehicle_slices(tab_v["car"]), vehicle_slices(tab_t["car"])
    ds_seg_v = np.zeros(len(tab_v["y"]), int); ds_seg_v[tab_v["inv"]] = ds_v
    fold_of = assign_folds(tab_v["car"], ds_seg_v, K)
    print(f"history model: {len(veh_v)} validation vehicles ({len(tab_v['y'])} segments) for training, "
          f"{len(veh_t)} test vehicles ({len(tab_t['y'])} segments)", flush=True)

    # ---- stage 2: learned history model, vehicle-level K-fold on the validation vehicles ----
    learned = {}
    for bi, name in ((False, "learned GRU (causal)"), (True, "learned GRU (retrospective)")):
        models, held_rmse, base_rmse = [], [], []
        for k in range(K):
            tr_idx = [idx for idx in veh_v if fold_of[int(tab_v["car"][idx[0]])] != k]
            ho_idx = [idx for idx in veh_v if fold_of[int(tab_v["car"][idx[0]])] == k]
            m, best = fit_hist(_seq_list(tab_v, tr_idx, std), _seq_list(tab_v, ho_idx, std), tab_v["feats"].shape[1], bi, hid, seed0 + k)
            models.append(m); held_rmse.append(100 * best)
            w = np.concatenate([tab_v["n"][i] for i in ho_idx]); e = np.concatenate([tab_v["pm"][i] - tab_v["y"][i] for i in ho_idx])
            base_rmse.append(100 * float(np.sqrt(np.sum(w * e ** 2) / np.sum(w))))
        print(f"  {name}: held-out validation vehicles (also used for early stopping) RMSE {np.mean(held_rmse):.3f} % "
              f"vs {np.mean(base_rmse):.3f} % before the history model", flush=True)
        learned[name] = predict_hist(models, tab_t, veh_t, std)

    # ---- evaluation on the held-out test vehicles (every snippet gets the estimate of its segment) ----
    inv = tab_t["inv"]
    causal, retro = smooth_baselines(tab_t["pm"], tab_t["car"], W=10)
    variants = {"snippet ensemble (single snippet)": P_te, "mean of one charging segment": tab_t["pm"][inv],
                "causal rolling mean (10 segments)": causal[inv], "retrospective median (10 segments)": retro[inv]}
    for k_, v_ in learned.items():
        variants[k_] = v_[inv]
    results = {}
    print(f"\nALL DATA, NO mileage, {len(y_t)} test snippets of {len(veh_t)} held-out vehicles, SOH in %")
    print(f"   {'':36s} {'RMSE %':>8s} {'MAE %':>8s} {'MAPE %':>8s} {'RMSE Ah':>9s}" + "".join(f"{'D' + str(d) + ' RMSE %':>11s}" for d in ds_ids) +
          f" {'vehicle-bias share':>19s}")
    for name, P in variants.items():
        r = _agg(P, y_t, q_t, seg_t)
        per_d = [100 * float(np.sqrt(np.mean((P[ds_t == d] - y_t[ds_t == d]) ** 2))) for d in ds_ids]
        r["bias_share"] = bias_share(P, y_t, car_t)
        results[name] = dict(r, per_dataset=per_d)
        print(f"   {name:36s} {r['rmse_%']:8.3f} {r['mae_%']:8.3f} {r['mape_%']:8.3f} {r['rmse_Ah']:9.3f}" + "".join(f"{x:11.3f}" for x in per_d) +
              f" {100 * r['bias_share']:18.0f}%", flush=True)
    results["_data"] = dict(y=y_t, q=q_t, car=car_t, ds=ds_t, seg=seg_t, preds={k_: [v_] for k_, v_ in variants.items()})
    print("\ncausal = only earlier charges of the same vehicle;  retrospective = also later charges (after-the-fact fleet analysis).")
    print("Neither variant sees the mileage or any label of a test vehicle.")
    return results


# ================= final_experiment.py =================
"""
final_experiment.py  --  the whole objective in ONE function
=============================================================
Task      : pack SOH from ONE charging snippet (21 min), NO mileage (main setting).
Source    : TJU laboratory cells, all three chemistries (NCA, NCM, NCM+NCA), single cells, only V and I.
Target    : field data, all three manufacturers (NCM packs), ALL labeled snippets, vehicle-disjoint 70/15/15 split.
Transfer  : cell -> pack, lab -> field, several chemistries -> one chemistry.  Two forms:
              * reference transfer : rho = healthy lab slope curve / snippet slope  (physics-guided transformer only, a physics token)
              * weight transfer    : the network is first trained on the lab snippets (absent tokens masked in physics-guided transformer; zero-filled
                                     missing channels for LSTM / CNN / Transformer), then fine-tuned on the field.
Models    : LSTM, CNN, Transformer (each: scratch and + lab weights)   |   physics-guided transformer (no lab | rho | rho + lab weights)
Budgets   : fractions of the labeled TRAINING vehicles (per manufacturer, at least one vehicle; validation vehicles are reduced the
            same way); 1.0 = all labeled vehicles.  Test = ALL snippets of ALL held-out vehicles, always.
Metrics   : RMSE / MAE / MAPE in SOH %, RMSE in Ah, session-level RMSE (predictions of one charging segment averaged), RMSE per
            manufacturer, and vehicle-level bootstrap intervals (test vehicles are resampled) for every gain that is printed.

Needs the bundle (final_all.py).  Usage:   res = run_final(Xs, metas, lab)
"""
import numpy as np


def run_final(Xs, metas, lab, fracs=(0.05, 0.10, 0.20, 1.0), n_subsets=3, seed0=42, epochs=20, bs=512, patience=5,
              lab_epochs=6, n_lab=100000, stride=1, use_mileage=False, drop_anomaly=False,
              families=("LSTM", "CNN", "Transformer"), full_seeds=1):
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, drop_anomaly=drop_anomaly)
    pack = list(PACK_COLS) + (["mileage"] if use_mileage else [])
    n_pack = len(pack)
    rng = np.random.default_rng(0)
    C = prep_field_cache(Xs, metas, sp, stride, rng)

    # ---- laboratory side: all three chemistries, healthy reference rho, lab tensors ----
    li = np.sort(rng.choice(len(lab["y"]), size=min(n_lab, len(lab["y"])), replace=False))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl, dom, cell = lab["y"][li].astype(np.float64), lab["domain"][li], lab["cell"][li]
    okl = in_band(Fl)
    cen, med = healthy_curve(Fl, yl, okl)
    ref = lambda v: np.interp(v, cen, med)
    Fl["rho"] = ref(Fl.v_mean.values) / Fl.beta_n.values
    for col in ("beta_n", "b1_n", "b2_n", "rho"):
        Fl.loc[~okl, col] = np.nan
    print(f"lab: {len(li)} snippets of {len(np.unique(cell))} cells | healthy slope curve {np.round(med, 3).tolist()}", flush=True)

    TR, VA, tes_d, sts = field_tensors(C, ref, pack)
    tes = [tes_d[d] for d in ds_ids]
    mu_a = np.mean([C[d]["mu_c"] for d in ds_ids], axis=0)[:2]
    sd_a = np.mean([C[d]["sd_c"] for d in ds_ids], axis=0)[:2]
    st_a = {k: np.mean([st[k] for st in sts], axis=0) for k in sts[0]}
    lab_in = build_inputs(((Lc - mu_a) / sd_a).astype(np.float32), [True, True] + [False] * 5, Fl, None, yl, st_a, pack)
    lab_in["chem"] = dom.astype(np.int64)
    trm = cell % 10 != 0
    LTR = _to_t({k: v[trm] for k, v in lab_in.items()})
    LVA = _to_t({k: v[~trm] for k, v in lab_in.items()})

    # ---- stage A: lab pre-training, once per architecture ----
    sd_transformer, b = pretrain_lab(lab_in, cell, False, lab_epochs, n_pack)
    print(f"lab pre-training physics-guided transformer: lab validation RMSE {100 * b:.2f} % SOH", flush=True)
    sd_base = {}
    for kind in families:
        torch.manual_seed(0)
        m = SeqBaseline(kind, n_sc=n_pack).to(dev)
        b = fit_base(m, LTR, LVA, epochs=lab_epochs, bs=256, patience=3, lr=1e-3)
        sd_base[kind] = copy.deepcopy(m.state_dict())
        print(f"lab pre-training {kind}: lab validation RMSE {100 * b:.2f} % SOH", flush=True)
        del m
        torch.cuda.empty_cache()
    del LTR, LVA

    # ---- bookkeeping of the training rows (for vehicle subsets and the mean predictor) and of the test rows ----
    car_tr = np.concatenate([C[d]["car_tr"] for d in ds_ids]); ds_tr = np.concatenate([np.full(len(C[d]["car_tr"]), d) for d in ds_ids])
    car_va = np.concatenate([C[d]["car_va"] for d in ds_ids]); ds_va = np.concatenate([np.full(len(C[d]["car_va"]), d) for d in ds_ids])
    y_tr = np.concatenate([C[d]["y"]["tr"] for d in ds_ids])
    y_all = np.concatenate([C[d]["y"]["te"] for d in ds_ids])
    q_all = np.concatenate([np.full(len(C[d]["y"]["te"]), C[d]["q"]) for d in ds_ids])
    seg_all = np.concatenate([C[d]["seg"] for d in ds_ids]); car_all = np.concatenate([C[d]["car"] for d in ds_ids])
    ib_all = np.concatenate([C[d]["ib"]["te"] for d in ds_ids])
    ds_all = np.concatenate([np.full(len(C[d]["y"]["te"]), d) for d in ds_ids])
    te_sizes = [len(C[d]["y"]["te"]) for d in ds_ids]
    mil_tr = np.concatenate([C[d]["F"]["tr"].mileage.values for d in ds_ids])
    mil_te = np.concatenate([C[d]["F"]["te"].mileage.values for d in ds_ids])

    names = (["mean predictor"] + (["linear (mileage only)"] if use_mileage else []) + [f"{k} scratch" for k in families] + [f"{k} + lab" for k in families] +
             ["physics-guided transformer (no lab)", "physics-guided transformer (rho)", "physics-guided transformer (rho + lab weights)"])
    results = {}
    for f in fracs:
        preds = {n: [] for n in names}
        n_sub = full_seeds if f >= 1.0 else n_subsets          # at 100 % the vehicles are always the same, only the seed changes
        t_f = time.time()
        for sub in range(n_sub):
            if f >= 1.0:
                mtr = np.ones(len(car_tr), bool); TRs, VAs = TR, VA
            else:
                mtr = pick_mask(car_tr, ds_tr, f, sub, ds_ids)
                mva = pick_mask(car_va, ds_va, f, sub + 100, ds_ids)
                TRs, VAs = _sub(TR, mtr), _sub(VA, mva)
            bs_f, seed = (bs if f >= 0.5 else 128), seed0 + sub
            preds["mean predictor"].append(np.concatenate([np.full(n_, float(y_tr[mtr & (ds_tr == d)].mean()))
                                                           for d, n_ in zip(ds_ids, te_sizes)]))
            if use_mileage:                                    # straight line on the mileage alone, one per manufacturer
                pl, off = [], 0
                for d, n_ in zip(ds_ids, te_sizes):
                    msk = mtr & (ds_tr == d)
                    a1, a0 = np.polyfit(mil_tr[msk], y_tr[msk], 1)
                    pl.append(a0 + a1 * mil_te[off:off + n_]); off += n_
                preds["linear (mileage only)"].append(np.concatenate(pl))
            for kind in families:
                for tag, init, lr in ((" scratch", None, 1e-3), (" + lab", sd_base[kind], 5e-4)):
                    torch.manual_seed(seed)
                    mdl = SeqBaseline(kind, n_sc=n_pack).to(dev)
                    if init is not None:
                        mdl.load_state_dict(init)
                    fit_base(mdl, TRs, VAs, epochs=epochs, bs=bs_f, patience=patience, lr=lr, seed=seed)
                    preds[kind + tag].append(np.concatenate([_predict_base(mdl, t) for t in tes]))
                    del mdl
                    torch.cuda.empty_cache()
            preds["physics-guided transformer (no lab)"].append(finetune_field(hide_rho_t(TRs), hide_rho_t(VAs), [hide_rho_t(t) for t in tes],
                                                            "plain", None, n_pack, seed, epochs, bs_f, patience))
            preds["physics-guided transformer (rho)"].append(finetune_field(TRs, VAs, tes, "plain", None, n_pack, seed, epochs, bs_f, patience))
            preds["physics-guided transformer (rho + lab weights)"].append(finetune_field(TRs, VAs, tes, "plain", sd_transformer, n_pack, seed, epochs, bs_f, patience))
            if f < 1.0:
                del TRs, VAs
            print(f"  {int(100 * f)} % of the labeled vehicles, subset {sub + 1}/{n_sub} done", flush=True)

        # ---- metrics of this budget ----
        res_f = {n: [] for n in names}
        for n in names:
            for P in preds[n]:
                r = _agg(P, y_all, q_all, seg_all)
                for d in ds_ids:
                    r[f"rmse_d{d}"] = _agg(P, y_all, q_all, seg_all, ds_all == d)["rmse_%"]
                res_f[n].append(r)
        res_f["_data"] = dict(y=y_all, q=q_all, car=car_all, ds=ds_all, ib=ib_all, preds=preds)
        results[f] = res_f
        mean = lambda n, key: float(np.mean([r[key] for r in res_f[n]]))
        print(f"\n=== {int(100 * f)} % of the labeled vehicles, {n_sub} random subset(s), {len(y_all)} test snippets, "
              f"{'WITH' if use_mileage else 'NO'} mileage ({time.time() - t_f:.0f}s) ===")
        print(f"   {'model':30s} {'RMSE %':>8s} {'MAE %':>8s} {'MAPE %':>8s} {'RMSE Ah':>9s} {'session RMSE %':>15s}" +
              "".join(f"{'D' + str(d) + ' RMSE %':>11s}" for d in ds_ids))
        for n in names:
            print(f"   {n:30s} {mean(n, 'rmse_%'):8.3f} {mean(n, 'mae_%'):8.3f} {mean(n, 'mape_%'):8.3f} {mean(n, 'rmse_Ah'):9.3f} "
                  f"{mean(n, 'seg_rmse_%'):15.3f}" + "".join(f"{mean(n, f'rmse_d{d}'):11.3f}" for d in ds_ids), flush=True)
        print("   RMSE gain of the SECOND model over the FIRST (vehicle-level bootstrap; positive = second is better)")
        print(f"   {'comparison':62s} {'gain %':>8s} {'95 % interval':>18s} {'P(gain>0)':>10s}")
        pairs = [(f"{k} scratch", f"{k} + lab") for k in families] + [("physics-guided transformer (no lab)", "physics-guided transformer (rho)"),
                                                                      ("physics-guided transformer (rho)", "physics-guided transformer (rho + lab weights)")]
        if use_mileage:
            pairs = [("linear (mileage only)", "physics-guided transformer (rho)")] + pairs
        pairs += [(f"{k} scratch", "physics-guided transformer (rho)") for k in families] + [(f"{k} + lab", "physics-guided transformer (rho + lab weights)") for k in families]
        for a_, b_ in pairs:
            m_, ci, p_ = vehicle_bootstrap(res_f, a_, b_)
            print(f"   {a_ + '  ->  ' + b_:62s} {m_:8.1f} {f'[{ci[0]:+.1f}, {ci[1]:+.1f}]':>18s} {100 * p_:9.0f}%", flush=True)

    # ---- summary over the label budgets ----
    print("\nSUMMARY: snippet RMSE % vs fraction of labeled vehicles (test = all held-out snippets)")
    print(f"   {'model':30s}" + "".join(f"{int(100 * f):>8d}%" for f in fracs))
    for n in names:
        print(f"   {n:30s}" + "".join(f"{np.mean([r['rmse_%'] for r in results[f][n]]):9.3f}" for f in fracs))
    return results


# =====================================================================================
# transfer_bench.py  --  WHICH MODEL IS BEST FOR LAB-TO-FIELD TRANSFER?        (no boosting, mileage as an input)
#
# Run final_all.py first (it defines the data pipeline, the models and fit_* helpers), then paste this file into ONE cell.
#
#   models  : LSTM | CNN | Transformer | physics-guided transformer
#   methods : every method moves knowledge from the LAB (TJU cells, V and I only, three chemistries) to the FIELD (field data packs)
#       field only         reference, NOT a transfer: trained on the field labels alone
#       lab pretrain + FT  the whole network is first trained on the lab snippets, then fine-tuned on the field (all weights)
#       partial FT         same lab-pretrained network, but the encoder is FROZEN; only the pack-feature layers and the head are fine-tuned
#       MMD                joint training on lab (labels) + field (labels); maximum mean discrepancy between lab and field embeddings
#       CORAL              same, with the CORAL covariance-alignment loss
#       DANN               same, with a domain classifier behind a gradient-reversal layer
#       SSL                self-supervised pre-training on unlabeled lab + field series, then fine-tuning on the field
#                          (physics-guided transformer: contrastive + reconstruction pre-training of its channel encoder;
#                           LSTM / CNN / Transformer: masked-reconstruction pre-training of their encoder)
#   references: mean predictor, linear (mileage only), physics-guided transformer without any lab information (no rho)
#
# Fairness: the same vehicle-disjoint 70/15/15 split, the same lab data, the same label budgets / vehicle subsets, the same seeds,
# the same early stopping on the field VALIDATION vehicles for every (model, method).
# Selection: the best (model, method) is chosen by the mean VALIDATION RMSE.  The test numbers are only reported, never used to choose.
# Unlabeled field data used by MMD / CORAL / DANN / SSL: snippets of the TRAIN (and, for SSL, validation) vehicles only, never test.
# Metrics: RMSE, MAE, MAPE (SOH %), RMSE in Ah, session RMSE, per manufacturer; vehicle-level bootstrap intervals.
#
# Smoke test (a few minutes):
#   rb = run_bench(Xs, metas, lab, fracs=(0.10,), n_subsets=1, stride=20, epochs=2, lab_epochs=1, ssl_epochs=1, n_lab=5000, n_ssl=3000)
# First real round:
#   rb = run_bench(Xs, metas, lab, fracs=(0.10, 1.0), n_subsets=3)
# Few labels (2 % and 5 % of the labeled vehicles = 1-4 vehicles per manufacturer):
#   rb = run_bench(Xs, metas, lab, fracs=(0.02, 0.05), n_subsets=5)
# 100 % with 3 seeds, fewer methods:
#   rb = run_bench(Xs, metas, lab, fracs=(1.0,), full_seeds=3, methods=('lab pretrain + FT', 'SSL', 'CORAL'))
# =====================================================================================
import math

BENCH_MODELS = ("LSTM", "CNN", "Transformer", "physics-guided transformer")
BENCH_METHODS = ("lab pretrain + FT", "partial FT", "MMD", "CORAL", "DANN", "SSL")


# ----------------------------------------------------------------------------------------------
# uniform interface for the four architectures
# ----------------------------------------------------------------------------------------------
def _mk(kind, n_pack):
    return (PhysicsGuidedTransformer(n_pack=n_pack) if kind == "physics-guided transformer" else SeqBaseline(kind, n_sc=n_pack + (len(SHARED) if BASE_PHYS else 0))).to(dev)


def _feat(kind, m, d, idx):
    """(embedding z that goes into the head, predicted mean, log-variance or None) -- same computation as forward()."""
    if kind == "physics-guided transformer":
        seq = d["seq"][idx]
        B, T, C = seq.shape
        out = m.lstm(seq.permute(0, 2, 1).reshape(B * C, T).unsqueeze(-1))[0]
        ch_tok = m.ch_proj(out.mean(1)).view(B, C, -1) + m.ch_emb
        tok = torch.cat([m.cls.expand(B, -1, -1), ch_tok,
                         d["f_sh"][idx].unsqueeze(-1) * m.w_sh + m.b_sh,
                         d["f_pk"][idx].unsqueeze(-1) * m.w_pk + m.b_pk], dim=1)
        present = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=seq.device), d["ch"][idx], d["m_sh"][idx], d["m_pk"][idx]], dim=1)
        h = m.enc(tok, src_key_padding_mask=~present)
        z = h[:, 0]
        o = m.head(z)
        return z, o[:, 0], o[:, 1].clamp(-6.0, 3.0)
    seq, sc = d["seq"][idx], _sc(d, idx)
    if kind == "LSTM":
        h = m.enc(seq)[0][:, -1]
    elif kind == "CNN":
        h = m.enc(seq.transpose(1, 2)).mean(-1)
    else:
        h = m.enc(m.inp(seq) + m.pos).mean(1)
    z = torch.cat([h, m.scal(sc)], dim=-1)
    return z, m.head(z).squeeze(-1), None


def _sup(kind, mu, lv, y):
    return _nll(mu, lv, y) if kind == "physics-guided transformer" else F.mse_loss(mu, y)


def _predict(kind, m, d):
    return predict_transformer(m, d)[0] if kind == "physics-guided transformer" else _predict_base(m, d)


def _predict_many(kind, m, ds):
    return np.concatenate([_predict(kind, m, t) for t in ds])


def _fit(kind, m, tr, va, groups_or_lr, epochs, bs, patience, seed):
    if kind == "physics-guided transformer":
        return fit_transformer(m, tr, va, groups_or_lr, epochs=epochs, bs=bs, patience=patience, seed=seed)
    return fit_base(m, tr, va, epochs=epochs, bs=bs, patience=patience, lr=groups_or_lr, seed=seed)


# ----------------------------------------------------------------------------------------------
# alignment losses
# ----------------------------------------------------------------------------------------------
class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def _ln(z):
    return F.layer_norm(z, z.shape[-1:])


def _mmd(a, b):
    """Biased MMD^2 with a sum of Gaussian kernels (bandwidths relative to the median pairwise distance)."""
    x = torch.cat([a, b], 0)
    d2 = torch.cdist(x, x) ** 2
    med = d2.detach().mean().clamp_min(1e-6)
    k = sum(torch.exp(-d2 / (med * s)) for s in (0.25, 0.5, 1.0, 2.0, 4.0))
    n = len(a)
    return k[:n, :n].mean() + k[n:, n:].mean() - 2.0 * k[:n, n:].mean()


def _coral(a, b):
    d = a.size(1)
    return ((torch.cov(a.t()) - torch.cov(b.t())) ** 2).sum() / (4.0 * d * d)


def fit_da(kind, m, method, LTR, TRs, POOL, same_pool, VAs, epochs, bs, patience, seed, w=1.0, lr=1e-3):
    """Joint training: supervised loss on lab AND field labels + w * alignment(lab embeddings, unlabeled field embeddings).
    Early stopping on the FIELD validation RMSE (same rule as every other method)."""
    g = torch.Generator().manual_seed(seed)
    n, nl, npl = len(TRs["y"]), len(LTR["y"]), len(POOL["y"])
    m.eval()
    with torch.no_grad():
        dz = _feat(kind, m, TRs, slice(0, 2))[0].shape[1]
    params = list(m.parameters())
    disc = None
    if method == "DANN":
        disc = nn.Sequential(nn.Linear(dz, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
        params += list(disc.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    yv = VAs["y"].cpu().numpy() * Y_SD + Y_MU
    total, step = max(1, epochs * math.ceil(n / bs)), 0
    best, best_sd, bad = 1e9, None, 0
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n, generator=g)
        for a in range(0, n, bs):
            b = perm[a:a + bs].to(dev)
            if len(b) < 8:
                continue
            bl = torch.randint(0, nl, (len(b),), generator=g).to(dev)
            zf, muf, lvf = _feat(kind, m, TRs, b)
            zl, mul, lvl = _feat(kind, m, LTR, bl)
            loss = _sup(kind, muf, lvf, TRs["y"][b]) + _sup(kind, mul, lvl, LTR["y"][bl])
            if same_pool:
                zp = zf
            else:
                bp = torch.randint(0, npl, (len(b),), generator=g).to(dev)
                zp = _feat(kind, m, POOL, bp)[0]
            A, B_ = _ln(zl), _ln(zp)
            if method == "MMD":
                al = _mmd(A, B_)
            elif method == "CMMD":
                # MMD to the unlabeled field pool  +  SOH-conditional MMD: lab and LABELLED field embeddings are matched inside the same SOH bin
                al = _mmd(A, B_)
                yf_, yl_ = TRs["y"][b], LTR["y"][bl]
                ed = torch.quantile(torch.cat([yf_, yl_]), torch.linspace(0, 1, 7, device=dev))
                Af, cond, cnt = _ln(zf), 0.0, 0
                for k in range(6):
                    ml = (yl_ >= ed[k]) & ((yl_ < ed[k + 1]) | (k == 5))
                    mf = (yf_ >= ed[k]) & ((yf_ < ed[k + 1]) | (k == 5))
                    if int(ml.sum()) >= 4 and int(mf.sum()) >= 4:
                        cond = cond + _mmd(A[ml], Af[mf]); cnt += 1
                if cnt:
                    al = al + cond / cnt
            elif method == "CORAL":
                al = _coral(A, B_)
            else:
                lam = 2.0 / (1.0 + math.exp(-10.0 * step / total)) - 1.0
                dom_y = torch.cat([torch.zeros(len(A)), torch.ones(len(B_))]).to(dev)
                al = F.binary_cross_entropy_with_logits(disc(_GRL.apply(torch.cat([A, B_]), lam)).squeeze(-1), dom_y)
            loss = loss + w * al
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
            step += 1
        v = float(np.sqrt(np.mean((_predict(kind, m, VAs) - yv) ** 2)))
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


# ----------------------------------------------------------------------------------------------
# self-supervised pre-training of the baselines' encoders (masked reconstruction of lab + field series)
# ----------------------------------------------------------------------------------------------
def _tfeat(m, seq):
    if m.kind == "LSTM":
        return m.enc(seq)[0]
    if m.kind == "CNN":
        return m.enc(seq.transpose(1, 2)).transpose(1, 2)
    return m.enc(m.inp(seq) + m.pos)


def ssl_base(kind, Xf, Xl, n_pack, epochs, seed=0, bs=128):
    """Xf: (n,128,7) standardised field series; Xl: (n,128,2) standardised lab series (V, I). Returns the encoder weights."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m, dec = _mk(kind, n_pack), nn.Linear(32, 7).to(dev)
    opt = torch.optim.Adam(list(m.parameters()) + list(dec.parameters()), lr=1e-3)
    chm_l = torch.tensor([1, 1, 0, 0, 0, 0, 0], dtype=torch.float32, device=dev)
    steps, t0 = max(1, len(Xf) // bs), time.time()
    for ep in range(1, epochs + 1):
        m.train()
        perm, tot = rng.permutation(len(Xf)), 0.0
        for s in range(steps):
            xf = torch.as_tensor(Xf[perm[s * bs:(s + 1) * bs]], device=dev)
            xl = Xl[rng.integers(0, len(Xl), max(1, bs // 2))]
            xl = np.concatenate([xl, np.zeros((len(xl), xl.shape[1], 5), np.float32)], -1)
            x = torch.cat([xf, torch.as_tensor(xl, device=dev)], 0)
            chm = torch.cat([torch.ones(len(xf), 7, device=dev), chm_l.expand(len(x) - len(xf), 7)], 0)
            keep = torch.as_tensor(geo_mask(len(x), x.shape[1], 0.5, 3.0, rng), device=dev)          # (n,T), 1 = kept
            rec = dec(_tfeat(m, x * keep.unsqueeze(-1)))
            wgt = (1.0 - keep).unsqueeze(-1) * chm.unsqueeze(1)                                       # masked steps of present channels
            loss = (((rec - x) ** 2) * wgt).sum() / wgt.sum().clamp_min(1.0)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            tot += loss.item()
        print(f"  SSL pre-training {kind} epoch {ep}/{epochs}: masked-reconstruction loss {tot / steps:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return {k: v.clone() for k, v in m.state_dict().items() if k.startswith(("enc", "inp", "pos"))}


# ----------------------------------------------------------------------------------------------
# the individual transfer methods (each returns a trained model)
# ----------------------------------------------------------------------------------------------
def _train_scratch(kind, TRs, VAs, n_pack, seed, epochs, bs, patience):
    torch.manual_seed(seed)
    m = _mk(kind, n_pack)
    _fit(kind, m, TRs, VAs, [{"params": m.parameters(), "lr": 1e-3}] if kind == "physics-guided transformer" else 1e-3, epochs, bs, patience, seed)
    return m


def _train_lab_ft(kind, sd, TRs, VAs, n_pack, seed, epochs, bs, patience):
    torch.manual_seed(seed)
    m = _mk(kind, n_pack)
    m.load_state_dict(sd)
    if kind == "physics-guided transformer":                                          # same recipe as run_final: new pack-token layers learn faster
        new = [m.w_pk, m.b_pk]
        old = [p for p in m.parameters() if all(p is not z for z in new)]
        _fit(kind, m, TRs, VAs, [{"params": old, "lr": 3e-4}, {"params": new, "lr": 2e-3}], epochs, bs, patience, seed)
    else:
        _fit(kind, m, TRs, VAs, 5e-4, epochs, bs, patience, seed)
    return m


def _train_partial(kind, sd, TRs, VAs, n_pack, seed, epochs, bs, patience):
    """Lab-pretrained encoder frozen; only the pack-feature layers (never trained in the lab) and the head are fine-tuned."""
    torch.manual_seed(seed)
    m = _mk(kind, n_pack)
    m.load_state_dict(sd)
    frozen = ("lstm", "ch_proj", "ch_emb", "w_sh", "b_sh", "enc", "cls") if kind == "physics-guided transformer" else ("enc", "inp", "pos")
    train_p = []
    for name, p in m.named_parameters():
        p.requires_grad = not name.startswith(frozen)
        if p.requires_grad:
            train_p.append(p)
    _fit(kind, m, TRs, VAs, [{"params": train_p, "lr": 2e-3}] if kind == "physics-guided transformer" else 2e-3, epochs, bs, patience, seed)
    return m


def _train_da(kind, method, LTR, TR, TRs, VAs, same_pool, n_pack, seed, epochs, bs, patience, w):
    torch.manual_seed(seed)
    m = _mk(kind, n_pack)
    fit_da(kind, m, method, LTR, TRs, TR, same_pool, VAs, epochs, bs, patience, seed, w=w)
    return m


def _train_ssl(kind, ssl_sd, TRs, VAs, n_pack, seed, epochs, bs, patience):
    torch.manual_seed(seed)
    m = _mk(kind, n_pack)
    if kind == "physics-guided transformer":
        m.lstm.load_state_dict(ssl_sd)
        _fit(kind, m, TRs, VAs, [{"params": m.parameters(), "lr": 1e-3}], epochs, bs, patience, seed)
    else:
        m.load_state_dict(ssl_sd, strict=False)
        _fit(kind, m, TRs, VAs, 5e-4, epochs, bs, patience, seed)
    return m


# ----------------------------------------------------------------------------------------------
# the benchmark
# ----------------------------------------------------------------------------------------------
def run_bench(Xs, metas, lab, fracs=(0.10, 1.0), n_subsets=3, models=BENCH_MODELS, methods=BENCH_METHODS, use_mileage=True,
              seed0=42, epochs=20, bs=512, patience=5, lab_epochs=6, ssl_epochs=3, n_lab=100000, n_ssl=60000, align_w=1.0,
              stride=1, drop_anomaly=False, full_seeds=1, split_seed=0, lab_pack=None):
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, seed=split_seed, drop_anomaly=drop_anomaly)
    pack = list(PACK_COLS) + (["mileage"] if use_mileage else [])
    n_pack = len(pack)
    rng = np.random.default_rng(0)
    C = prep_field_cache(Xs, metas, sp, stride, rng)

    # ---- laboratory side: all three chemistries (V, I only), healthy slope reference rho ----
    li = np.sort(rng.choice(len(lab["y"]), size=min(n_lab, len(lab["y"])), replace=False))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl, dom, cell = lab["y"][li].astype(np.float64), lab["domain"][li], lab["cell"][li]
    okl = in_band(Fl)
    cen, med = healthy_curve(Fl, yl, okl)
    ref = lambda v: np.interp(v, cen, med)
    Fl["rho"] = ref(Fl.v_mean.values) / Fl.beta_n.values
    for col in ("beta_n", "b1_n", "b2_n", "rho"):
        Fl.loc[~okl, col] = np.nan
    print(f"lab: {len(li)} snippets of {len(np.unique(cell))} cells | healthy slope curve {np.round(med, 3).tolist()}", flush=True)

    TR, VA, tes_d, sts = field_tensors(C, ref, pack)
    tes = [tes_d[d] for d in ds_ids]
    mu_a = np.mean([C[d]["mu_c"] for d in ds_ids], axis=0)[:2]
    sd_a = np.mean([C[d]["sd_c"] for d in ds_ids], axis=0)[:2]
    st_a = {k: np.mean([st[k] for st in sts], axis=0) for k in sts[0]}
    Lz = ((Lc - mu_a) / sd_a).astype(np.float32)
    Pl = lab_pack_frame(Lc, lab["temp"][li], lab_pack, pack) if lab_pack else None      # lab_pack: None | "cur" | "cur+temp"
    if Pl is not None:
        print(f"lab pack tokens ({lab_pack}): present share per token " + ", ".join(f"{c} {100 * np.isfinite(Pl[c].values).mean():.0f}%" for c in pack), flush=True)
    lab_in = build_inputs(Lz, [True, True] + [False] * 5, Fl, Pl, yl, st_a, pack)
    lab_in["chem"] = dom.astype(np.int64)
    trm = cell % 10 != 0
    LTR_np = {k: v[trm] for k, v in lab_in.items()}
    LTR = _to_t(LTR_np)                                            # all lab snippets used for training (labels used)
    LVA = _to_t({k: v[~trm] for k, v in lab_in.items()})

    # ---- stage A (once): lab pre-training of every architecture, and SSL pre-training ----
    need_lab = any(x in methods for x in ("lab pretrain + FT", "partial FT"))
    sd_lab, sd_ssl = {}, {}
    if need_lab:
        for kind in models:
            torch.manual_seed(0)
            m = _mk(kind, n_pack)
            b = _fit(kind, m, LTR, LVA, [{"params": m.parameters(), "lr": 1e-3}] if kind == "physics-guided transformer" else 1e-3, lab_epochs, 256, 3, 0)
            sd_lab[kind] = copy.deepcopy(m.state_dict())
            print(f"lab pre-training {kind}: lab validation RMSE {100 * b:.2f} % SOH", flush=True)
            del m
            torch.cuda.empty_cache()
    if "SSL" in methods:
        Xssl = []
        for d in ds_ids:                                           # train + validation vehicles only (labels are NOT used), never test
            a = np.concatenate([C[d]["seq"]["tr"], C[d]["seq"]["va"]])
            Xssl.append(a[rng.choice(len(a), size=min(max(1, n_ssl // len(ds_ids)), len(a)), replace=False)])
        Xssl = np.concatenate(Xssl)
        Xl_ssl = Lz[rng.choice(len(Lz), size=min(len(Lz), 20000), replace=False)]
        for kind in models:
            sd_ssl[kind] = (pretrain(Xssl, Xl_ssl, epochs=ssl_epochs, tag="lab + field") if kind == "physics-guided transformer"
                            else ssl_base(kind, Xssl, Xl_ssl, n_pack, ssl_epochs))
        del Xssl, Xl_ssl

    # ---- bookkeeping ----
    car_tr = np.concatenate([C[d]["car_tr"] for d in ds_ids]); ds_tr = np.concatenate([np.full(len(C[d]["car_tr"]), d) for d in ds_ids])
    car_va = np.concatenate([C[d]["car_va"] for d in ds_ids]); ds_va = np.concatenate([np.full(len(C[d]["car_va"]), d) for d in ds_ids])
    y_tr = np.concatenate([C[d]["y"]["tr"] for d in ds_ids]); y_va = np.concatenate([C[d]["y"]["va"] for d in ds_ids])
    y_all = np.concatenate([C[d]["y"]["te"] for d in ds_ids])
    q_all = np.concatenate([np.full(len(C[d]["y"]["te"]), C[d]["q"]) for d in ds_ids])
    seg_all = np.concatenate([C[d]["seg"] for d in ds_ids]); car_all = np.concatenate([C[d]["car"] for d in ds_ids])
    ib_all = np.concatenate([C[d]["ib"]["te"] for d in ds_ids])
    ds_all = np.concatenate([np.full(len(C[d]["y"]["te"]), d) for d in ds_ids])
    te_sizes = [len(C[d]["y"]["te"]) for d in ds_ids]; va_sizes = [len(C[d]["y"]["va"]) for d in ds_ids]
    mil_tr = np.concatenate([C[d]["F"]["tr"].mileage.values for d in ds_ids])
    mil_va = np.concatenate([C[d]["F"]["va"].mileage.values for d in ds_ids])
    mil_te = np.concatenate([C[d]["F"]["te"].mileage.values for d in ds_ids])

    refs = ["mean predictor"] + (["linear (mileage only)"] if use_mileage else []) + (["physics-guided transformer | no lab (no rho)"] if "physics-guided transformer" in models else [])
    trans = [f"{k} | {me}" for k in models for me in methods]
    field_only = [f"{k} | field only" for k in models]
    names = refs + field_only + trans

    results = {}
    for f in fracs:
        preds = {n: [] for n in names}
        vpred = {n: [] for n in names}
        n_sub = full_seeds if f >= 1.0 else n_subsets          # at 100 % only the seed changes (same vehicles)
        t_f = time.time()
        for sub in range(n_sub):
            if f >= 1.0:
                mtr = np.ones(len(car_tr), bool); TRs, VAs = TR, VA
            else:
                mtr = pick_mask(car_tr, ds_tr, f, sub, ds_ids)
                mva = pick_mask(car_va, ds_va, f, sub + 100, ds_ids)
                TRs, VAs = _sub(TR, mtr), _sub(VA, mva)
            same_pool = f >= 1.0                                   # the unlabeled field pool = all TRAIN-vehicle snippets
            bs_f, seed = (bs if f >= 0.5 else 128), seed0 + sub

            def store(name, P_te, P_va):
                preds[name].append(P_te); vpred[name].append(P_va)

            # references without any network
            ps_te, ps_va = [], []
            for i, d in enumerate(ds_ids):
                msk = mtr & (ds_tr == d)
                ps_te.append(np.full(te_sizes[i], y_tr[msk].mean())); ps_va.append(np.full(va_sizes[i], y_tr[msk].mean()))
            store("mean predictor", np.concatenate(ps_te), np.concatenate(ps_va))
            if use_mileage:
                lin_te, lin_va, o_te, o_va = [], [], 0, 0
                for i, d in enumerate(ds_ids):
                    msk = mtr & (ds_tr == d)
                    a1, a0 = np.polyfit(mil_tr[msk], y_tr[msk], 1)
                    lin_te.append(a0 + a1 * mil_te[o_te:o_te + te_sizes[i]]); lin_va.append(a0 + a1 * mil_va[o_va:o_va + va_sizes[i]])
                    o_te += te_sizes[i]; o_va += va_sizes[i]
                store("linear (mileage only)", np.concatenate(lin_te), np.concatenate(lin_va))
            if "physics-guided transformer" in models:
                m = _train_scratch("physics-guided transformer", hide_rho_t(TRs), hide_rho_t(VAs), n_pack, seed, epochs, bs_f, patience)
                store("physics-guided transformer | no lab (no rho)", _predict_many("physics-guided transformer", m, [hide_rho_t(t) for t in tes]), _predict("physics-guided transformer", m, hide_rho_t(VA)))
                del m

            for kind in models:
                t0 = time.time()
                m = _train_scratch(kind, TRs, VAs, n_pack, seed, epochs, bs_f, patience)
                store(f"{kind} | field only", _predict_many(kind, m, tes), _predict(kind, m, VA))
                del m
                for me in methods:
                    if me == "lab pretrain + FT":
                        m = _train_lab_ft(kind, sd_lab[kind], TRs, VAs, n_pack, seed, epochs, bs_f, patience)
                    elif me == "partial FT":
                        m = _train_partial(kind, sd_lab[kind], TRs, VAs, n_pack, seed, epochs, bs_f, patience)
                    elif me in ("MMD", "CORAL", "DANN", "CMMD"):
                        m = _train_da(kind, me, LTR, TR, TRs, VAs, same_pool, n_pack, seed, epochs, bs_f, patience, align_w)
                    elif me in ("MMD (no lab)", "CORAL (no lab)", "DANN (no lab)", "CMMD (no lab)"):
                        # CONTROL: the laboratory source is replaced by the labelled field vehicles themselves, so only the
                        # UNLABELED field pool is added; no laboratory data of any kind is used
                        m = _train_da(kind, me.split(" ")[0], TRs, TR, TRs, VAs, same_pool, n_pack, seed, epochs, bs_f, patience, align_w)
                    elif me == "SSL":
                        m = _train_ssl(kind, sd_ssl[kind], TRs, VAs, n_pack, seed, epochs, bs_f, patience)
                    else:
                        raise ValueError(me)
                    store(f"{kind} | {me}", _predict_many(kind, m, tes), _predict(kind, m, VA))
                    del m
                    torch.cuda.empty_cache()
                print(f"  {int(100 * f)} % | subset {sub + 1}/{n_sub} | {kind}: field only + {len(methods)} transfer methods done ({time.time() - t0:.0f}s)", flush=True)
            if f < 1.0:
                del TRs, VAs

        # ---- metrics of this budget ----
        res_f = {n: [] for n in names}
        for n in names:
            for P, Pv in zip(preds[n], vpred[n]):
                r = _agg(P, y_all, q_all, seg_all)
                r["val_rmse_%"] = 100.0 * float(np.sqrt(np.mean((Pv - y_va) ** 2)))
                for d in ds_ids:
                    r[f"rmse_d{d}"] = _agg(P, y_all, q_all, seg_all, ds_all == d)["rmse_%"]
                res_f[n].append(r)
        res_f["_data"] = dict(y=y_all, q=q_all, car=car_all, ds=ds_all, ib=ib_all, preds=preds)
        results[f] = res_f
        mean = lambda n, key: float(np.mean([r[key] for r in res_f[n]]))
        print(f"\n=== {int(100 * f)} % of the labeled field vehicles, {n_sub} subset(s), {len(y_all)} test snippets, "
              f"{'WITH' if use_mileage else 'NO'} mileage ({time.time() - t_f:.0f}s) ===")
        print("   sorted by VALIDATION RMSE (the selection criterion); test numbers are reported only")
        print(f"   {'model | method':36s} {'val RMSE %':>10s} {'RMSE %':>8s} {'MAE %':>8s} {'MAPE %':>8s} {'RMSE Ah':>9s} {'session %':>10s}" +
              "".join(f"{'D' + str(d) + ' RMSE':>9s}" for d in ds_ids))
        order = sorted(names, key=lambda n: mean(n, "val_rmse_%"))
        for n in order:
            tag = "" if n in trans else "   (reference)" if n in refs else "   (no transfer)"
            print(f"   {n:36s} {mean(n, 'val_rmse_%'):10.3f} {mean(n, 'rmse_%'):8.3f} {mean(n, 'mae_%'):8.3f} {mean(n, 'mape_%'):8.3f} "
                  f"{mean(n, 'rmse_Ah'):9.3f} {mean(n, 'seg_rmse_%'):10.3f}" + "".join(f"{mean(n, f'rmse_d{d}'):9.3f}" for d in ds_ids) + tag)

        for key, label in (("rmse_%", "TEST RMSE %"), ("mae_%", "TEST MAE %")):
            print(f"\n   {label}: rows = methods, columns = models   (field only = no transfer)")
            print(f"   {'':20s}" + "".join(f"{k:>14s}" for k in models))
            print(f"   {'field only':20s}" + "".join(f"{mean(f'{k} | field only', key):14.3f}" for k in models))
            for me in methods:
                print(f"   {me:20s}" + "".join(f"{mean(f'{k} | {me}', key):14.3f}" for k in models))

        sel = min(trans, key=lambda n: mean(n, "val_rmse_%"))
        print(f"\n   SELECTED BY VALIDATION: {sel}  (val RMSE {mean(sel, 'val_rmse_%'):.3f} %, test RMSE {mean(sel, 'rmse_%'):.3f} %, "
              f"MAE {mean(sel, 'mae_%'):.3f} %, MAPE {mean(sel, 'mape_%'):.3f} %, {mean(sel, 'rmse_Ah'):.3f} Ah)")
        best_fo = min(field_only, key=lambda n: mean(n, "val_rmse_%"))
        print(f"   best model without transfer (by validation): {best_fo}  (test RMSE {mean(best_fo, 'rmse_%'):.3f} %)")
        print("   RMSE gain (vehicle-level bootstrap on the test vehicles; positive = second is better)")
        print(f"   {'comparison':72s} {'gain %':>8s} {'95 % interval':>18s} {'P(gain>0)':>10s}")
        pairs = [(sel.split(' | ')[0] + " | field only", sel), (best_fo, sel)]
        if use_mileage:
            pairs.insert(0, ("linear (mileage only)", sel))
        seen = set()
        for a_, b_ in pairs:
            if a_ == b_ or (a_, b_) in seen:
                continue
            seen.add((a_, b_))
            m_, ci, p_ = vehicle_bootstrap(res_f, a_, b_)
            print(f"   {a_ + '  ->  ' + b_:72s} {m_:8.1f} {f'[{ci[0]:+.1f}, {ci[1]:+.1f}]':>18s} {100 * p_:9.0f}%", flush=True)
        print("   transfer methods that are WORSE than the same model without transfer (test RMSE):")
        bad = [(n, mean(n, 'rmse_%') - mean(n.split(' | ')[0] + ' | field only', 'rmse_%')) for n in trans
               if mean(n, 'rmse_%') > mean(n.split(' | ')[0] + ' | field only', 'rmse_%')]
        print("      " + (", ".join(f"{n} (+{dv:.3f})" for n, dv in bad) if bad else "none"))

    print("\nSUMMARY over label budgets: test RMSE % of the model selected by validation")
    for f in fracs:
        res_f = results[f]
        mean = lambda n, key: float(np.mean([r[key] for r in res_f[n]]))
        sel = min(trans, key=lambda n: mean(n, "val_rmse_%"))
        print(f"   {int(100 * f):3d} %: {sel:36s} RMSE {mean(sel, 'rmse_%'):.3f} | MAE {mean(sel, 'mae_%'):.3f} | MAPE {mean(sel, 'mape_%'):.3f}")
    return results


# ----------------------------------------------------------------------------------------------
# DIAGNOSTIC: does the laboratory model carry any usable signal for the field?  (no field training of the network at all)
#   1. zero-shot : lab-trained network applied to field snippets (only V and I channels + shared tokens; pack tokens hidden)
#   2. calibrated: same network, only a per-manufacturer linear map  y = a * pred + b  fitted on the labelled field vehicles
#   3. offset-only (= mean predictor) as the reference for 2.
# usage:   dg = lab_diag(Xs, metas, lab)
# ----------------------------------------------------------------------------------------------
def _lab_view_pred(kind, m, d, bs=20000):
    out = []
    n = len(d["y"])
    for a in range(0, n, bs):
        b = {k: v[a:a + bs] for k, v in d.items()}
        seq = b["seq"].clone(); seq[:, :, 2:] = 0.0                  # the lab only has V and I
        ch = b["ch"].clone(); ch[:, 2:] = False
        b = dict(b); b["seq"], b["ch"] = seq, ch
        b["m_pk"], b["f_pk"] = torch.zeros_like(b["m_pk"]), torch.zeros_like(b["f_pk"])   # lab has no pack features
        out.append(_predict(kind, m, b))
    return np.concatenate(out)


def lab_diag(Xs, metas, lab, models=("LSTM", "CNN", "Transformer", "physics-guided transformer"), n_subsets=15, fracs=(0.02, 0.05, 1.0),
             lab_epochs=6, n_lab=100000, drop_anomaly=False, stride=1):
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, drop_anomaly=drop_anomaly)
    pack = list(PACK_COLS)
    n_pack = len(pack)
    rng = np.random.default_rng(0)
    C = prep_field_cache(Xs, metas, sp, stride, rng)
    li = np.sort(rng.choice(len(lab["y"]), size=min(n_lab, len(lab["y"])), replace=False))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl, dom, cell = lab["y"][li].astype(np.float64), lab["domain"][li], lab["cell"][li]
    okl = in_band(Fl)
    cen, med = healthy_curve(Fl, yl, okl)
    ref = lambda v: np.interp(v, cen, med)
    Fl["rho"] = ref(Fl.v_mean.values) / Fl.beta_n.values
    for col in ("beta_n", "b1_n", "b2_n", "rho"):
        Fl.loc[~okl, col] = np.nan
    TR, VA, tes_d, sts = field_tensors(C, ref, pack)
    mu_a = np.mean([C[d]["mu_c"] for d in ds_ids], axis=0)[:2]
    sd_a = np.mean([C[d]["sd_c"] for d in ds_ids], axis=0)[:2]
    st_a = {k: np.mean([st[k] for st in sts], axis=0) for k in sts[0]}
    Lz = ((Lc - mu_a) / sd_a).astype(np.float32)
    lab_in = build_inputs(Lz, [True, True] + [False] * 5, Fl, None, yl, st_a, pack)
    lab_in["chem"] = dom.astype(np.int64)
    trm = cell % 10 != 0
    LTR = _to_t({k: v[trm] for k, v in lab_in.items()})
    LVA = _to_t({k: v[~trm] for k, v in lab_in.items()})

    car_tr = np.concatenate([C[d]["car_tr"] for d in ds_ids]); ds_tr = np.concatenate([np.full(len(C[d]["car_tr"]), d) for d in ds_ids])
    y_tr = np.concatenate([C[d]["y"]["tr"] for d in ds_ids])
    y_te = np.concatenate([C[d]["y"]["te"] for d in ds_ids])
    ds_te = np.concatenate([np.full(len(C[d]["y"]["te"]), d) for d in ds_ids])
    rm = lambda e: 100 * float(np.sqrt(np.mean(e ** 2)))

    out = {}
    print(f"\n{'model':12s} {'lab val':>8s} | zero-shot on field test: {'corr':>6s} {'bias %':>7s} {'RMSE %':>7s} | RMSE % after linear calibration / offset only (mean over subsets)")
    for kind in models:
        torch.manual_seed(0)
        m = _mk(kind, n_pack)
        b = _fit(kind, m, LTR, LVA, [{"params": m.parameters(), "lr": 1e-3}] if kind == "physics-guided transformer" else 1e-3, lab_epochs, 256, 3, 0)
        p_te = np.concatenate([_lab_view_pred(kind, m, tes_d[d]) for d in ds_ids])
        p_tr = _lab_view_pred(kind, m, TR)
        corr = float(np.corrcoef(p_te, y_te)[0, 1])
        bias, zs = 100 * float(np.mean(p_te - y_te)), rm(p_te - y_te)
        res = {"lab_val": 100 * b, "corr": corr, "bias": bias, "zeroshot": zs}
        cal_txt = []
        for f in fracs:
            cal, off = [], []
            for sub in range(1 if f >= 1.0 else n_subsets):
                msk = np.ones(len(car_tr), bool) if f >= 1.0 else pick_mask(car_tr, ds_tr, f, sub, ds_ids)
                pr_c, pr_o = np.zeros(len(y_te)), np.zeros(len(y_te))
                for d in ds_ids:
                    s = msk & (ds_tr == d); t = ds_te == d
                    pr_o[t] = y_tr[s].mean()
                    if np.std(p_tr[s]) > 1e-9 and s.sum() > 5:
                        a1, a0 = np.polyfit(p_tr[s], y_tr[s], 1)
                    else:
                        a1, a0 = 0.0, y_tr[s].mean()
                    pr_c[t] = a0 + a1 * p_te[t]
                cal.append(rm(pr_c - y_te)); off.append(rm(pr_o - y_te))
            res[f] = (float(np.mean(cal)), float(np.mean(off)), float(np.std(cal)))
            cal_txt.append(f"{int(100 * f)}%: {np.mean(cal):.3f}/{np.mean(off):.3f}")
        out[kind] = res
        print(f"{kind:12s} {100 * b:8.2f} |{'':25s}{corr:6.3f} {bias:7.2f} {zs:7.3f} | " + "   ".join(cal_txt), flush=True)
        del m
        torch.cuda.empty_cache()
    print("\nHow to read: corr ~ 0 -> the lab network carries no usable field signal;  calibrated RMSE clearly BELOW the offset-only value"
          "\n(the number after the slash) -> the lab network knows something about field SOH that only needs re-scaling.")
    return out


# ----------------------------------------------------------------------------------------------
# DIAGNOSTIC 2: which LAB relationships hold in the FIELD?  Only the shared physics features (v_mean, beta_n, b1_n, b2_n, rho).
#   A. rank correlation feature <-> SOH in the lab and in each field manufacturer (same sign = the relationship transfers)
#   B. small model (poly-2 ridge) trained on LAB rows only, applied to field: zero-shot and after a linear calibration
#   C. same model trained directly on FIELD rows (reference: what these 5 features can give without any lab)
# usage:   dg2 = lab_diag_shared(Xs, metas, lab)
# ----------------------------------------------------------------------------------------------
def lab_diag_shared(Xs, metas, lab, n_lab=100000, n_subsets=15, drop_anomaly=False, stride=1):
    from scipy.stats import spearmanr
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, drop_anomaly=drop_anomaly)
    rng = np.random.default_rng(0)
    C = prep_field_cache(Xs, metas, sp, stride, rng)
    li = np.sort(rng.choice(len(lab["y"]), size=min(n_lab, len(lab["y"])), replace=False))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl = lab["y"][li].astype(np.float64)
    okl = in_band(Fl)
    cen, med = healthy_curve(Fl, yl, okl)
    ref = lambda v: np.interp(v, cen, med)
    Fl["rho"] = ref(Fl.v_mean.values) / Fl.beta_n.values

    def field_rows(k):
        X, y, ds, car = [], [], [], []
        for d in ds_ids:
            F_ = C[d]["F"][k].copy()
            F_["rho"] = ref(F_.v_mean.values) / F_.beta_n.values
            a = F_[SHARED].values.astype(np.float64)
            ok = np.asarray(C[d]["ib"][k], bool) & np.isfinite(a).all(1)
            X.append(a[ok]); y.append(np.asarray(C[d]["y"][k], np.float64)[ok]); ds.append(np.full(ok.sum(), d))
            car.append(np.asarray(C[d]["car_tr"] if k == "tr" else C[d]["car"])[ok])
        return np.concatenate(X), np.concatenate(y), np.concatenate(ds), np.concatenate(car)

    Xtr, ytr, dtr, ctr = field_rows("tr")
    Xte, yte, dte, _ = field_rows("te")
    al = okl & np.isfinite(Fl[SHARED].values).all(1)
    XL, yL = Fl[SHARED].values[al].astype(np.float64), yl[al]
    print(f"in-band rows: lab {len(yL)} | field train {len(ytr)} | field test {len(yte)}")

    print("\nA. Spearman correlation feature <-> SOH   (same sign in lab and field = relationship transfers)")
    print(f"   {'feature':8s} {'lab':>7s} " + "".join(f"{'field D' + str(d):>10s}" for d in ds_ids))
    for j, nme in enumerate(SHARED):
        r = [spearmanr(XL[:, j], yL)[0]] + [spearmanr(Xtr[dtr == d][:, j], ytr[dtr == d])[0] for d in ds_ids]
        print(f"   {nme:8s} {r[0]:7.3f} " + "".join(f"{x:10.3f}" for x in r[1:]))

    rm = lambda e: 100 * float(np.sqrt(np.mean(e ** 2)))
    mk = lambda cols: make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0))
    sets = {"all 5": list(range(5)), "without rho": [0, 1, 2, 3]}
    off_all = rm(np.concatenate([np.full((dte == d).sum(), ytr[dtr == d].mean()) for d in ds_ids]) - np.concatenate([yte[dte == d] for d in ds_ids]))
    print(f"\nB/C. test RMSE % on the in-band field test rows (offset-only = {off_all:.3f})")
    print(f"   {'features':12s} {'lab-only corr':>13s} {'zero-shot':>10s} | calibrated on field vehicles: 2 %   5 %   100 %  | field-trained model: 2 %   5 %   100 %")
    out = {}
    for nm, cols in sets.items():
        ml = mk(cols).fit(XL[:, cols], yL)
        pte = ml.predict(Xte[:, cols]); ptr = ml.predict(Xtr[:, cols])
        corr = float(np.corrcoef(pte, yte)[0, 1]); zs = rm(pte - yte)
        cal, fld = [], []
        for f in (0.02, 0.05, 1.0):
            c_l, f_l = [], []
            for sub in range(1 if f >= 1.0 else n_subsets):
                msk = np.ones(len(ctr), bool) if f >= 1.0 else pick_mask(ctr, dtr, f, sub, ds_ids)
                pc, pf = np.zeros(len(yte)), np.zeros(len(yte))
                for d in ds_ids:
                    s, t = msk & (dtr == d), dte == d
                    a1, a0 = np.polyfit(ptr[s], ytr[s], 1) if np.std(ptr[s]) > 1e-9 and s.sum() > 5 else (0.0, ytr[s].mean())
                    pc[t] = a0 + a1 * pte[t]
                mf = mk(cols).fit(Xtr[msk][:, cols], ytr[msk])
                pf = mf.predict(Xte[:, cols])
                c_l.append(rm(pc - yte)); f_l.append(rm(pf - yte))
            cal.append(float(np.mean(c_l))); fld.append(float(np.mean(f_l)))
        out[nm] = dict(corr=corr, zeroshot=zs, calibrated=cal, field_trained=fld)
        print(f"   {nm:12s} {corr:13.3f} {zs:10.3f} |{'':30s}" + "  ".join(f"{x:.3f}" for x in cal) + "  |  " + "  ".join(f"{x:.3f}" for x in fld), flush=True)
    print("\nHow to read: same signs in A and a zero-shot / calibrated RMSE clearly below the offset-only value -> the lab relationship"
          "\nbetween these features and SOH carries over;  if the calibrated column is ALSO close to the field-trained column, the lab adds"
          "\nlittle beyond what the field gives, but it does so with no field labels at all (useful in the 2 % regime).")
    return out


# ----------------------------------------------------------------------------------------------
# METHOD: lab-PRIOR ridge on the shared physics features.   (CPU only, seconds)
#   field ridge     : w = argmin ||y - X w||^2 + lam ||w||^2                     (shrinks towards 0 = no lab)
#   lab-prior ridge : w = argmin ||y - X w||^2 + lam ||w - w_lab||^2            (shrinks towards the weights learned on LAB cells)
# Features: v_mean, beta_n, b1_n, b2_n, rho (+ polynomial terms), each domain standardised with its OWN statistics (lab stats / field
# unlabeled-train stats), a free intercept per manufacturer (labelled-subset means).  lam is chosen on the validation vehicles of the
# same label budget (never on test).  Evaluated on the in-band test rows.  Same vehicle subsets as run_bench (pick_mask seeds).
# usage:   pr = lab_prior_ridge(Xs, metas, lab)
# ----------------------------------------------------------------------------------------------
def lab_prior_ridge(Xs, metas, lab, fracs=(0.02, 0.05, 0.10, 1.0), n_subsets=15, degrees=(1, 2), n_lab=100000, control=None,
                    lams=(1e-1, 1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6), drop_anomaly=False, stride=1):
    from scipy import stats as _st
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, drop_anomaly=drop_anomaly)
    rng = np.random.default_rng(0)
    C = prep_field_cache(Xs, metas, sp, stride, rng)
    li = np.sort(rng.choice(len(lab["y"]), size=min(n_lab, len(lab["y"])), replace=False))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl = lab["y"][li].astype(np.float64)
    okl = in_band(Fl)
    cen, med = healthy_curve(Fl, yl, okl)
    ref = lambda v: np.interp(v, cen, med)
    Fl["rho"] = ref(Fl.v_mean.values) / Fl.beta_n.values
    al = okl & np.isfinite(Fl[SHARED].values).all(1)
    XL, yL = Fl[SHARED].values[al].astype(np.float64), yl[al]

    def rows(k):
        X, y, ds, car = [], [], [], []
        ck = {"tr": "car_tr", "va": "car_va", "te": "car"}[k]
        for d in ds_ids:
            F_ = C[d]["F"][k].copy()
            F_["rho"] = ref(F_.v_mean.values) / F_.beta_n.values
            a = F_[SHARED].values.astype(np.float64)
            ok = np.asarray(C[d]["ib"][k], bool) & np.isfinite(a).all(1)
            X.append(a[ok]); y.append(np.asarray(C[d]["y"][k], np.float64)[ok]); ds.append(np.full(ok.sum(), d)); car.append(np.asarray(C[d][ck])[ok])
        return np.concatenate(X), np.concatenate(y), np.concatenate(ds), np.concatenate(car)

    Xtr, ytr, dtr, ctr = rows("tr"); Xva, yva, dva, cva = rows("va"); Xte, yte, dte, _ = rows("te")
    rm = lambda e: 100 * float(np.sqrt(np.mean(e ** 2)))
    out = {}
    for deg in degrees:
        pf = PolynomialFeatures(deg, include_bias=False)
        sL1, sF1 = StandardScaler().fit(XL), StandardScaler().fit(Xtr)
        ZL0, ZF0 = pf.fit_transform(sL1.transform(XL)), pf.transform(sF1.transform(Xtr))
        sL2, sF2 = StandardScaler().fit(ZL0), StandardScaler().fit(ZF0)
        tf = lambda X: sF2.transform(pf.transform(sF1.transform(X)))
        Ztr, Zva, Zte = tf(Xtr), tf(Xva), tf(Xte)
        w_lab = Ridge(alpha=1.0).fit(sL2.transform(ZL0), yL).coef_
        if control == "shuffle":                                  # CONTROL: same weight values, assigned to the wrong features
            w_lab = np.random.default_rng(0).permutation(w_lab)
        elif control == "negate":                                  # CONTROL: opposite direction
            w_lab = -w_lab
        k = Ztr.shape[1]
        print(f"\n=== degree {deg}: {k} features, in-band rows: lab {len(yL)}, field train {len(ytr)}, test {len(yte)} ===")
        print(f"   {'budget':>7s} {'offset':>8s} {'field ridge':>12s} {'lab-prior':>10s} | prior - field: {'diff':>6s} {'SE':>6s} {'wins':>7s} {'p(t)':>7s}")
        for f in fracs:
            R = {"offset": [], "field": [], "prior": []}
            for sub in range(1 if f >= 1.0 else n_subsets):
                mt = np.ones(len(ctr), bool) if f >= 1.0 else pick_mask(ctr, dtr, f, sub, ds_ids)
                mv = np.ones(len(cva), bool) if f >= 1.0 else pick_mask(cva, dva, f, sub + 100, ds_ids)
                zb, yb = {}, {}
                for d in ds_ids:                                   # a labelled vehicle can have no in-band row: fall back to all train rows of d
                    s_ = mt & (dtr == d)
                    if s_.sum() == 0:
                        s_ = dtr == d
                    zb[d], yb[d] = Ztr[s_].mean(0), ytr[s_].mean()
                Xc = Ztr[mt] - np.stack([zb[d] for d in dtr[mt]]); yc = ytr[mt] - np.array([yb[d] for d in dtr[mt]])
                A, b = Xc.T @ Xc, Xc.T @ yc
                pred = lambda Z, ds, w: np.array([yb[d] for d in ds]) + (Z - np.stack([zb[d] for d in ds])) @ w
                best = {}
                for name, tgt in (("field", np.zeros(k)), ("prior", w_lab)):
                    bl, bw = 1e18, None
                    for lam in lams:
                        w = np.linalg.solve(A + lam * np.eye(k), b + lam * tgt)
                        v = rm(pred(Zva[mv], dva[mv], w) - yva[mv])
                        if v < bl:
                            bl, bw = v, w
                    best[name] = bw
                R["offset"].append(rm(np.array([yb[d] for d in dte]) - yte))
                R["field"].append(rm(pred(Zte, dte, best["field"]) - yte))
                R["prior"].append(rm(pred(Zte, dte, best["prior"]) - yte))
            o, fl, pr = (np.array(R[x]) for x in ("offset", "field", "prior"))
            d_ = fl - pr
            if len(d_) > 1:
                se = d_.std(ddof=1) / np.sqrt(len(d_)); p = _st.ttest_rel(fl, pr, alternative="greater").pvalue
                tail = f"{d_.mean():6.3f} {se:6.3f} {int((d_ > 0).sum()):3d}/{len(d_):<3d} {p:7.4f}"
            else:
                tail = f"{d_.mean():6.3f}      -       -       -"
            print(f"   {int(100 * f):6d}% {o.mean():8.3f} {fl.mean():12.3f} {pr.mean():10.3f} |                {tail}", flush=True)
            out[(deg, f)] = dict(offset=o, field=fl, prior=pr)
    print("\nHow to read: 'prior - field' > 0 means the lab-prior ridge beats the same ridge without the lab (positive = lab helps).")
    return out


# ----------------------------------------------------------------------------------------------
# WHY is a test snippet out of band?   codes (same row order as run_bench's test rows / _data):
#   0 in band | 1 v_mean < 3.75 V | 2 v_mean >= 4.10 V | 3 v_mean in band but slope invalid (rise < 5 mV or slope <= 0)
# usage:   reason, ds, vmean = oob_reasons(Xs, metas)
# ----------------------------------------------------------------------------------------------
def oob_reasons(Xs, metas, drop_anomaly=False, stride=1):
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, drop_anomaly=drop_anomaly)
    C = prep_field_cache(Xs, metas, sp, stride, np.random.default_rng(0))
    code, dsv, vm = [], [], []
    for d in ds_ids:
        F_ = C[d]["F"]["te"]
        v = F_.v_mean.values
        c = np.zeros(len(F_), int)
        c[v < BAND[0]] = 1
        c[v >= BAND[1]] = 2
        c[(c == 0) & F_.beta_n.isna().values] = 3
        code.append(c); dsv.append(np.full(len(F_), d)); vm.append(v)
    return np.concatenate(code), np.concatenate(dsv), np.concatenate(vm)


# ----------------------------------------------------------------------------------------------
# DIAGNOSTIC 3: does the lab-trained network carry field signal INSIDE a voltage bin?   (+ optional position matching)
#   match=False : lab snippets as they are          match=True : lab snippets re-sampled so that their mean-voltage histogram equals the
#   histogram of the UNLABELED field training snippets (no labels, no test data involved)
#   per bin and per model: zero-shot corr, and RMSE after a per-manufacturer linear calibration on the labelled field vehicles vs the
#   per-bin offset-only reference (the number after the slash)
# usage:   dg3 = lab_diag_bins(Xs, metas, lab, match=False);   dg3m = lab_diag_bins(Xs, metas, lab, match=True)
# ----------------------------------------------------------------------------------------------
def lab_diag_bins(Xs, metas, lab, match=False, models=("LSTM", "CNN", "Transformer", "physics-guided transformer"), n_subsets=15, fracs=(0.02, 1.0),
                  lab_epochs=6, n_lab=100000, drop_anomaly=False, stride=1, edges=(0.0, 3.75, 3.90, 4.10, 9.0)):
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, drop_anomaly=drop_anomaly)
    pack = list(PACK_COLS)
    n_pack = len(pack)
    rng = np.random.default_rng(0)
    C = prep_field_cache(Xs, metas, sp, stride, rng)
    li = np.sort(rng.choice(len(lab["y"]), size=min(n_lab, len(lab["y"])), replace=False))
    Lc = lab_channels(lab, li)
    vm_lab = Lc[:, :, 0].mean(1)
    vm_ftr = np.concatenate([C[d]["F"]["tr"].v_mean.values for d in ds_ids])
    eb = np.asarray(edges)
    if match:                                                      # importance resampling of the lab snippets by voltage bin
        pl = np.histogram(vm_lab, eb)[0] / len(vm_lab)
        pf = np.histogram(vm_ftr, eb)[0] / len(vm_ftr)
        w = (pf / np.maximum(pl, 1e-9))[np.clip(np.digitize(vm_lab, eb) - 1, 0, len(eb) - 2)]
        sel = np.random.default_rng(1).choice(len(li), size=len(li), replace=True, p=w / w.sum())
        li, Lc = li[sel], Lc[sel]
        vm_lab = Lc[:, :, 0].mean(1)
    print("mean-voltage share per bin  | lab: " + " ".join(f"{100 * np.mean((vm_lab >= a) & (vm_lab < b)):5.1f}%" for a, b in zip(eb[:-1], eb[1:])) +
          "  | field train: " + " ".join(f"{100 * np.mean((vm_ftr >= a) & (vm_ftr < b)):5.1f}%" for a, b in zip(eb[:-1], eb[1:])), flush=True)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl, dom, cell = lab["y"][li].astype(np.float64), lab["domain"][li], lab["cell"][li]
    okl = in_band(Fl)
    cen, med = healthy_curve(Fl, yl, okl)
    ref = lambda v: np.interp(v, cen, med)
    Fl["rho"] = ref(Fl.v_mean.values) / Fl.beta_n.values
    for col in ("beta_n", "b1_n", "b2_n", "rho"):
        Fl.loc[~okl, col] = np.nan
    TR, VA, tes_d, sts = field_tensors(C, ref, pack)
    mu_a = np.mean([C[d]["mu_c"] for d in ds_ids], axis=0)[:2]
    sd_a = np.mean([C[d]["sd_c"] for d in ds_ids], axis=0)[:2]
    st_a = {k: np.mean([st[k] for st in sts], axis=0) for k in sts[0]}
    Lz = ((Lc - mu_a) / sd_a).astype(np.float32)
    lab_in = build_inputs(Lz, [True, True] + [False] * 5, Fl, None, yl, st_a, pack)
    lab_in["chem"] = dom.astype(np.int64)
    trm = cell % 10 != 0
    LTR = _to_t({k: v[trm] for k, v in lab_in.items()})
    LVA = _to_t({k: v[~trm] for k, v in lab_in.items()})

    car_tr = np.concatenate([C[d]["car_tr"] for d in ds_ids]); ds_tr = np.concatenate([np.full(len(C[d]["car_tr"]), d) for d in ds_ids])
    y_tr = np.concatenate([C[d]["y"]["tr"] for d in ds_ids])
    y_te = np.concatenate([C[d]["y"]["te"] for d in ds_ids])
    ds_te = np.concatenate([np.full(len(C[d]["y"]["te"]), d) for d in ds_ids])
    vm_te = np.concatenate([C[d]["F"]["te"].v_mean.values for d in ds_ids])
    rm = lambda e: 100 * float(np.sqrt(np.mean(e ** 2)))
    nb = len(eb) - 1
    bname = [f"{a:g}-{b:g} V" if b < 9 else f">={a:g} V" for a, b in zip(eb[:-1], eb[1:])]
    bname[0] = f"<{eb[1]:g} V"
    out = {}
    print(f"\n{'model':12s} {'bin':12s} {'share':>6s} {'corr':>6s} | calibrated / offset-only RMSE %:  " + "   ".join(f"{int(100 * f)}% labels" for f in fracs))
    for kind in models:
        torch.manual_seed(0)
        m = _mk(kind, n_pack)
        b = _fit(kind, m, LTR, LVA, [{"params": m.parameters(), "lr": 1e-3}] if kind == "physics-guided transformer" else 1e-3, lab_epochs, 256, 3, 0)
        p_te = np.concatenate([_lab_view_pred(kind, m, tes_d[d]) for d in ds_ids])
        p_tr = _lab_view_pred(kind, m, TR)
        for k in range(nb):
            ttb = (vm_te >= eb[k]) & (vm_te < eb[k + 1])
            tb = np.concatenate([vm_ftr >= eb[k]]) & (vm_ftr < eb[k + 1])
            corr = float(np.corrcoef(p_te[ttb], y_te[ttb])[0, 1])
            txt = []
            for f in fracs:
                cal, off = [], []
                for sub in range(1 if f >= 1.0 else n_subsets):
                    msk = np.ones(len(car_tr), bool) if f >= 1.0 else pick_mask(car_tr, ds_tr, f, sub, ds_ids)
                    pc, po, yy = [], [], []
                    for d in ds_ids:
                        s = msk & (ds_tr == d) & tb; t = ttb & (ds_te == d)
                        if t.sum() == 0:
                            continue
                        if s.sum() < 30:                           # too few labelled in-bin rows: offset from all labelled rows of d
                            s2 = msk & (ds_tr == d)
                            a1, a0 = 0.0, y_tr[s2].mean(); o = y_tr[s2].mean()
                        else:
                            a1, a0 = np.polyfit(p_tr[s], y_tr[s], 1) if np.std(p_tr[s]) > 1e-9 else (0.0, y_tr[s].mean()); o = y_tr[s].mean()
                        pc.append(a0 + a1 * p_te[t]); po.append(np.full(t.sum(), o)); yy.append(y_te[t])
                    yy = np.concatenate(yy)
                    cal.append(rm(np.concatenate(pc) - yy)); off.append(rm(np.concatenate(po) - yy))
                txt.append(f"{np.mean(cal):.3f}/{np.mean(off):.3f}")
            out[(kind, bname[k])] = dict(corr=corr, share=float(ttb.mean()), res=txt)
            print(f"{kind:12s} {bname[k]:12s} {100 * ttb.mean():5.1f}% {corr:6.3f} |{'':36s}" + "      ".join(txt), flush=True)
        del m
        torch.cuda.empty_cache()
    return out


# ----------------------------------------------------------------------------------------------
# TEST: lab "reference" ensemble inside the SOH-window bin.
#   core bin (3.75 <= mean V < 3.90): prediction = (1-w) * field-only physics-guided transformer + w * lab-trained physics-guided transformer after a per-manufacturer linear
#   calibration on the labelled field vehicles of the same subset (zero field training of the lab network).  Everything else: field-only.
#   w is fixed BEFORE looking at test (primary 0.5); 0.25 / 0.75 are shown as sensitivity.  The field-only predictions come from the
#   saved run_bench pickles (same subsets / seeds), so the comparison is paired.
# usage:   te = lab_reference_ens(Xs, metas, lab, runs=[(0.02, "./outputs/rb_free_2pct15.pkl"), (1.0, "./outputs/rb_free_100x3.pkl")])
# ----------------------------------------------------------------------------------------------
def lab_reference_ens(Xs, metas, lab, runs, ws=(0.5, 0.25, 0.75), lab_epochs=6, n_lab=100000, drop_anomaly=False, stride=1, core=(3.75, 3.90)):
    import pickle as _pk
    from scipy import stats as _st
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, drop_anomaly=drop_anomaly)
    pack = list(PACK_COLS); n_pack = len(pack)
    rng = np.random.default_rng(0)
    C = prep_field_cache(Xs, metas, sp, stride, rng)
    li = np.sort(rng.choice(len(lab["y"]), size=min(n_lab, len(lab["y"])), replace=False))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl, dom, cell = lab["y"][li].astype(np.float64), lab["domain"][li], lab["cell"][li]
    okl = in_band(Fl)
    cen, med = healthy_curve(Fl, yl, okl)
    ref = lambda v: np.interp(v, cen, med)
    Fl["rho"] = ref(Fl.v_mean.values) / Fl.beta_n.values
    for col in ("beta_n", "b1_n", "b2_n", "rho"):
        Fl.loc[~okl, col] = np.nan
    TR, VA, tes_d, sts = field_tensors(C, ref, pack)
    mu_a = np.mean([C[d]["mu_c"] for d in ds_ids], axis=0)[:2]
    sd_a = np.mean([C[d]["sd_c"] for d in ds_ids], axis=0)[:2]
    st_a = {k: np.mean([st[k] for st in sts], axis=0) for k in sts[0]}
    Lz = ((Lc - mu_a) / sd_a).astype(np.float32)
    lab_in = build_inputs(Lz, [True, True] + [False] * 5, Fl, None, yl, st_a, pack)
    lab_in["chem"] = dom.astype(np.int64)
    trm = cell % 10 != 0
    LTR = _to_t({k: v[trm] for k, v in lab_in.items()}); LVA = _to_t({k: v[~trm] for k, v in lab_in.items()})
    torch.manual_seed(0)
    m = _mk("physics-guided transformer", n_pack)
    _fit("physics-guided transformer", m, LTR, LVA, [{"params": m.parameters(), "lr": 1e-3}], lab_epochs, 256, 3, 0)
    p_te = np.concatenate([_lab_view_pred("physics-guided transformer", m, tes_d[d]) for d in ds_ids]); p_tr = _lab_view_pred("physics-guided transformer", m, TR)
    car_tr = np.concatenate([C[d]["car_tr"] for d in ds_ids]); ds_tr = np.concatenate([np.full(len(C[d]["car_tr"]), d) for d in ds_ids])
    y_tr = np.concatenate([C[d]["y"]["tr"] for d in ds_ids])
    ds_te = np.concatenate([np.full(len(C[d]["y"]["te"]), d) for d in ds_ids])
    vm_te = np.concatenate([C[d]["F"]["te"].v_mean.values for d in ds_ids]); vm_tr = np.concatenate([C[d]["F"]["tr"].v_mean.values for d in ds_ids])
    core_te = (vm_te >= core[0]) & (vm_te < core[1]); core_tr = (vm_tr >= core[0]) & (vm_tr < core[1])
    rm = lambda e: 100 * float(np.sqrt(np.mean(e ** 2)))
    out = {}
    for frac, path in runs:
        D = _pk.load(open(path, "rb"))[frac]["_data"]; y = D["y"]; fo = D["preds"]["physics-guided transformer | field only"]
        assert len(y) == len(vm_te), (len(y), len(vm_te))
        res = {w: {"all": [], "core": []} for w in ws}; base = {"all": [], "core": []}; labcal = []
        for r_i, pf in enumerate(fo):
            sub = r_i if frac < 1.0 else 0
            msk = np.ones(len(car_tr), bool) if frac >= 1.0 else pick_mask(car_tr, ds_tr, frac, sub, ds_ids)
            lc = pf.copy()
            ok = np.zeros(len(y), bool)
            for d in ds_ids:
                s = msk & (ds_tr == d) & core_tr; t = core_te & (ds_te == d)
                if s.sum() < 30 or np.std(p_tr[s]) < 1e-9 or t.sum() == 0:
                    continue
                a1, a0 = np.polyfit(p_tr[s], y_tr[s], 1)
                lc[t] = a0 + a1 * p_te[t]; ok |= t
            base["all"].append(rm(pf - y)); base["core"].append(rm(pf[core_te] - y[core_te])); labcal.append(rm(lc[core_te] - y[core_te]))
            for w in ws:
                e = pf.copy(); e[ok] = (1 - w) * pf[ok] + w * lc[ok]
                res[w]["all"].append(rm(e - y)); res[w]["core"].append(rm(e[core_te] - y[core_te]))
        print(f"\n=== {int(100 * frac)} % labels, {len(fo)} run(s): physics-guided transformer field-only vs field-only + lab reference inside {core[0]}-{core[1]} V ===")
        print(f"   field only            all {np.mean(base['all']):.3f} | core {np.mean(base['core']):.3f}      (lab calibrated alone, core: {np.mean(labcal):.3f})")
        for w in ws:
            da, dc = np.array(base["all"]) - np.array(res[w]["all"]), np.array(base["core"]) - np.array(res[w]["core"])
            pa = _st.ttest_rel(base["all"], res[w]["all"], alternative="greater").pvalue if len(da) > 2 else float("nan")
            pc = _st.ttest_rel(base["core"], res[w]["core"], alternative="greater").pvalue if len(dc) > 2 else float("nan")
            print(f"   w = {w:4.2f}{' (primary)' if w == ws[0] else '          '}  all {np.mean(res[w]['all']):.3f} ({da.mean():+.3f}, {int((da > 0).sum())}/{len(da)}, p={pa:.4f}) | "
                  f"core {np.mean(res[w]['core']):.3f} ({dc.mean():+.3f}, {int((dc > 0).sum())}/{len(dc)}, p={pc:.4f})")
        out[frac] = dict(base=base, res=res, labcal=labcal)
    return out



# ===================== run_bench_coral =====================
def run_bench_coral(Xs, metas, lab, fracs=(0.07, 0.21, 1.0), n_subsets=15, models=("physics-guided transformer",),
                    use_mileage=False, seed0=42, epochs=20, bs=512, patience=5, n_lab=100000, align_w=1.0, stride=1,
                    drop_anomaly=False, full_seeds=3, split_seed=0):
    """Clean comparison: every model is trained ONCE with joint laboratory + field training and the CORAL loss
    (no field-only runs, no other transfer methods).  Same data, split, label budgets, seeds and early stopping as run_bench."""
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, seed=split_seed, drop_anomaly=drop_anomaly)
    pack = list(PACK_COLS) + (["mileage"] if use_mileage else [])
    n_pack = len(pack)
    rng = np.random.default_rng(0)
    C = prep_field_cache(Xs, metas, sp, stride, rng)

    # ---- laboratory side: all three chemistries (V, I only), healthy slope reference rho ----
    li = np.sort(rng.choice(len(lab["y"]), size=min(n_lab, len(lab["y"])), replace=False))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl, dom, cell = lab["y"][li].astype(np.float64), lab["domain"][li], lab["cell"][li]
    okl = in_band(Fl)
    cen, med = healthy_curve(Fl, yl, okl)
    ref = lambda v: np.interp(v, cen, med)
    Fl["rho"] = ref(Fl.v_mean.values) / Fl.beta_n.values
    for col in ("beta_n", "b1_n", "b2_n", "rho"):
        Fl.loc[~okl, col] = np.nan
    print(f"lab: {len(li)} snippets of {len(np.unique(cell))} cells | healthy slope curve {np.round(med, 3).tolist()}", flush=True)

    TR, VA, tes_d, sts = field_tensors(C, ref, pack)
    tes = [tes_d[d] for d in ds_ids]
    mu_a = np.mean([C[d]["mu_c"] for d in ds_ids], axis=0)[:2]
    sd_a = np.mean([C[d]["sd_c"] for d in ds_ids], axis=0)[:2]
    st_a = {k: np.mean([st[k] for st in sts], axis=0) for k in sts[0]}
    Lz = ((Lc - mu_a) / sd_a).astype(np.float32)
    lab_in = build_inputs(Lz, [True, True] + [False] * 5, Fl, None, yl, st_a, pack)
    lab_in["chem"] = dom.astype(np.int64)
    trm = cell % 10 != 0
    LTR_np = {k: v[trm] for k, v in lab_in.items()}
    LTR = _to_t(LTR_np)                                            # all lab snippets used for training (labels used)

    # ---- bookkeeping ----
    car_tr = np.concatenate([C[d]["car_tr"] for d in ds_ids]); ds_tr = np.concatenate([np.full(len(C[d]["car_tr"]), d) for d in ds_ids])
    car_va = np.concatenate([C[d]["car_va"] for d in ds_ids]); ds_va = np.concatenate([np.full(len(C[d]["car_va"]), d) for d in ds_ids])
    y_tr = np.concatenate([C[d]["y"]["tr"] for d in ds_ids]); y_va = np.concatenate([C[d]["y"]["va"] for d in ds_ids])
    y_all = np.concatenate([C[d]["y"]["te"] for d in ds_ids])
    q_all = np.concatenate([np.full(len(C[d]["y"]["te"]), C[d]["q"]) for d in ds_ids])
    seg_all = np.concatenate([C[d]["seg"] for d in ds_ids]); car_all = np.concatenate([C[d]["car"] for d in ds_ids])
    ib_all = np.concatenate([C[d]["ib"]["te"] for d in ds_ids])
    ds_all = np.concatenate([np.full(len(C[d]["y"]["te"]), d) for d in ds_ids])
    te_sizes = [len(C[d]["y"]["te"]) for d in ds_ids]; va_sizes = [len(C[d]["y"]["va"]) for d in ds_ids]

    names = ["mean predictor"] + [f"{k} | CORAL" for k in models]
    results = {}
    for f in fracs:
        preds = {n: [] for n in names}
        vpred = {n: [] for n in names}
        n_sub = full_seeds if f >= 1.0 else n_subsets          # at 100 % only the seed changes (same vehicles)
        t_f = time.time()
        for sub in range(n_sub):
            if f >= 1.0:
                mtr = np.ones(len(car_tr), bool); TRs, VAs = TR, VA
            else:
                mtr = pick_mask(car_tr, ds_tr, f, sub, ds_ids)
                mva = pick_mask(car_va, ds_va, f, sub + 100, ds_ids)
                TRs, VAs = _sub(TR, mtr), _sub(VA, mva)
            same_pool = f >= 1.0                                   # the unlabeled field pool = all TRAIN-vehicle snippets
            bs_f, seed = (bs if f >= 0.5 else 128), seed0 + sub
            ps_te, ps_va = [], []
            for i, d in enumerate(ds_ids):
                msk = mtr & (ds_tr == d)
                ps_te.append(np.full(te_sizes[i], y_tr[msk].mean())); ps_va.append(np.full(va_sizes[i], y_tr[msk].mean()))
            preds["mean predictor"].append(np.concatenate(ps_te)); vpred["mean predictor"].append(np.concatenate(ps_va))
            for kind in models:
                t0 = time.time()
                m = _train_da(kind, "CORAL", LTR, TR, TRs, VAs, same_pool, n_pack, seed, epochs, bs_f, patience, align_w)
                preds[f"{kind} | CORAL"].append(_predict_many(kind, m, tes))
                vpred[f"{kind} | CORAL"].append(_predict(kind, m, VA))
                del m
                torch.cuda.empty_cache()
                print(f"  {int(100 * f)} % | subset {sub + 1}/{n_sub} | {kind} + CORAL done ({time.time() - t0:.0f}s)", flush=True)
            if f < 1.0:
                del TRs, VAs

        res_f = {n: [] for n in names}
        for n in names:
            for P, Pv in zip(preds[n], vpred[n]):
                r = _agg(P, y_all, q_all, seg_all)
                r["val_rmse_%"] = 100.0 * float(np.sqrt(np.mean((Pv - y_va) ** 2)))
                res_f[n].append(r)
        res_f["_data"] = dict(y=y_all, q=q_all, car=car_all, ds=ds_all, ib=ib_all, preds=preds)
        results[f] = res_f
        mean = lambda n, key: float(np.mean([r[key] for r in res_f[n]]))
        print(f"\n=== {int(100 * f)} % of the labeled field vehicles, {n_sub} subset(s), {len(y_all)} test snippets, "
              f"split_seed {split_seed} ({time.time() - t_f:.0f}s) ===")
        print(f"   {'model (CORAL)':22s} {'RMSE %':>8s} {'MAE %':>8s} {'MAPE %':>8s} {'RMSE Ah':>9s}")
        for n in names:
            print(f"   {n.replace(' | CORAL', ''):22s} {mean(n, 'rmse_%'):8.3f} {mean(n, 'mae_%'):8.3f} {mean(n, 'mape_%'):8.3f} {mean(n, 'rmse_Ah'):9.3f}", flush=True)
    return results



# =====================================================================================
# ============================  REVISION RUNS (everything below is new)  ===============
# =====================================================================================
# What this cell does (all with the protocol of the main comparison: joint lab + field training, CORAL weight 1, vehicle-disjoint splits
# 100 / 101 / 102, label budgets 1, 3 and 14 vehicles, early stopping on the field validation RMSE, seeds seed0 + subset):
#
#   transfer  : physics-guided transformer field-only (no lab data, no rho) | field-only + rho (lab-derived reference feature, but no lab training)
#               | joint lab + field training WITHOUT CORAL.   (compare with the CORAL results of the main comparison)
#   loss      : the three baselines trained with the Gaussian NLL (same loss as physics-guided transformer)
#   fieldbase : the three baselines trained on the FIELD data only (no laboratory data, no CORAL), with MSE and with NLL
#   capacity  : the three baselines widened to about the size of physics-guided transformer (73 922 parameters), with the squared error and with the NLL
#   ablate    : token ablation RETRAINED with the tokens hidden in training AND testing (the old ablation hid them only at test time),
#               plus  no dSOC | no dQ | no dSOC + dQ | no SOC information at all
#   valsens   : physics-guided transformer with other validation vehicles for early stopping (budgets 1 and 3)
#   fewsess   : very few labels: k = 5 / 20 / 100 charging sessions of ONE vehicle (+ k validation sessions): field-only vs joint, with and without CORAL,
#               and with the NCM lab snippets matched to the field conditions
#   consist   : segment-consistency loss on the snippets of all training vehicles (labeled or not): field-only + consistency, joint + CORAL + consistency
#   labsel    : ways to get more out of the laboratory data: a separate output head for the laboratory batches (shared encoder), NCM cells only
#               (+ NCM healthy slope), NCM cells matched to the temperature / C-rate of the
#               vehicles, pretrain-then-fine-tune, smaller laboratory loss weight
#   qref      : Q_ref computed from the labeled training vehicles only (budgets 1 and 3)
#   labbias   : shared head + a separate learned offset for the laboratory batches (NCM laboratory cells only)
#   fieldref  : rho built from the median slope of the unlabeled TRAINING vehicles (no laboratory data in the reference): field-only and joint arms
#
# HOW TO RUN
#   1. Paste this WHOLE file into ONE cell (it contains the old code as well).  It prints a few lines and then starts.
#   2. First set QUICK = True (about 15 minutes, one split, one epoch per model) to check that every arm runs.  Then QUICK = False.
#   3. Finished (experiment, split) pairs are saved to ./outputs/rev_<exp>_full_s<split>.pkl and skipped when you run the cell again.
#   4. RUN_LIST says which experiments run.  Order of importance: transfer, loss, ablate, capacity, valsens, qref.
# =====================================================================================
import os, pickle, time, math, copy
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

# BENEFIT RUN: only the experiments that try to make the laboratory data useful (split 100 first).
# QUICK=1 python REVISION_BENEFIT.py   -> short check that every arm runs;   python REVISION_BENEFIT.py   -> real run
QUICK = os.environ.get("QUICK", "0") == "1"
RUN_LIST = os.environ.get("RUN_LIST", "fewsess,labsel").split(",")
SPLITS_R = tuple(int(x) for x in os.environ.get("SPLITS", "100").split(","))
PINN_W = 0.03                      # weight of the physics term of the Transformer + physics loss baseline (as in the main comparison)
BASE_PHYS = True                   # baselines get the 5 physics features next to the 8 pack features (13 inputs), as in the main comparison

_ABL_FULL = dict(phys=True, pack=True, chan=True, rho=True, nll=True, hide_pk=[], hide_ch=[])
ABL.update(_ABL_FULL)
_RHO_I = SHARED.index("rho")


# ----------------------------------------------------------------------------------------------
# 1. token hiding that acts in TRAINING and in PREDICTION (the old _feat ignored the ablation switches)
# ----------------------------------------------------------------------------------------------
def _masks(d, idx):
    """(channel mask, physics mask, pack mask) of the batch idx after applying the ablation switches ABL."""
    m_sh, m_pk, ch = d["m_sh"][idx], d["m_pk"][idx], d["ch"][idx]
    if not ABL["phys"]:
        m_sh = torch.zeros_like(m_sh)
    elif not ABL["rho"]:
        m_sh = m_sh.clone(); m_sh[:, _RHO_I] = False
    if not ABL["pack"]:
        m_pk = torch.zeros_like(m_pk)
    elif ABL["hide_pk"]:
        m_pk = m_pk.clone()
        for c in ABL["hide_pk"]:
            m_pk[:, PACK_COLS.index(c)] = False
    if not ABL["chan"]:
        ch = torch.zeros_like(ch)
    elif ABL["hide_ch"]:
        ch = ch.clone()
        for i in ABL["hide_ch"]:
            ch[:, i] = False
    return ch, m_sh, m_pk


def _fwd(m, d, idx):
    ch, m_sh, m_pk = _masks(d, idx)
    return m(d["seq"][idx], d["f_sh"][idx], d["f_pk"][idx], ch, m_sh, m_pk)


# ----------------------------------------------------------------------------------------------
# 2. baselines: original sizes, Gaussian-NLL heads, and widened versions of about the size of physics-guided transformer
#    kind = "physics-guided transformer" | "<base>" | "<base>/<flags>"   with base in CNN+LSTM, CNN, PINN (= Transformer + physics loss)
#    and flags joined by "+": "NLL" (two outputs, Gaussian NLL), "W" (width scaled to about 73 922 parameters)
# ----------------------------------------------------------------------------------------------
class SeqBaselineCL(nn.Module):
    """CNN (2 conv layers, kernel 5) -> LSTM(32) -> last hidden state, concatenated with the scalar-feature encoder -> head (as in the main comparison)."""
    def __init__(self, n_ch=7, n_sc=13):
        super().__init__()
        self.kind = "CNN+LSTM"
        self.cnn = nn.Sequential(nn.Conv1d(n_ch, 32, 5, padding=2), nn.ReLU(), nn.Conv1d(32, 32, 5, padding=2), nn.ReLU())
        self.rnn = nn.LSTM(32, 32, num_layers=1, batch_first=True)
        self.scal = nn.Sequential(nn.Linear(n_sc, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def encode(self, seq):
        return self.rnn(self.cnn(seq.transpose(1, 2)).transpose(1, 2))[0][:, -1]


class WideNet(nn.Module):
    """Same three architectures with every width 32 -> W (feed-forward and head 64 -> 2W). out = 1 (mean) or 2 (mean, log-variance)."""
    def __init__(self, base, W, n_sc, out, n_ch=7, T=128):
        super().__init__()
        self.kind = base
        if base in ("CNN", "CNN+LSTM"):
            self.cnn = nn.Sequential(nn.Conv1d(n_ch, W, 5, padding=2), nn.ReLU(), nn.Conv1d(W, W, 5, padding=2), nn.ReLU())
            if base == "CNN+LSTM":
                self.rnn = nn.LSTM(W, W, num_layers=1, batch_first=True)
        else:
            self.inp = nn.Linear(n_ch, W)
            self.pos = nn.Parameter(torch.zeros(1, T, W))
            layer = nn.TransformerEncoderLayer(W, 4, 2 * W, dropout=0.1, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.scal = nn.Sequential(nn.Linear(n_sc, W), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * W, 2 * W), nn.ReLU(), nn.Dropout(0.1), nn.Linear(2 * W, out))

    def encode(self, seq):
        if self.kind == "CNN":
            return self.cnn(seq.transpose(1, 2)).mean(-1)
        if self.kind == "CNN+LSTM":
            return self.rnn(self.cnn(seq.transpose(1, 2)).transpose(1, 2))[0][:, -1]
        return self.enc(self.inp(seq) + self.pos).mean(1)


class SnippetPhysicsGuidedTransformer(nn.Module):
    """physics-regularized transformer: the snippet is first read by a PINN-style TIME Transformer (7 channels -> linear -> + learned position -> 1 Transformer layer -> mean over time ->
    ONE snippet token); this token, the 5 physics tokens, the pack tokens (+ mileage) and a CLS token go into the token Transformer (2 layers, 4 heads, as in physics-guided transformer).
    Absent tokens (laboratory: no pack features / no mileage / only 2 channels) are masked exactly as in physics-guided transformer.  Same forward() signature as PhysicsGuidedTransformer.
    The PINN physics term (1 - Pearson(prediction, rho), weight PINN_W) is added to the loss in _feat/_sup (kind 'PP'); kind 'PP/noPL' leaves it out."""
    def __init__(self, n_ch=7, n_shared=5, n_pack=8, d=64, heads=4, layers=2, wt=32, T=128):
        super().__init__()
        self.t_in = nn.Linear(n_ch, wt)
        self.t_pos = nn.Parameter(torch.zeros(1, T, wt))
        t_layer = nn.TransformerEncoderLayer(wt, 4, 2 * wt, dropout=0.1, batch_first=True, norm_first=True)
        self.t_enc = nn.TransformerEncoder(t_layer, 1, enable_nested_tensor=False)
        self.t_norm = nn.LayerNorm(wt)
        self.t_proj = nn.Linear(wt, d)
        self.t_emb = nn.Parameter(torch.randn(d) * 0.02)
        self.w_sh = nn.Parameter(torch.randn(n_shared, d) * 0.1); self.b_sh = nn.Parameter(torch.zeros(n_shared, d))
        self.w_pk = nn.Parameter(torch.randn(n_pack, d) * 0.1); self.b_pk = nn.Parameter(torch.zeros(n_pack, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))

    def feat(self, seq, f_sh, f_pk, ch, m_sh, m_pk):
        B = seq.shape[0]
        x = seq * ch.unsqueeze(1).to(seq.dtype)                                   # absent / hidden channels -> 0
        h = self.t_enc(self.t_in(x) + self.t_pos)
        st = self.t_proj(self.t_norm(h.mean(1))) + self.t_emb                      # the snippet token
        tok = torch.cat([self.cls.expand(B, -1, -1), st.unsqueeze(1),
                         f_sh.unsqueeze(-1) * self.w_sh + self.b_sh,
                         f_pk.unsqueeze(-1) * self.w_pk + self.b_pk], dim=1)
        ones = torch.ones(B, 1, dtype=torch.bool, device=seq.device)
        present = torch.cat([ones, ones, m_sh, m_pk], dim=1)
        return self.enc(tok, src_key_padding_mask=~present)[:, 0]

    def forward(self, seq, f_sh, f_pk, ch, m_sh, m_pk):
        o = self.head(self.feat(seq, f_sh, f_pk, ch, m_sh, m_pk))
        return o[:, 0], o[:, 1].clamp(-6.0, 3.0)


_PP_D = {}


def _pp_dim(n_pack, target=73922):
    """Token width d (multiple of 4) whose physics-regularized transformer has the parameter count closest to physics-guided transformer's 73 922 (time encoder width fixed to 32)."""
    if n_pack not in _PP_D:
        best = None
        for dd in range(32, 129, 4):
            n = sum(p.numel() for p in SnippetPhysicsGuidedTransformer(n_pack=n_pack, d=dd).parameters())
            if best is None or abs(n - target) < best[0]:
                best = (abs(n - target), dd, n)
        _PP_D[n_pack] = best[1]
        print(f"   physics-regularized transformer (n_pack={n_pack}): token width d = {best[1]}, {best[2]} parameters (physics-guided transformer: {target})", flush=True)
    return _PP_D[n_pack]


def _is_pp_transformer(kind):
    return kind.startswith("PP")


def _spec(kind):
    """-> (base, wide, nll)"""
    if kind == "physics-guided transformer":
        return "Proposed method", False, False
    base, _, flags = kind.partition("/")
    fl = set(flags.split("+")) if flags else set()
    assert base in ("CNN+LSTM", "CNN", "PINN") and fl <= {"NLL", "W"}, kind
    return base, "W" in fl, "NLL" in fl


_WIDTH = {}


def _width(base, n_sc, out, target=73922):
    """Width W (multiple of 4) whose parameter count is closest to the target (physics-guided transformer: 73 922)."""
    key = (base, n_sc, out)
    if key not in _WIDTH:
        best = None
        for W in range(32, 401, 4):
            n = sum(p.numel() for p in WideNet(base, W, n_sc, out).parameters())
            if best is None or abs(n - target) < best[0]:
                best = (abs(n - target), W, n)
        _WIDTH[key] = best[1]
        print(f"   width of {base} (out={out}): W = {best[1]}, {best[2]} parameters (physics-guided transformer: {target})", flush=True)
    return _WIDTH[key]


def _mk(kind, n_pack):
    if kind == "physics-guided transformer":
        return PhysicsGuidedTransformer(n_pack=n_pack).to(dev)
    if _is_pp_transformer(kind):
        return SnippetPhysicsGuidedTransformer(n_pack=n_pack, d=_pp_dim(n_pack)).to(dev)
    base, wide, nll = _spec(kind)
    n_sc = n_pack + len(SHARED)                       # 8 pack + 5 physics features
    out = 2 if nll else 1
    if wide:
        return WideNet(base, _width(base, n_sc, out), n_sc, out).to(dev)
    m = SeqBaselineCL(n_sc=n_sc) if base == "CNN+LSTM" else SeqBaseline("CNN" if base == "CNN" else "Transformer", n_sc=n_sc)
    if nll:
        m.head[-1] = nn.Linear(64, 2)
    return m.to(dev)


def _encode(m, seq):
    if hasattr(m, "encode"):
        return m.encode(seq)
    if m.kind == "LSTM":
        return m.enc(seq)[0][:, -1]
    if m.kind == "CNN":
        return m.enc(seq.transpose(1, 2)).mean(-1)
    return m.enc(m.inp(seq) + m.pos).mean(1)


def _phys_loss(mu, f_sh, m_sh):
    """1 - Pearson correlation between the predicted SOH and rho over the snippets of the batch that have a rho."""
    ok = m_sh[:, _RHO_I]
    if int(ok.sum()) < 8:
        return mu.sum() * 0.0
    a, b = mu[ok], f_sh[ok, _RHO_I]
    a, b = a - a.mean(), b - b.mean()
    return 1.0 - (a * b).sum() / (a.norm() * b.norm() + 1e-8)


def _nll_plain(mu, lv, y):
    return (0.5 * torch.exp(-lv) * (y - mu) ** 2 + 0.5 * lv).mean()


def _feat(kind, m, d, idx):
    """(embedding z that goes into the head, predicted mean, log-variance / auxiliary term or None)."""
    if kind == "physics-guided transformer":
        seq = d["seq"][idx]
        B, T, C = seq.shape
        ch, m_sh, m_pk = _masks(d, idx)                                   # NEW: the ablation switches act in training too
        out = m.lstm(seq.permute(0, 2, 1).reshape(B * C, T).unsqueeze(-1))[0]
        ch_tok = m.ch_proj(out.mean(1)).view(B, C, -1) + m.ch_emb
        tok = torch.cat([m.cls.expand(B, -1, -1), ch_tok,
                         d["f_sh"][idx].unsqueeze(-1) * m.w_sh + m.b_sh,
                         d["f_pk"][idx].unsqueeze(-1) * m.w_pk + m.b_pk], dim=1)
        present = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=seq.device), ch, m_sh, m_pk], dim=1)
        h = m.enc(tok, src_key_padding_mask=~present)
        z = h[:, 0]
        o = (m.head_lab if ("is_lab" in d and hasattr(m, "head_lab")) else m.head)(z)      # laboratory batches use their own head if the model has one
        mu_ = (o[:, 0] + m.b_lab) if ("is_lab" in d and hasattr(m, "b_lab")) else o[:, 0]   # lab intercept: SHARED head, but a separate offset for laboratory batches
        return z, mu_, o[:, 1].clamp(-6.0, 3.0)
    if _is_pp_transformer(kind):
        ch, m_sh, m_pk = _masks(d, idx)
        z = m.feat(d["seq"][idx], d["f_sh"][idx], d["f_pk"][idx], ch, m_sh, m_pk)
        o = m.head(z)
        mu_, lv_ = o[:, 0], o[:, 1].clamp(-6.0, 3.0)
        if kind != "PP/noPL":                                                # PINN physics term travels in the "log-variance" slot (as for the PINN baseline)
            lv_ = torch.stack([lv_, _phys_loss(mu_, d["f_sh"][idx], m_sh).expand_as(mu_)], dim=1)
        return z, mu_, lv_
    base, wide, nll = _spec(kind)
    z = torch.cat([_encode(m, d["seq"][idx]), m.scal(_sc(d, idx))], dim=-1)
    o = m.head(z)
    if nll:
        mu, lv = o[:, 0], o[:, 1].clamp(-6.0, 3.0)
    else:
        mu, lv = o.squeeze(-1), None
    if base == "PINN":
        ph = _phys_loss(mu, d["f_sh"][idx], d["m_sh"][idx]).expand_as(mu)
        lv = ph if lv is None else torch.stack([lv, ph], dim=1)           # physics residual travels in the "log-variance" slot
    return z, mu, lv


def _sup(kind, mu, lv, y):
    if kind == "physics-guided transformer":
        return _nll(mu, lv, y)
    if _is_pp_transformer(kind):
        if lv.dim() == 2:
            return _nll(mu, lv[:, 0], y) + PINN_W * lv[:, 1].mean()
        return _nll(mu, lv, y)
    base, wide, nll = _spec(kind)
    if base == "PINN":
        if nll:
            return _nll_plain(mu, lv[:, 0], y) + PINN_W * lv[:, 1].mean()
        return F.mse_loss(mu, y) + PINN_W * lv.mean()
    return _nll_plain(mu, lv, y) if nll else F.mse_loss(mu, y)


def _predict(kind, m, d, bs=1024):
    if kind == "physics-guided transformer" or _is_pp_transformer(kind):
        return predict_transformer(m, d)[0]
    m.eval(); out = []
    with torch.no_grad():
        for a in range(0, len(d["y"]), bs):
            sl = slice(a, a + bs)
            o = m.head(torch.cat([_encode(m, d["seq"][sl]), m.scal(_sc(d, sl))], dim=-1))
            out.append((o[:, 0] if o.shape[-1] == 2 else o.squeeze(-1)).cpu().numpy())
    return np.concatenate(out).astype(np.float64) * Y_SD + Y_MU


def _predict_many(kind, m, ds):
    return np.concatenate([_predict(kind, m, t) for t in ds])


# ----------------------------------------------------------------------------------------------
# 3. joint training with switches: use_lab (False = field only), w (CORAL weight; 0 = no alignment)
# ----------------------------------------------------------------------------------------------
def make_partner(seg):
    """Returns f(idx, generator) -> index of a random snippet of the SAME charging segment as snippet idx (itself if the segment has one snippet)."""
    seg = np.asarray(seg)
    order = np.argsort(seg, kind="stable")
    ss = seg[order]
    first = np.searchsorted(ss, seg, side="left")
    cnt = np.searchsorted(ss, seg, side="right") - first
    order_t, first_t, cnt_t = (torch.as_tensor(a, device=dev) for a in (order, first, cnt))

    def f(idx, g):
        u = torch.rand(len(idx), generator=g).to(dev)
        r = torch.minimum((u * cnt_t[idx]).long(), cnt_t[idx] - 1)
        return order_t[first_t[idx] + r]
    return f


def fit_lab(kind, m, LTR, epochs, bs, seed, lr=1e-3):
    """Stage 1 of 'pretrain, then fine-tune': supervised training on the laboratory snippets only, fixed number of epochs (no field data)."""
    g = torch.Generator().manual_seed(seed + 7)
    n = len(LTR["y"])
    params = list(m.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-5)
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n, generator=g)
        for a in range(0, n, bs):
            b = perm[a:a + bs].to(dev)
            if len(b) < 8:
                continue
            _, mu, lv = _feat(kind, m, LTR, b)
            loss = _sup(kind, mu, lv, LTR["y"][b])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()


def fit_joint(kind, m, LTR, TRs, POOL, same_pool, VAs, epochs, bs, patience, seed, w=1.0, use_lab=True, lr=1e-3, lab_w=1.0,
              cons_w=0.0, pool_seg=None):
    """Same loop as fit_da with the CORAL loss; use_lab=False drops the laboratory batch and the alignment term, w=0 drops the alignment term only.
    lab_w scales the supervised loss of the laboratory batch (1 = as in the main comparison).
    cons_w > 0: segment-consistency loss on snippets of ALL training vehicles (labeled or not; labels are not used): two snippets of the same
    charging segment must get the same predicted SOH (squared difference of the predicted means, dropout on); pool_seg = segment id of every POOL row."""
    g = torch.Generator().manual_seed(seed)
    n = len(TRs["y"])
    nl = len(LTR["y"]) if LTR is not None else 0
    npl = len(POOL["y"])
    partner = make_partner(pool_seg) if cons_w > 0 else None
    params = list(m.parameters())
    opt = torch.optim.Adam(params, lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    yv = VAs["y"].cpu().numpy() * Y_SD + Y_MU
    best, best_sd, bad = 1e9, None, 0
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n, generator=g)
        for a in range(0, n, bs):
            b = perm[a:a + bs].to(dev)
            if len(b) < 8:
                continue
            zf, muf, lvf = _feat(kind, m, TRs, b)
            loss = _sup(kind, muf, lvf, TRs["y"][b])
            if use_lab:
                bl = torch.randint(0, nl, (len(b),), generator=g).to(dev)
                zl, mul, lvl = _feat(kind, m, LTR, bl)
                loss = loss + lab_w * _sup(kind, mul, lvl, LTR["y"][bl])
                if w > 0:
                    if same_pool:
                        zp = zf
                    else:
                        bp = torch.randint(0, npl, (len(b),), generator=g).to(dev)
                        zp = _feat(kind, m, POOL, bp)[0]
                    loss = loss + w * _coral(_ln(zl), _ln(zp))
            if cons_w > 0:
                i1 = torch.randint(0, npl, (len(b),), generator=g).to(dev)
                i2 = partner(i1, g)
                loss = loss + cons_w * F.mse_loss(_feat(kind, m, POOL, i1)[1], _feat(kind, m, POOL, i2)[1])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        v = float(np.sqrt(np.mean((_predict(kind, m, VAs) - yv) ** 2)))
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


# ----------------------------------------------------------------------------------------------
# 4. data: field cache with an optional Q_ref override (per dataset), tensors of one "world"
# ----------------------------------------------------------------------------------------------
def prep_field_cache2(Xs, metas, sp, stride, rng, q_over=None):
    """prep_field_cache with Q_ref optionally given (q_over = {dataset: Q_ref in Ah}); otherwise 95th percentile of ALL training-vehicle labels."""
    C = {}
    for d in sorted(Xs):
        meta, X, s_ = metas[d], Xs[d], sp[d]
        q = float(q_over[d]) if q_over is not None else ref_capacity(meta, s_["train"])
        rows = {k: rows_of(meta, s_[n], only_labeled=True)[::stride] for k, n in (("tr", "train"), ("va", "val"), ("te", "test"))}
        F_ = {k: field_features(X, meta, r, q) for k, r in rows.items()}
        ib = {k: in_band(F_[k]) for k in rows}
        seq = {k: field_channels(X, r, q) for k, r in rows.items()}
        sub = rng.choice(len(seq["tr"]), size=min(30000, len(seq["tr"])), replace=False)
        mu_c, sd_c = seq["tr"][sub].reshape(-1, 7).mean(0), seq["tr"][sub].reshape(-1, 7).std(0) + 1e-6
        seq = {k: ((v - mu_c) / sd_c).astype(np.float32) for k, v in seq.items()}
        y = {k: meta.capacity.values[r] / q for k, r in rows.items()}
        C[d] = dict(q=q, F=F_, ib=ib, seq=seq, y=y, mu_c=mu_c, sd_c=sd_c, ymean=float(y["tr"].mean()),
                    car_tr=meta.car.values[rows["tr"]].astype(np.int64) + d * 10 ** 6,
                    car_va=meta.car.values[rows["va"]].astype(np.int64) + d * 10 ** 6,
                    seg_tr=segment_keys(meta, rows["tr"]) + d * 10 ** 10, seg_va=segment_keys(meta, rows["va"]) + d * 10 ** 10,
                    seg=segment_keys(meta, rows["te"]) + d * 10 ** 10, car=meta.car.values[rows["te"]].astype(np.int64) + d * 10 ** 6)
        print(f"dataset {d}: Q_ref {q:.2f} Ah | vehicles train/val/test = {len(s_['train'])}/{len(s_['val'])}/{len(s_['test'])} | "
              f"snippets train {len(y['tr'])}, val {len(y['va'])}, test {len(y['te'])}", flush=True)
    return C


def build_world(ctx, q_over=None, C=None):
    ds_ids, pack = ctx["ds_ids"], ctx["pack"]
    if C is None:
        C = prep_field_cache2(ctx["Xs"], ctx["metas"], ctx["sp"], ctx["stride"], np.random.default_rng(0), q_over)
    TR, VA, tes_d, sts = field_tensors(C, ctx["ref"], pack)
    mu_a = np.mean([C[d]["mu_c"] for d in ds_ids], axis=0)[:2]
    sd_a = np.mean([C[d]["sd_c"] for d in ds_ids], axis=0)[:2]
    st_a = {k: np.mean([st[k] for st in sts], axis=0) for k in sts[0]}
    Lz = ((ctx["Lc"] - mu_a) / sd_a).astype(np.float32)
    lab_in = build_inputs(Lz, [True, True] + [False] * 5, ctx["Fl"], None, ctx["yl"], st_a, pack)
    lab_in["chem"] = ctx["dom"].astype(np.int64)
    lab_in["is_lab"] = np.ones(len(lab_in["y"]), bool)                    # marks laboratory batches (used by the 'own laboratory head' arms)
    trm = ctx["cell"] % 10 != 0                                          # every tenth cell is left out, as in the main comparison
    LTR = _to_t({k: v[trm] for k, v in lab_in.items()})
    cat = lambda key: np.concatenate([C[d][key] for d in ds_ids])
    W = dict(C=C, TR=TR, VA=VA, tes=[tes_d[d] for d in ds_ids], LTR=LTR,
             car_tr=cat("car_tr"), ds_tr=np.concatenate([np.full(len(C[d]["car_tr"]), d) for d in ds_ids]),
             seg_tr=cat("seg_tr"), seg_va=cat("seg_va"), car_va=cat("car_va"), ds_va=np.concatenate([np.full(len(C[d]["car_va"]), d) for d in ds_ids]),
             y_tr=np.concatenate([C[d]["y"]["tr"] for d in ds_ids]), y_va=np.concatenate([C[d]["y"]["va"] for d in ds_ids]),
             y_all=np.concatenate([C[d]["y"]["te"] for d in ds_ids]),
             q_all=np.concatenate([np.full(len(C[d]["y"]["te"]), C[d]["q"]) for d in ds_ids]),
             seg_all=cat("seg"), car_all=cat("car"),
             ib_all=np.concatenate([C[d]["ib"]["te"] for d in ds_ids]),
             ds_all=np.concatenate([np.full(len(C[d]["y"]["te"]), d) for d in ds_ids]),
             te_sizes=[len(C[d]["y"]["te"]) for d in ds_ids], va_sizes=[len(C[d]["y"]["va"]) for d in ds_ids])
    return W


def _free(W):
    for k in ("TR", "VA", "tes", "LTR"):
        W.pop(k, None)
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------------------------
# 5. the experiment runner: a list of arms, one split, the label budgets of the main comparison
# ----------------------------------------------------------------------------------------------
CR_EDGES = np.array([0.6, 0.9, 1.2, 1.5, 1.7])                   # window C-rate bins (current / window capacity): 6 bins
N_COND = 3 * (len(CR_EDGES) + 1)


def cond_field(X, rows, q, chunk=50000):
    """(window C-rate, mean of the maximum temperature) of field snippets, from the inputs only."""
    cr, tm = [], []
    for a in range(0, len(rows), chunk):
        x = np.asarray(X[rows[a:a + chunk]], dtype=np.float64)
        cr.append(np.median(-x[:, :, 1], axis=1) / q)
        tm.append(x[:, :, 5].mean(1))
    return np.concatenate(cr), np.concatenate(tm)


def cond_bin(cr, tm):
    """18 cells: temperature class (<30 C ~ 25 C, 30-40 C ~ 35 C, >40 C ~ 45 C; the TJU tests were run at 25, 35, 45 C) x 6 C-rate bins."""
    return np.digitize(tm, [30.0, 40.0]) * (len(CR_EDGES) + 1) + np.digitize(cr, CR_EDGES)


def match_lab(lab, pool, X, meta, train_cars, q, n, seed=7):
    """Importance sampling of n laboratory snippets from `pool` so that their (temperature class, C-rate bin) distribution equals that of the
    field snippets of the TRAINING vehicles (inputs only, no label; test vehicles are never used)."""
    rows_f = rows_of(meta, train_cars, only_labeled=True)
    cf, tf = cond_field(X, rows_f, q)
    bf = cond_bin(cf, tf)
    cl = np.median(lab["I"][pool], axis=1) / lab["qref"][pool]
    bl = cond_bin(cl, lab["temp"][pool].astype(np.float64))
    pf = np.bincount(bf, minlength=N_COND) / len(bf)
    pl = np.bincount(bl, minlength=N_COND) / len(bl)
    w = pf[bl] / pl[bl]
    n = min(n, len(pool))
    sel = np.sort(np.random.default_rng(seed).choice(len(pool), size=n, replace=True, p=w / w.sum()))      # importance resampling (duplicates allowed)
    ps = np.bincount(bl[sel], minlength=N_COND) / len(sel)
    lost = float(pf[pl == 0].sum())
    print(f"   lab matched to the field conditions: {n} draws ({len(np.unique(sel))} distinct) of {len(pool)} snippets | share of field snippets in cells without any lab snippet: {100 * lost:.1f} %", flush=True)
    print("   (temperature class x C-rate bin)  field share % | lab share before % | lab share after %", flush=True)
    for t in range(3):
        sl = slice(t * (len(CR_EDGES) + 1), (t + 1) * (len(CR_EDGES) + 1))
        f = lambda v: " ".join(f"{100 * x:5.1f}" for x in v[sl])
        print(f"   T class {t}: {f(pf)} | {f(pl)} | {f(ps)}", flush=True)
    return pool[sel]


def A(name, kind="physics-guided transformer", abl=None, use_lab=True, w=1.0, lab_w=1.0, pre=False, cons=0.0, dh=False, lb=False):
    """w: CORAL weight.  lab_w: weight of the supervised loss of the laboratory batch.
    pre=True: 'pretrain on the laboratory snippets (epochs//3 epochs), then fine-tune on the labeled field snippets only (lr 3e-4)'.
    cons: weight of the segment-consistency loss (unlabeled vehicles are used through it).
    dh=True: the laboratory batches are predicted by their OWN output head (shared encoder); prediction on vehicles always uses the field head.
    lb=True: lab INTERCEPT -- one head for lab and field (the slope is shared), plus one learned offset that is added only for laboratory batches
    (the two domains define "100 %" differently: first cycles of a cell vs 95th percentile of the fleet); prediction on vehicles has no offset."""
    return dict(name=name, kind=kind, abl=abl or {}, use_lab=use_lab, w=w, lab_w=lab_w, pre=pre, cons=cons, dh=dh, lb=lb)


def field_ref_curve(F, ib, width=0.025, min_n=200):
    """Reference slope taken from the VEHICLES themselves (no label, no laboratory data): the median slope beta_n per voltage bin over the
    snippets of the training vehicles.  Same bins as the laboratory healthy curve (healthy_curve), so that rho = ref(v_mean) / beta_n is built alike."""
    v, b = F.v_mean.values[ib], F.beta_n.values[ib]
    cen, med = [], []
    for lo in np.arange(BAND[0], BAND[1] - 1e-9, width):
        m = (v >= lo) & (v < lo + width) & np.isfinite(b)
        if m.sum() >= min_n:
            cen.append(lo + width / 2); med.append(float(np.median(b[m])))
    assert len(cen) >= 3, "too few voltage bins with enough vehicle snippets"
    return np.array(cen), np.array(med)


def run_arms(Xs, metas, lab, arms, fracs=(0.07, 0.21, 1.0), n_subsets=15, full_seeds=3, split_seed=100, seed0=42, epochs=20, bs=512,
             patience=5, n_lab=100000, stride=1, val_off=100, qref_mode="global", lab_dom=None, lab_match=False, sess=None, split_mode="random", ref_src="lab"):
    """ref_src "lab": rho uses the healthy slope curve of the laboratory cells (as in the paper).  "field": rho uses the median slope per voltage bin of the
    unlabeled snippets of the TRAINING vehicles (no laboratory data in the reference).
    sess = None: label budgets in vehicles (fracs).  sess = (5, 20, 100): the labels of ONE training vehicle (fracs[0]) are cut down to k random
    charging sessions (all snippets of a session are labeled), and the validation vehicle used for early stopping to k sessions as well.
    qref_mode 'global': Q_ref from all 14 training vehicles (main comparison).  'labeled': Q_ref (95th percentile) from the labeled
    training vehicles of the subset only (budgets < 100 %), features, labels and lab inputs are recomputed for every subset."""
    ds_ids = sorted(Xs)
    sp = make_splits_all(metas, seed=split_seed, drop_anomaly=False, mode=split_mode)
    pack = list(PACK_COLS)
    n_pack = len(pack)
    rng = np.random.default_rng(0)
    C0 = prep_field_cache2(Xs, metas, sp, stride, rng)                    # consumes rng exactly like the main comparison
    li = np.sort(rng.choice(len(lab["y"]), size=min(n_lab, len(lab["y"])), replace=False))
    if lab_dom is not None:                                               # keep only the laboratory chemistries in lab_dom (TJU: 0 NCA, 1 NCM, 2 NCM+NCA);
        li = li[np.isin(lab["domain"][li], lab_dom)]                      # the healthy slope curve (rho) below is then built from these cells only
    if lab_match:                                                         # lab snippets with the temperature / C-rate distribution of the training vehicles
        assert len(ds_ids) == 1
        d0 = ds_ids[0]
        pool = np.flatnonzero((np.isin(lab["domain"], lab_dom) if lab_dom is not None else np.ones(len(lab["y"]), bool))
                              & np.isfinite(np.asarray(lab["temp"], np.float64)))
        li = match_lab(lab, pool, Xs[d0], metas[d0], sp[d0]["train"], C0[d0]["q"], min(n_lab, 50000))
    Lc = lab_channels(lab, li)
    Fl = slope_feats(Lc[:, :, 0].astype(np.float64), lab["I"][li].astype(np.float64), lab["qref"][li].astype(np.float64))
    yl, dom, cell = lab["y"][li].astype(np.float64), lab["domain"][li], lab["cell"][li]
    okl = in_band(Fl)
    cen, med = healthy_curve(Fl, yl, okl)
    ref = lambda v: np.interp(v, cen, med)
    if ref_src == "field":
        assert len(ds_ids) == 1
        cen, med = field_ref_curve(C0[ds_ids[0]]["F"]["tr"], C0[ds_ids[0]]["ib"]["tr"])
        ref = lambda v: np.interp(v, cen, med)
        print("rho reference = median slope of the training vehicles (field), not the laboratory curve", flush=True)
    Fl["rho"] = ref(Fl.v_mean.values) / Fl.beta_n.values
    for col in ("beta_n", "b1_n", "b2_n", "rho"):
        Fl.loc[~okl, col] = np.nan
    print(f"lab: {len(li)} snippets of {len(np.unique(cell))} cells (domains {sorted(np.unique(dom).tolist())}) | healthy slope curve {np.round(med, 3).tolist()}", flush=True)
    ctx = dict(Xs=Xs, metas=metas, sp=sp, stride=stride, ds_ids=ds_ids, pack=pack, Lc=Lc, Fl=Fl, yl=yl, dom=dom, cell=cell, ref=ref)
    W0 = build_world(ctx, C=C0)

    names = ["mean predictor"] + [a["name"] for a in arms]
    results = {}
    budgets = [(f_, None) for f_ in fracs] if sess is None else [(fracs[0], k_) for k_ in sess]
    for f, ksess in budgets:
        bkey = f if ksess is None else f"{ksess} sessions"
        btxt = f"{int(100 * f)} % labeled vehicles" if ksess is None else f"{ksess} labeled sessions of one vehicle (+ {ksess} validation sessions)"
        preds = {n: [] for n in names}
        vpred = {n: [] for n in names}
        y_runs, q_runs, yva_runs, assign = [], [], [], []
        n_s_tr = n_s_va = None
        n_sub = full_seeds if f >= 1.0 else n_subsets
        t_f = time.time()
        for sub in range(n_sub):
            if f >= 1.0:
                mtr = np.ones(len(W0["car_tr"]), bool)
                W = W0
                TRs, VAs = W["TR"], W["VA"]
            else:
                mtr = pick_mask(W0["car_tr"], W0["ds_tr"], f, sub, ds_ids)
                mva = pick_mask(W0["car_va"], W0["ds_va"], f, sub + val_off, ds_ids)
                if qref_mode == "labeled":
                    q_sub = {d: ref_capacity(metas[d], np.unique(W0["car_tr"][mtr & (W0["ds_tr"] == d)]) - d * 10 ** 6) for d in ds_ids}
                    print(f"  subset {sub}: Q_ref from the labeled vehicles = {', '.join(f'{v:.2f}' for v in q_sub.values())} Ah", flush=True)
                    W = build_world(ctx, q_over=q_sub)
                else:
                    W = W0
                if ksess is not None:                                 # k random sessions of the labeled vehicle and of the validation vehicle
                    r_s = np.random.default_rng(10000 + sub)
                    for nm_, seg_, msk_ in (("tr", W["seg_tr"], mtr), ("va", W["seg_va"], mva)):
                        sg = np.unique(seg_[msk_])
                        ch = r_s.choice(sg, size=min(ksess, len(sg)), replace=False)
                        if nm_ == "tr":
                            mtr = msk_ & np.isin(seg_, ch); n_s_tr = len(ch)
                        else:
                            mva = msk_ & np.isin(seg_, ch); n_s_va = len(ch)
                TRs, VAs = _sub(W["TR"], mtr), _sub(W["VA"], mva)
            same_pool = f >= 1.0
            bs_f, seed = (bs if f >= 0.5 else 128), seed0 + sub
            ep_f = epochs                                             # with very few labels an "epoch" has only a few steps: use >= 300 steps for every arm
            if ksess is not None and epochs > 1:
                ep_f = max(epochs, min(200, math.ceil(300 / max(1, math.ceil(int(mtr.sum()) / bs_f)))))
            ps_te, ps_va = [], []
            for i, d in enumerate(ds_ids):
                msk = mtr & (W["ds_tr"] == d)
                ps_te.append(np.full(W["te_sizes"][i], W["y_tr"][msk].mean())); ps_va.append(np.full(W["va_sizes"][i], W["y_tr"][msk].mean()))
            preds["mean predictor"].append(np.concatenate(ps_te)); vpred["mean predictor"].append(np.concatenate(ps_va))
            y_runs.append(W["y_all"]); q_runs.append(W["q_all"]); yva_runs.append(W["y_va"])
            assign.append(dict(train_labeled=np.unique(W["car_tr"][mtr]) % 10 ** 6,
                               val_used=np.unique(W["car_va"][(np.ones(len(W["car_va"]), bool) if f >= 1.0 else mva)]) % 10 ** 6,
                               test=np.unique(W["car_all"]) % 10 ** 6,
                               sessions=(None if ksess is None else (n_s_tr, n_s_va, int(mtr.sum()), int(mva.sum())))))
            for a in arms:
                t0 = time.time()
                ABL.update(_ABL_FULL); ABL.update(a["abl"])
                try:
                    torch.manual_seed(seed)
                    m = _mk(a["kind"], n_pack)
                    if a["dh"]:
                        assert a["kind"] == "physics-guided transformer"
                        m.head_lab = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 2)).to(dev)
                    if a["lb"]:
                        assert a["kind"] == "physics-guided transformer"
                        m.b_lab = nn.Parameter(torch.zeros(1, device=dev))
                    if a["pre"]:                                          # stage 1: laboratory only; stage 2: labeled field snippets only, smaller step
                        fit_lab(a["kind"], m, W["LTR"], max(1, epochs // 3), bs, seed)
                        fit_joint(a["kind"], m, None, TRs, W["TR"], same_pool, VAs, ep_f, bs_f, patience, seed, use_lab=False, lr=3e-4)
                    else:
                        fit_joint(a["kind"], m, W["LTR"] if a["use_lab"] else None, TRs, W["TR"], same_pool, VAs, ep_f, bs_f, patience, seed,
                                  w=a["w"], use_lab=a["use_lab"], lab_w=a["lab_w"], cons_w=a["cons"], pool_seg=W["seg_tr"])
                    preds[a["name"]].append(_predict_many(a["kind"], m, W["tes"]))
                    vpred[a["name"]].append(_predict(a["kind"], m, W["VA"]))
                finally:
                    ABL.update(_ABL_FULL)
                del m
                torch.cuda.empty_cache()
                print(f"  {int(100 * f) if ksess is None else str(ksess) + ' sess'} | subset {sub + 1}/{n_sub} | {a['name']} done ({time.time() - t0:.0f}s)", flush=True)
            if f < 1.0:
                del TRs, VAs
            if W is not W0:
                _free(W); del W

        res_f = {n: [] for n in names}
        for n in names:
            for k, (P, Pv) in enumerate(zip(preds[n], vpred[n])):
                r = _agg(P, y_runs[k], q_runs[k], W0["seg_all"])
                r["val_rmse_%"] = 100.0 * float(np.sqrt(np.mean((Pv - yva_runs[k]) ** 2)))
                res_f[n].append(r)
        res_f["_data"] = dict(y=W0["y_all"], y_runs=y_runs, q=W0["q_all"], q_runs=q_runs, car=W0["car_all"], ds=W0["ds_all"], ib=W0["ib_all"],
                              preds=preds, assign=assign, qref_mode=qref_mode, val_off=val_off, n_sessions=ksess)
        results[bkey] = res_f
        mean = lambda n, key: float(np.mean([r[key] for r in res_f[n]]))
        print(f"\n=== {btxt} | {n_sub} run(s) | split {split_seed} | {len(W0['y_all'])} test snippets | "
              f"{time.time() - t_f:.0f}s ===")
        print(f"   {'arm':34s} {'RMSE %':>8s} {'MAE %':>8s} {'MAPE %':>8s}")
        for n in names:
            print(f"   {n:34s} {mean(n, 'rmse_%'):8.3f} {mean(n, 'mae_%'):8.3f} {mean(n, 'mape_%'):8.3f}", flush=True)
    return results


# ----------------------------------------------------------------------------------------------
# 6. the experiments
# ----------------------------------------------------------------------------------------------
def _exp_defs():
    full = dict(fracs=(0.07, 0.21, 1.0), n_subsets=15, full_seeds=3)           # protocol of the main comparison
    abl_p = dict(fracs=(0.07, 0.21, 1.0), n_subsets=3, full_seeds=3)           # protocol of the ablation
    few = dict(fracs=(0.07, 0.21), n_subsets=5, full_seeds=1)
    E = {}
    E["transfer"] = dict(P=full, arms=[
        A("Proposed method field-only, no rho", abl=dict(rho=False), use_lab=False),
        A("Proposed method field-only + rho", use_lab=False),
        A("Proposed method joint, no CORAL", w=0.0)])
    # the three baselines trained on the field data ONLY (no laboratory data, no CORAL): the fair partner of "Proposed method field-only + rho"
    E["fieldbase"] = dict(P=full, arms=[A("CNN-LSTM field-only (MSE)", kind="CNN+LSTM", use_lab=False),
                                        A("CNN field-only (MSE)", kind="CNN", use_lab=False),
                                        A("Transformer + phys. loss field-only (MSE)", kind="PINN", use_lab=False),
                                        A("CNN-LSTM field-only (NLL)", kind="CNN+LSTM/NLL", use_lab=False),
                                        A("CNN field-only (NLL)", kind="CNN/NLL", use_lab=False),
                                        A("Transformer + phys. loss field-only (NLL)", kind="PINN/NLL", use_lab=False)])
    E["loss"] = dict(P=full, arms=[A(f"{b} (NLL)", kind=f"{b}/NLL") for b in ("CNN+LSTM", "CNN", "PINN")])
    E["capacity"] = dict(P=full, arms=[A(f"{b} (wide, NLL)", kind=f"{b}/W+NLL") for b in ("CNN+LSTM", "CNN", "PINN")]
                                      + [A(f"{b} (wide, MSE)", kind=f"{b}/W") for b in ("CNN+LSTM", "CNN", "PINN")])
    E["ablate"] = dict(P=abl_p, arms=[
        A("no rho", abl=dict(rho=False)),
        A("no physics", abl=dict(phys=False)),
        A("no pack", abl=dict(pack=False)),
        A("no waveform", abl=dict(chan=False)),
        A("no dSOC", abl=dict(hide_pk=["dsoc"])),
        A("no dQ", abl=dict(hide_pk=["dq_n"])),
        A("no dSOC + dQ", abl=dict(hide_pk=["dsoc", "dq_n"])),
        A("no SOC information", abl=dict(hide_pk=["soc_mean", "dsoc"], hide_ch=[CH_NAMES.index("SOC")]))])
    E["valsens"] = [dict(name="valsens200", P=few, val_off=200, arms=[A("physics-guided transformer")]),
                    dict(name="valsens300", P=few, val_off=300, arms=[A("physics-guided transformer")])]
    E["qref"] = dict(P=few, qref_mode="labeled", arms=[A("physics-guided transformer"), A("CNN+LSTM", kind="CNN+LSTM")])
    # ways to get more out of the laboratory data (all arms are physics-guided transformer with the same inputs; they are extra rows of the transfer table)
    E["labsel"] = [dict(name="labsel_ncm", P=full, lab_dom=[1], arms=[A("Proposed method joint + CORAL, NCM lab only"),
                                                                      A("Proposed method joint, no CORAL, NCM lab only", w=0.0)]),
                   dict(name="labsel_match", P=full, lab_dom=[1], lab_match=True,
                        arms=[A("Proposed method joint + CORAL, NCM lab matched to field"),
                              A("Proposed method joint, no CORAL, NCM lab matched to field", w=0.0)]),
                   dict(name="labsel_dh", P=full, lab_dom=[1], lab_match=True,
                        arms=[A("Proposed method joint + CORAL, own lab head, NCM matched", dh=True),
                              A("Proposed method joint, no CORAL, own lab head, NCM matched", w=0.0, dh=True)]),
                   dict(name="labsel_dh_all", P=full,
                        arms=[A("Proposed method joint + CORAL, own lab head", dh=True),
                              A("Proposed method joint, no CORAL, own lab head", w=0.0, dh=True)]),
                   dict(name="labsel_train", P=full, arms=[A("Proposed method pretrain lab, fine-tune field", pre=True),
                                                           A("Proposed method joint + CORAL, lab loss x0.3", lab_w=0.3),
                                                           A("Proposed method joint + CORAL, lab loss x0.1", lab_w=0.1)])]
    # very few labels: k sessions of one vehicle (k = 5, 20, 100) -- where the laboratory data could matter most
    fs = dict(fracs=(0.07,), n_subsets=15, full_seeds=1, sess=(5, 20, 100))
    E["fewsess"] = [dict(name="fewsess", P=fs, arms=[A("Proposed method field-only, no rho", abl=dict(rho=False), use_lab=False),
                                                      A("Proposed method field-only + rho", use_lab=False),
                                                      A("Proposed method joint, no CORAL", w=0.0),
                                                      A("Proposed method joint + CORAL"),
                                                      A("Proposed method joint, no CORAL, own lab head", w=0.0, dh=True)]),
                    dict(name="fewsess_match", P=fs, lab_dom=[1], lab_match=True,
                         arms=[A("Proposed method joint, no CORAL, NCM lab matched to field", w=0.0),
                               A("Proposed method joint + CORAL, NCM lab matched to field")])]
    # RANGE EXTRAPOLATION: the test vehicles are the most aged ones (lowest capacity), the training vehicles are younger.  The laboratory cells cover the whole SOH range,
    # so this is the situation in which source-domain data could add something that the field training labels do not contain.
    E["extrap"] = dict(P=full, split_mode="extrap", lab_dom=[1], arms=[A("Proposed method field-only, no rho", abl=dict(rho=False), use_lab=False),
                                                           A("Proposed method field-only + rho", use_lab=False),
                                                           A("Proposed method joint, no CORAL", w=0.0),
                                                           A("Proposed method joint + CORAL"),
                                                           A("Proposed method joint, no CORAL, own lab head", w=0.0, dh=True)])
    # LAB INTERCEPT: the laboratory data may give the SLOPE (how the features change with SOH over the whole range), the field only the OFFSET.
    # One shared head + one extra learned offset for the laboratory batches (the old 'own head' arms separate slope AND offset; the plain joint arms share both).
    E["labbias"] = [dict(name="labbias_ncm", P=full, lab_dom=[1], arms=[A("Proposed method joint, no CORAL, NCM lab only, lab intercept", w=0.0, lb=True)])]
    # FIELD REFERENCE: rho built from the median slope of the (unlabeled) training vehicles instead of the laboratory healthy curve.
    # Controls are the arms "Proposed method field-only + rho" / "Proposed method field-only, no rho" of the job "transfer" (same splits, same label subsets, same seeds).
    E["fieldref"] = dict(P=full, ref_src="field", lab_dom=[1], arms=[A("Proposed method field-only + rho (field reference)", use_lab=False),
                                                         A("Proposed method joint + CORAL (field reference)"),
                                                         A("Proposed method joint, no CORAL (field reference)", w=0.0)])
    # unlabeled training vehicles used through a segment-consistency loss (instead of / next to the laboratory data)
    E["consist"] = dict(P=dict(fracs=(0.07,), n_subsets=15, full_seeds=1), arms=[A("Proposed method field-only + consistency", use_lab=False, cons=1.0),
                                      A("Proposed method field-only + consistency x0.3", use_lab=False, cons=0.3),
                                      A("Proposed method joint + CORAL + consistency", cons=1.0)])
    return E



# =====================================================================================
# 7. physics-guided transformer ON THE TWO EV DATASETS (ds1, ds2)          [this part replaces the old run_revision]
# =====================================================================================
# QUESTION: on two large vehicle fleets, does laboratory knowledge help physics-guided transformer, and how does that depend on the number of labeled vehicles?
#
# PROTOCOL (fixed before the run; nothing below is changed after seeing results)
#   * Each dataset is analysed ALONE (own vehicle split 70 / 15 / 15 %, own Q_ref = 95th percentile of the labels of its training vehicles).
#     Q_ref is therefore computed from all training vehicles in every budget (a fixed unit conversion, the same for every arm).
#   * Label budget = number of labeled TRAINING vehicles k = 1, 3, 10, 30 and all.  The validation vehicles used for early stopping are cut by the same
#     fraction (at least one).  k < all: random vehicle subsets (15, 10, 5, 3 runs for k = 1, 3, 10, 30); "all": 3 seeds.
#     Within one run all arms use the same vehicles, the same validation vehicles and the same seed (paired comparison).
#   * Laboratory data: NCM cells only (laboratory healthy slope curve, rho, laboratory batches).
#   * Arms (all physics-guided transformer, same size, same inputs, NO CORAL anywhere):
#       "Proposed method field-only, no rho"                   no laboratory knowledge at all
#       "Proposed method field-only + rho"                     laboratory healthy curve enters as the input rho (no laboratory training data)
#       "Proposed method joint, no CORAL"                      + laboratory snippets as extra supervised batches
#       "Proposed method lab-pretrain, fine-tune on field"     laboratory weights as initialization
#       "Proposed method field-only + consistency"             no laboratory knowledge; unlabeled structure of the field data (same session -> same SOH)
#     plus, computed without any network from the stored inputs:
#       "lab law + 1 number"                           SOH = rho^(1/s_lab) * c, c = median(true / law) over the labeled training sessions
#   * Two levels are reported SEPARATELY:  snippet level (every test snippet, as in the main comparison) and session level (the predictions of the
#     valid snippets of one charging session are averaged; sessions with >= 3 valid snippets; the true label is constant inside a session).
#     The session average is applied to every arm in the same way.
#   * RULE: arm A is better than arm B in a split if the session-level RMSE of A is lower by >= 0.05 points in >= 60 % of the paired runs.
#     A comparison counts as established only if it holds in >= 3 splits (needs SPLITS=100,101,102 or more).  All numbers are printed anyway.
#
# DEFAULT (what is run unless you change the environment): ONLY the plain physics-guided transformer ("Proposed method field-only + rho" = physics-guided transformer as in the paper: waveform + physics tokens
# + pack tokens, trained on the labeled field vehicles), all labeled training vehicles, 3 seeds.  The other arms / budgets stay in the file but are OFF:
#   ARMS="nr,r,j,pt,cs"   KS="1,3,10,30,all"   LAW=1   switch them on later.
#
# HOW TO RUN (on the GPU server)
#   1. Make sure ./data/ev_cache (ds1_X.npy, ds1_meta.csv, ds2_X.npy, ds2_meta.csv) and ./data/tju_snippets.npz exist.
#   2. Paste this WHOLE file into ONE cell.  FIRST a short check:   os.environ["QUICK"] = "1"   (1 epoch, only the plain physics-guided transformer, all vehicles).
#   3. Then the real run (QUICK = 0).  SPLITS=100 first (both datasets); more splits later:  os.environ["SPLITS"] = "100,101,102".
#   4. Every finished run is saved at once to ./outputs/ev_transformer_ds<d>_s<split>.pkl.  Run the cell again to resume after any interruption.
#   5. REPORT_ONLY=1 only prints the tables from the saved files (CPU, seconds).  Summary table: ./outputs/ev_transformer_summary.csv.
# =====================================================================================
DATASETS = tuple(int(x) for x in os.environ.get("DATASETS", "1,2").split(","))
KS_ALL = tuple("all" if t == "all" else int(t) for t in os.environ.get("KS", "all").split(","))
N_SUB = {1: 15, 3: 10, 10: 5, 30: 3, "all": 3}                         # runs per budget
REPORT_ONLY = os.environ.get("REPORT_ONLY", "0") == "1"
LAW_ROW = os.environ.get("LAW", "0") == "1"                              # the "lab law + 1 number" reference row (off by default)
USE_MIL = os.environ.get("MILEAGE", "0") == "1"                          # 1 = the accumulated MILEAGE is one more pack token of the network (field only; the laboratory has none)
SUF = "_mil" if USE_MIL else ""                                            # file name suffix: ev_transformer_ds<d>_s<split>_mil.pkl
OUT_DIR = os.environ.get("OUT_DIR", "./outputs")
ARM_DEFS = {"nr": A("Proposed method field-only, no rho", abl=dict(rho=False), use_lab=False),
            "r": A("Proposed method field-only + rho", use_lab=False),
            "j": A("Proposed method joint, no CORAL", w=0.0),
            "pt": A("Proposed method lab-pretrain, fine-tune on field", pre=True),
            "cs": A("Proposed method field-only + consistency", use_lab=False, cons=1.0),
            # other architectures (ARCHITECTURE COMPARISON).  Same inputs as "Proposed method field-only + rho" (7-channel snippet + 8 pack features (+ mileage) + the 5 physics
            # features incl. rho), same Gaussian-NLL loss, same budgets / splits / validation / early stopping, width scaled to about the 73 922 parameters of physics-guided transformer.
            # PINN = Transformer encoder + physics loss (1 - Pearson(prediction, rho), weight PINN_W).  "_pt" = lab-pretrain, then fine-tune (same recipe as "pt").
            "cl": A("CNN+LSTM field-only", kind="CNN+LSTM/NLL+W", use_lab=False),
            "cn": A("CNN field-only", kind="CNN/NLL+W", use_lab=False),
            "pn": A("PINN field-only", kind="PINN/NLL+W", use_lab=False),
            "cl_pt": A("CNN+LSTM lab-pretrain, fine-tune on field", kind="CNN+LSTM/NLL+W", pre=True),
            "cn_pt": A("CNN lab-pretrain, fine-tune on field", kind="CNN/NLL+W", pre=True),
            "pn_pt": A("PINN lab-pretrain, fine-tune on field", kind="PINN/NLL+W", pre=True),
            # physics-regularized transformer (tokens + PINN-style time Transformer + physics loss), see SnippetPhysicsGuidedTransformer.  pp = with physics loss, ppn = without, pp_pt = with physics loss and lab-pretraining.
            "pp": A("physics-regularized transformer field-only", kind="PP", use_lab=False),
            "ppn": A("physics-regularized transformer field-only, no physics loss", kind="PP/noPL", use_lab=False),
            "pp_pt": A("physics-regularized transformer lab-pretrain, fine-tune on field", kind="PP", pre=True)}
ARM_SEL = [a for a in os.environ.get("ARMS", "r").split(",") if a]
MIN_SEG_EV, THR_EV, FRAC_EV, SOH_LAB_RANGE_EV = 3, 0.05, 0.60, (0.86, 1.00)


def pick_k(car_rows, k, seed):
    """Boolean mask over rows: all rows of k randomly chosen vehicles (vehicle ids as they appear in car_rows)."""
    cars = np.unique(car_rows)
    chosen = np.random.default_rng(seed).choice(cars, size=min(k, len(cars)), replace=False)
    return np.isin(car_rows, chosen)


def _atomic_dump(obj, path):
    tmp = path + ".tmp"
    pickle.dump(obj, open(tmp, "wb"))
    os.replace(tmp, path)


def _rho_arrays(C, d, ref):
    """rho (reference slope / snippet slope) of the test and the training snippets; NaN where the snippet is not valid."""
    out = {}
    for k in ("te", "tr"):
        F_ = C[d]["F"][k]
        with np.errstate(all="ignore"):
            r = ref(F_.v_mean.values) / F_.beta_n.values
        out[k] = np.where(C[d]["ib"][k] & np.isfinite(r) & (r > 0), r, np.nan)
    return out["te"], out["tr"]


def run_ev_transformer(d, X, meta, lab, arm_keys, ks, split_seed, epochs, path, bs=512, patience=5, n_lab=100000, stride=1, val_off=100, seed0=42, lab_dom=(1,), use_mileage=False):
    """One dataset, one split, all budgets in ks and all arms.  Every finished (budget, run) is written to `path` (atomic), a rerun resumes.
    A rerun with MORE arms or MORE budgets only adds the missing runs (the finished ones are kept).
    use_mileage=True: the accumulated mileage (meta.mileage / 1e5, standardized with the training vehicles) is one more pack token of the network
    in every arm; the laboratory has no mileage (that token is masked there).  Arm names then end with ' + mileage'."""
    state = pickle.load(open(path, "rb")) if os.path.exists(path) else None
    if state is not None:
        assert bool(state["meta"].get("mileage", False)) == bool(use_mileage), f"{path} was made with mileage={state['meta'].get('mileage', False)}, now {use_mileage}"
        if state["meta"].get("complete") and set(arm_keys) <= set(state["meta"]["arms"]) and set(ks) <= set(state["meta"]["ks"]):
            print("skip (finished):", path, flush=True); return state
    arms = [ARM_DEFS[a] for a in arm_keys]
    if use_mileage:
        arms = [dict(a, name=a["name"] + " + mileage") for a in arms]
    names = ["mean predictor"] + [a["name"] for a in arms]
    sp = make_splits_all({d: meta}, seed=split_seed, drop_anomaly=False)
    Xs, metas = {d: X}, {d: meta}
    pack = list(PACK_COLS) + (["mileage"] if use_mileage else [])
    n_pack = len(pack)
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
    ctx = dict(Xs=Xs, metas=metas, sp=sp, stride=stride, ds_ids=[d], pack=pack, Lc=Lc, Fl=Fl, yl=yl, dom=dom, cell=cell, ref=ref)
    W0 = build_world(ctx, C=C0)
    rho_te, rho_tr = _rho_arrays(C0, d, ref)
    n_tr_veh, n_va_veh = len(np.unique(W0["car_tr"])), len(np.unique(W0["car_va"]))
    common = dict(y=W0["y_all"].astype(np.float32), q=float(C0[d]["q"]), car=W0["car_all"], seg=W0["seg_all"], ib=W0["ib_all"], rho_te=rho_te.astype(np.float32),
                  y_tr=W0["y_tr"].astype(np.float32), seg_tr=W0["seg_tr"], car_tr=W0["car_tr"], rho_tr=rho_tr.astype(np.float32), s_lab=s_lab,
                  n_train_veh=n_tr_veh, n_val_veh=n_va_veh, n_test_veh=len(np.unique(W0["car_all"])))
    if state is None:
        state = dict(common=common, units={}, names=names, meta=dict(dataset=d, split=split_seed, epochs=epochs, ks=list(ks), n_sub=dict(N_SUB), lab_dom=list(lab_dom),
                                                                       stride=stride, arms=list(arm_keys), mileage=bool(use_mileage), complete=False))
    else:
        assert state["meta"]["epochs"] == epochs and state["meta"]["stride"] == stride, f"{path} was made with other epochs/stride: use the same settings or delete the file"
        state["common"] = common
        state["meta"]["arms"] = list(dict.fromkeys(list(state["meta"]["arms"]) + list(arm_keys)))
        state["meta"]["ks"] = list(dict.fromkeys(list(state["meta"]["ks"]) + list(ks)))
        state["names"] = list(dict.fromkeys(list(state["names"]) + names))
        state["meta"]["complete"] = False
    print(f"[ds{d} split {split_seed}] vehicles train/val/test = {n_tr_veh}/{n_va_veh}/{common['n_test_veh']} | test snippets {len(common['y'])} | "
          f"train snippets {len(common['y_tr'])} | Q_ref {common['q']:.2f} Ah", flush=True)
    t_all = time.time()
    for k in ks:
        full = (k == "all") or (k >= n_tr_veh)
        n_sub = N_SUB[k] if not QUICK else 1
        for sub in range(n_sub):
            unit0 = state["units"].get((k, sub))
            todo = [a for a in arms if unit0 is None or a["name"] not in unit0["P"]]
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
            if unit0 is not None:                                          # the same vehicles must come out again (same seeds)
                assert np.array_equal(unit["train_cars"], np.unique(W0["car_tr"][mtr])), "the vehicle subset differs from the saved one"
            for a in todo:
                t0 = time.time()
                ABL.update(_ABL_FULL); ABL.update(a["abl"])
                try:
                    torch.manual_seed(seed)
                    m = _mk(a["kind"], n_pack)
                    if a["pre"]:                                          # stage 1: laboratory only; stage 2: labeled field snippets only, smaller step
                        fit_lab(a["kind"], m, W0["LTR"], max(1, epochs // 3), bs, seed)
                        fit_joint(a["kind"], m, None, TRs, W0["TR"], full, VAs, epochs, bs_f, patience, seed, use_lab=False, lr=3e-4)
                    else:
                        fit_joint(a["kind"], m, W0["LTR"] if a["use_lab"] else None, TRs, W0["TR"], full, VAs, epochs, bs_f, patience, seed,
                                  w=a["w"], use_lab=a["use_lab"], lab_w=a["lab_w"], cons_w=a["cons"], pool_seg=W0["seg_tr"])
                    unit["P"][a["name"]] = np.asarray(_predict_many(a["kind"], m, W0["tes"]), np.float32)
                    unit["V"][a["name"]] = np.asarray(_predict(a["kind"], m, W0["VA"]), np.float32)
                finally:
                    ABL.update(_ABL_FULL)
                del m
                torch.cuda.empty_cache()
                unit["secs"][a["name"]] = time.time() - t0
                print(f"  [ds{d} s{split_seed}] k={k} run {sub + 1}/{n_sub} | {a['name']} done ({time.time() - t0:.0f}s) | total {(time.time() - t_all) / 60:.1f} min", flush=True)
            if not full:
                del TRs, VAs
            state["units"][(k, sub)] = unit
            _atomic_dump(state, path)                                     # every finished run is safe on disk
    state["meta"]["complete"] = True
    _atomic_dump(state, path)
    _free(W0)
    return state


# ----------------------------------------------------------------------------------------------
# report: snippet level and session level, separately; the law with one number; the pre-specified rule
# ----------------------------------------------------------------------------------------------
def _sess_mean(codes, n, valid, vals):
    """mean of vals over the valid snippets of every session + number of valid snippets."""
    w = valid.astype(np.float64)
    nv = np.bincount(codes, weights=w, minlength=n)
    sm = np.bincount(codes, weights=np.where(valid, vals, 0.0), minlength=n)
    with np.errstate(all="ignore"):
        return nv, sm / nv


def canonical_method_name(name):
    """Map previously saved arm labels to the current manuscript terminology."""
    name = str(name)
    transfer_suffix = " lab-pretrain, fine-tune on field"
    if name.endswith(transfer_suffix):
        if "PINN" in name or name.startswith("physics-regularized"):
            return "physics-regularized transformer" + transfer_suffix
        return "Proposed method" + transfer_suffix
    for suffix in (
        " field-only, no rho",
        " field-only + rho",
        " field-only, no physics tokens",
        " field-only, no pack tokens",
        " field-only, no waveform tokens",
    ):
        if name.endswith(suffix):
            return "Proposed method" + suffix
    return name


def evaluate_state(state):
    """Per run and arm: snippet RMSE (all test snippets), session RMSE (sessions with >= 3 valid snippets) in SOH points (100 x fraction)."""
    c = state["common"]
    y, ib = c["y"].astype(np.float64), c["ib"] & np.isfinite(c["rho_te"])
    codes, uniq = pd.factorize(c["seg"])
    n = len(uniq)
    cnt = np.bincount(codes, minlength=n)
    y_s = np.bincount(codes, weights=y, minlength=n) / cnt
    nv, lr_s = _sess_mean(codes, n, ib, np.log(np.where(ib, c["rho_te"], 1.0)))
    use = nv >= MIN_SEG_EV
    law_te = np.exp(lr_s / c["s_lab"])
    codes_tr, uniq_tr = pd.factorize(c["seg_tr"])
    n_tr = len(uniq_tr)
    ib_tr = np.isfinite(c["rho_tr"])
    nv_tr, lr_tr = _sess_mean(codes_tr, n_tr, ib_tr, np.log(np.where(ib_tr, c["rho_tr"], 1.0)))
    ytr_s = np.bincount(codes_tr, weights=c["y_tr"].astype(np.float64), minlength=n_tr) / np.maximum(np.bincount(codes_tr, minlength=n_tr), 1)
    car_s_tr = pd.Series(c["car_tr"]).groupby(codes_tr).first().reindex(range(n_tr)).values
    law_tr = np.exp(lr_tr / c["s_lab"])
    rows = []
    for (k, sub), u in sorted(state["units"].items(), key=lambda t: (str(t[0][0]) == "all", t[0][0] if t[0][0] != "all" else 0, t[0][1])):
        sel = (nv_tr >= MIN_SEG_EV) & np.isin(car_s_tr, u["train_cars"])
        cc = float(np.median(ytr_s[sel] / law_tr[sel])) if sel.sum() > 0 else np.nan
        for name, P in u["P"].items():
            P = P.astype(np.float64)
            _, p_s = _sess_mean(codes, n, ib, P)
            rows.append(dict(k=k, run=sub, arm=canonical_method_name(name), snip=100 * float(np.sqrt(np.mean((P - y) ** 2))), sess=100 * float(np.sqrt(np.mean((p_s[use] - y_s[use]) ** 2)))))
        if not LAW_ROW:
            continue
        pl = cc * law_te
        rows.append(dict(k=k, run=sub, arm="lab law + 1 number", snip=np.nan, sess=100 * float(np.sqrt(np.mean((pl[use] - y_s[use]) ** 2))), c=cc))
    return pd.DataFrame(rows), dict(n_sessions=int(use.sum()), n_sessions_all=int(n), cover_snippets=float(use[codes].mean()), n_test_snippets=int(len(y)))


PAIRS_EV = [("Proposed method field-only + rho", "Proposed method field-only, no rho", "lab healthy curve as input (rho)"),
            ("Proposed method joint, no CORAL", "Proposed method field-only + rho", "laboratory snippets as extra training batches"),
            ("Proposed method lab-pretrain, fine-tune on field", "Proposed method field-only + rho", "laboratory weights as initialization"),
            ("Proposed method field-only + consistency", "Proposed method field-only + rho", "consistency loss (no laboratory knowledge)"),
            ("Proposed method lab-pretrain, fine-tune on field", "Proposed method field-only, no rho", "laboratory weights as initialization vs no laboratory knowledge"),
            ("Proposed method field-only + rho + mileage", "Proposed method field-only, no rho + mileage", "[mileage runs] lab healthy curve as input (rho)"),
            ("Proposed method lab-pretrain, fine-tune on field + mileage", "Proposed method field-only, no rho + mileage", "[mileage runs] laboratory weights as initialization vs no laboratory knowledge"),
            ("Proposed method lab-pretrain, fine-tune on field + mileage", "Proposed method field-only + rho + mileage", "[mileage runs] laboratory weights as initialization"),
            ("lab law + 1 number", "Proposed method field-only, no rho", "laboratory law + 1 number vs network without laboratory knowledge"),
            ("lab law + 1 number", "Proposed method field-only + rho", "laboratory law + 1 number vs network with rho")]


def report_ev(split_filter=None, quiet=False):
    summ, verdict = [], {}
    for d in DATASETS:
        evs = {}
        for s in (split_filter or SPLITS_R):
            p = f"{OUT_DIR}/ev_transformer_ds{d}_s{s}{SUF}{'_quick' if QUICK else ''}.pkl"
            paths = [p] if os.path.exists(p) else sorted(glob.glob(
                f"{OUT_DIR}/ev*_ds{d}_s{s}{SUF}{'_quick' if QUICK else ''}.pkl"
            ))
            if paths:
                evs[s] = pickle.load(open(paths[0], "rb"))
        if not evs:
            print(f"\nds{d}: no saved file found, skipped"); continue
        for s, st in evs.items():
            if not st["units"]:
                print(f"\nds{d} split {s}: no finished run yet"); continue
            df, info = evaluate_state(st)
            c = st["common"]
            if quiet:
                for lvl_col in ("sess",):
                    for A_, B_, why in PAIRS_EV:
                        for k in dict.fromkeys(df.k):
                            a_ = df[(df.arm == A_) & (df.k == k)].set_index("run").sess; b_ = df[(df.arm == B_) & (df.k == k)].set_index("run").sess
                            j = a_.index.intersection(b_.index)
                            if len(j):
                                verdict.setdefault((d, k, A_, B_), {})[s] = bool(np.mean((a_[j] - b_[j]).values <= -THR_EV) >= FRAC_EV)
                continue
            print(f"\n=============== ds{d} | split {s} | {c['n_train_veh']}/{c['n_val_veh']}/{c['n_test_veh']} vehicles train/val/test | Q_ref {c['q']:.2f} Ah | "
                  f"s_lab {c['s_lab']:.3f} | {'COMPLETE' if st['meta'].get('complete') else 'PARTIAL'} ===============")
            print(f"   test: {info['n_test_snippets']} snippets; session level uses {info['n_sessions']} of {info['n_sessions_all']} sessions "
                  f"(>= {MIN_SEG_EV} valid snippets) = {100 * info['cover_snippets']:.0f} % of the test snippets")
            arms_in = list(dict.fromkeys(df.arm))
            ks_in = list(dict.fromkeys(df.k))
            for lvl, col in (("SESSION level RMSE (SOH points), mean +- sd over runs", "sess"), ("SNIPPET level RMSE (SOH points), all test snippets", "snip")):
                print(f"\n   {lvl}")
                print("   " + "arm".ljust(40) + "".join(f"k={str(k):>5s}".rjust(15) for k in ks_in))
                for a in arms_in:
                    cells = []
                    for k in ks_in:
                        v = df[(df.arm == a) & (df.k == k)][col].dropna()
                        cells.append(f"{v.mean():6.3f}+-{v.std(ddof=0):4.2f}" if len(v) else "      -      ")
                    print("   " + a.ljust(40) + "".join(x.rjust(15) for x in cells))
                    if col == "sess":
                        for k in ks_in:
                            v = df[(df.arm == a) & (df.k == k)]
                            summ.append(dict(dataset=d, split=s, k=str(k), arm=a, sess_rmse=v.sess.mean(), sess_sd=v.sess.std(ddof=0),
                                             snip_rmse=v.snip.mean() if v.snip.notna().any() else np.nan, n_runs=len(v), n_test_sessions=info["n_sessions"],
                                             complete=st["meta"].get("complete", False)))
            print("\n   paired comparisons (session level):  share of runs in which A is lower than B by >= %.2f points | mean difference A - B" % THR_EV)
            for A_, B_, why in PAIRS_EV:
                if A_ not in arms_in or B_ not in arms_in:
                    continue
                line = []
                for k in ks_in:
                    a_ = df[(df.arm == A_) & (df.k == k)].set_index("run").sess
                    b_ = df[(df.arm == B_) & (df.k == k)].set_index("run").sess
                    j = a_.index.intersection(b_.index)
                    if len(j) == 0:
                        line.append("   -   "); continue
                    diff = (a_[j] - b_[j]).values
                    ok = float(np.mean(diff <= -THR_EV)) >= FRAC_EV
                    verdict.setdefault((d, k, A_, B_), {})[s] = ok
                    line.append(f"{100 * np.mean(diff <= -THR_EV):3.0f}% {diff.mean():+.2f}{'*' if ok else ' '}")
                print(f"     {A_[:38]:38s} vs {B_[:26]:26s} | " + " | ".join(f"k={str(k)} {x}" for k, x in zip(ks_in, line)))
            print("     (* = rule met in this split)")
        # one line per comparison across the splits (only when >= 3 splits exist)
        if len(evs) >= 3:
            print(f"\n   ds{d}: RULE over {len(evs)} splits (established only if met in >= 3 splits)")
            for (dd, k, A_, B_), v in verdict.items():
                if dd == d:
                    n_ok = sum(v.values())
                    print(f"     k={str(k):>3s} | {A_[:36]:36s} vs {B_[:26]:26s} | {n_ok}/{len(v)} splits -> {'ESTABLISHED' if n_ok >= 3 else 'not established'}")
    if summ:
        pd.DataFrame(summ).to_csv(f"{OUT_DIR}/ev_transformer_summary{SUF}.csv", index=False)
        print(f"\nsummary table written to {OUT_DIR}/ev_transformer_summary{SUF}.csv")


def main_ev():
    EV_DIR = globals().get("EV_DIR", os.environ.get("EV_DIR", "./data/ev_cache"))
    LAB_NPZ = globals().get("LAB_NPZ", os.environ.get("LAB_NPZ", "./data/tju_snippets.npz"))
    print("started: loading the laboratory data (1-3 minutes) ...", flush=True)
    lab_ = dict(np.load(LAB_NPZ))
    ks = ("all",) if QUICK else KS_ALL
    for s in (SPLITS_R[:1] if QUICK else SPLITS_R):
        for d in DATASETS:
            X, meta = load_ev(EV_DIR, d)
            print(f"\n################ ds{d} | split {s} | {len(meta.car.unique())} vehicles, {int((meta.capacity > 0).sum())} labeled snippets "
                  f"({meta.attrs.get('n_removed_labels', 0)} labels outside {CAP_MIN}-{CAP_MAX} Ah removed) | arms {ARM_SEL} | budgets {list(ks)} ################", flush=True)
            path = f"{OUT_DIR}/ev_transformer_ds{d}_s{s}{SUF}{'_quick' if QUICK else ''}.pkl"
            t0 = time.time()
            run_ev_transformer(d, X, meta, lab_, ARM_SEL, ks, s, (1 if QUICK else 20), path, use_mileage=USE_MIL)
            print(f"ds{d} split {s} finished in {(time.time() - t0) / 3600:.2f} h  ->  {path}", flush=True)
            del X
        report_ev(split_filter=(s,))
    if len(SPLITS_R) >= 3 and not QUICK:
        report_ev(quiet=True)




