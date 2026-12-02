"""Utilities for separate PNG panels and shared legend strips."""

# ================================================================
# CELL 0 -- SETUP + DATA LOAD  (sirf EK DAFa chalao; koi figure nahi banta)
#    is cell mein: style, paths, result files (pkl/csv) load, lab + field
#    data load, aur tamam panel-banane wale functions.
#    is ke baad jis figure ka cell chahiye wo chalao (kisi bhi order mein).
#    NOTE: panels ke ANDAR koi (a),(b),(c) letter NAHI likha jata --
#    letters LaTeX ki subfigure captions khud laga deti hain.
# ================================================================
import os, re, glob, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.linewidth": 0.7, "lines.linewidth": 1.4, "lines.markersize": 4,
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 300,
})

# ---------------- paths ----------------
FIGM = os.environ.get("FIG_DIR", "./outputs/figs_paper")          # yahan tamam panel PNG save honge
os.makedirs(FIGM, exist_ok=True)
OUT_DIR = os.environ.get("OUT_DIR", os.environ.get("OUT_DIR", "./outputs"))
OUT_DIR_ABL = os.environ.get("OUT_DIR_ABL", OUT_DIR)   # ablation pkl agar alag folder mein hain to yahan set karo
EV_DIR = globals().get("EV_DIR", os.environ.get("EV_DIR", "./data/ev_cache"))
LAB_NPZ = globals().get("LAB_NPZ", os.environ.get("LAB_NPZ", "./data/tju_snippets.npz"))

# ---------------- constants ----------------
DS = [1, 2]
SPLITS = [100, 103]
KS = ["1", "3", "10", "30", "all"]           # k ko hamesha string ki tarah use karte hain
KPOS = {k: i for i, k in enumerate(KS)}
MIN_SEG = 3                                   # session mein kam az kam itne valid snippets
DT = 10.0
CAP_MIN, CAP_MAX = 28.28, 46.23
BAND = (3.75, 4.10)
DN = {1: "D1", 2: "D2"}

# ---------------- arms (exact names jo training files mein hain) ----------------
MEAN = "mean predictor"
NR = "Proposed method field-only, no rho"
R = "Proposed method field-only + rho"
PT = "Proposed method lab-pretrain, fine-tune on field"
PP = "physics-regularized transformer lab-pretrain, fine-tune on field"
GCNN = "GCNN field-only (Lu 2024)"
GPR = "GPR (Li 2020)"
LAW = "lab law + 1 number"
ACOL = {NR: "#8C8C8C", R: "#4C72B0", PT: "#55A868", PP: "#C44E52",
        MEAN: "#555555", GCNN: "#8172B3", GPR: "#937860", LAW: "#E8A33D"}
AMARK = {NR: "s", R: "o", PT: "^", PP: "D", MEAN: "x", GCNN: "v", GPR: "P", LAW: "h"}
SHORT = {NR: "nr", R: "r", PT: "pt", PP: "pp", MEAN: "mean", GCNN: "GCNN", GPR: "GPR", LAW: "lab law"}
LAWC = "#E8A33D"
DCOL = {0: "#8C8C8C", 1: "#4C72B0", 2: "#DD8452"}       # 0 = laboratory, 1 = D1, 2 = D2
GRP_COL = {"cls": "#8C8C8C", "wav": "#4C72B0", "phy": "#55A868", "pack": "#E8A33D"}
CH_NAMES = ["V", "I", "SOC", "Vmax", "Vmin", "Tmax", "Tmin"]
PHY_NAMES = ["v_mean", "beta_n", "b1_n", "b2_n", "rho"]
PACK_NAMES = ["i_mean", "i_std", "t_max", "t_min", "soc_mean", "dSOC", "spread", "dQ_n"]
MUS = [MEAN, GCNN, GPR, R, PT, PP]            # external comparison ke methods (jo milein wahi plot honge)

# ---------------- save_panel: letter sirf FILE NAME ke liye ----------------
# LEGENDS[base] mein har figure ke SHARED legend entries jama hote hain:
# jo panel apna legend strip mein bhejna chahta hai wo ax._share_leg = True karta hai,
# phir save_panel us ka legend panel se hata kar strip ke liye sambhal leta hai.
LEGENDS = {}

def save_panel(fname, letter, draw, figsize=(3.4, 2.7)):
    # letter sirf file NAME ke liye hai -- panel ke andar kuch nahi likha jata,
    # kyunke (a), (b), (c) LaTeX ki subfigure captions khud laga deti hain.
    fig, ax = plt.subplots(figsize=figsize)
    draw(ax)
    if getattr(ax, "_share_leg", False):
        base = fname.rsplit("_", 1)[0]                 # fig2_main_results_a -> fig2_main_results
        lg = LEGENDS.setdefault(base, {})              # label -> handle (pehli occurrence rakho)
        leg = ax.get_legend()
        if leg is not None:
            hs = getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", [])
            ls_ = [t.get_text() for t in leg.get_texts()]
            for h, l in zip(hs, ls_):
                if l not in lg:
                    lg[l] = h
            leg.remove()                               # legend ab sirf strip mein aayega
    fig.savefig(f"{FIGM}/{fname}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", fname)

def save_legend(base):
    """figure ke shared legend ki horizontal strip PNG banao: <base>_legend.png
    (LaTeX mein: \\adjustbox{max width=\\textwidth}{\\includegraphics{<base>_legend}}\\\\[2pt])"""
    lg = LEGENDS.get(base, {})
    if not lg:
        print(f"save_legend: {base} ke liye koi legend entries nahi mili -- strip skip (pehle figure ke panels chalao)")
        return
    n = len(lg)
    fig = plt.figure(figsize=(max(1.6, 1.05 * n), 0.34))
    fig.legend(lg.values(), lg.keys(), loc="center", ncol=n, fontsize=7,
               frameon=False, handlelength=1.5, columnspacing=1.1, handletextpad=0.5)
    fig.savefig(f"{FIGM}/{base}_legend.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", base + "_legend.png")

# ================================================================
# result files (ev_transformer_*.pkl) dhoondna + load karna
# ================================================================
def _find_result_files(ext):
    roots = [r for r in (OUT_DIR, OUT_DIR_ABL, os.environ.get("OUT_DIR", "./outputs")) if os.path.isdir(r)]
    seen, out = set(), []
    def ok(p):
        b = os.path.basename(p)
        if "_quick" in b or "_mil" in b:
            return False
        if "miniconda" in p or "site-packages" in p:
            return False
        try:
            if os.path.getsize(p) > 3 * 1024 ** 3:
                return False
        except OSError:
            return False
        return True
    for r in roots:                                    # recursive scan; prefix-neutral for older local states
        for pattern in ("ev*.",):
            for p in glob.glob(os.path.join(r, "**", pattern + ext), recursive=True):
                if p not in seen and ok(p):
                    seen.add(p); out.append(p)
    for p in glob.glob("ev*." + ext):
        if p not in seen and ok(p):
            seen.add(p); out.append(p)
    return sorted(out)


def _sess_mean(codes, n, valid, vals):
    """har session ke valid snippets ka mean + valid snippets ki ginti."""
    w = valid.astype(np.float64)
    nv = np.bincount(codes, weights=w, minlength=n)
    sm = np.bincount(codes, weights=np.where(valid, vals, 0.0), minlength=n)
    with np.errstate(all="ignore"):
        return nv, sm / nv


def _session_cache(st):
    """ek state ka session-level saman: y_s, use mask, session rho, session car, aur law ke arrays."""
    c = st["common"]
    y = c["y"].astype(np.float64)
    ib = c["ib"] & np.isfinite(c["rho_te"])
    codes, _ = pd.factorize(c["seg"])
    n = int(codes.max()) + 1
    cnt = np.bincount(codes, minlength=n)
    y_s = np.bincount(codes, weights=y, minlength=n) / np.maximum(cnt, 1)
    nv, lr_s = _sess_mean(codes, n, ib, np.log(np.where(ib, c["rho_te"], 1.0)))
    use = nv >= MIN_SEG
    rho_s = np.exp(lr_s)
    car_s = pd.Series(np.asarray(c["car"])).groupby(codes).first().reindex(range(n)).values
    out = dict(y_s=y_s, use=use, rho_s=rho_s, car_s=car_s, codes=codes, ib=ib, y=y, rho_te=np.asarray(c["rho_te"], np.float64))
    # laboratory-law ke liye train-side arrays
    try:
        codes_tr, _ = pd.factorize(c["seg_tr"]); n_tr = int(codes_tr.max()) + 1
        ib_tr = np.isfinite(c["rho_tr"])
        nv_tr, lr_tr = _sess_mean(codes_tr, n_tr, ib_tr, np.log(np.where(ib_tr, c["rho_tr"], 1.0)))
        ytr_s = np.bincount(codes_tr, weights=c["y_tr"].astype(np.float64), minlength=n_tr) / np.maximum(np.bincount(codes_tr, minlength=n_tr), 1)
        car_s_tr = pd.Series(np.asarray(c["car_tr"])).groupby(codes_tr).first().reindex(range(n_tr)).values
        out.update(law_te=np.exp(lr_s / c["s_lab"]), law_tr=np.exp(lr_tr / c["s_lab"]),
                   ytr_s=ytr_s, car_s_tr=car_s_tr, nv_tr=nv_tr)
    except Exception:
        out.update(law_te=None)
    return out


def _collect():
    """tamam pkl files parho; har (dataset, split) ke liye states ko merge karo
    (rich file pehle; same arm+budget+run dobara na aaye) -> RUNS table, PS dict, SESS dict."""
    cand = {}
    for p in _find_result_files("pkl"):
        try:
            st = pickle.load(open(p, "rb"))
            if "units" not in st or "common" not in st:
                continue
        except Exception as e:
            print("skip (parhi nahi gayi):", p, "->", e)
            continue
        m = re.search(r"ds(\d+)[^\d]*_s(\d+)", os.path.basename(p))
        if m:
            d, s = int(m.group(1)), int(m.group(2))
        else:                                          # naam se na mile to state ke meta se
            d, s = int(st["meta"].get("dataset", 0)), int(st["meta"].get("split", 0))
        if d not in DS or s not in SPLITS:
            continue
        cand.setdefault((d, s), []).append((len(st["units"]), p, st))
    rows, PS, SESS = [], {}, {}
    for (d, s), lst in sorted(cand.items()):
        lst.sort(key=lambda t: -t[0])                  # richest file pehle
        print(f"ds{d} split {s}: {len(lst)} file(s); sab se bhari: {os.path.basename(lst[0][1])} ({lst[0][0]} runs)")
        seen = set()
        for _, p, st in lst:
            try:
                sess = _session_cache(st)
            except Exception as e:
                print("session cache fail:", p, "->", e); continue
            SESS.setdefault((d, s), sess)
            for (k, sub), u in st["units"].items():
                kk = str(k)
                for saved_arm, P in u["P"].items():
                    arm = canonical_method_name(saved_arm)
                    key = (arm, kk, sub)
                    if key in seen:
                        continue
                    seen.add(key)
                    P = np.asarray(P, np.float64)
                    _, p_s = _sess_mean(sess["codes"], len(sess["y_s"]), sess["ib"], P)
                    us = sess["use"]
                    err = p_s[us] - sess["y_s"][us]
                    rows.append(dict(d=d, s=s, k=kk, run=int(sub), arm=arm,
                                     rmse=100 * float(np.sqrt(np.mean(err ** 2))),
                                     mae=100 * float(np.mean(np.abs(err))),
                                     snip=100 * float(np.sqrt(np.mean((P - sess["y"]) ** 2))),
                                     secs=float(u.get("secs", {}).get(saved_arm, np.nan))))
                    PS[(d, s, kk, int(sub), arm)] = (p_s[us].astype(np.float32),
                                                     sess["y_s"][us].astype(np.float32),
                                                     sess["car_s"][us])
                # laboratory-law baseline (is unit ki train cars se calibrate)
                if sess.get("law_te") is not None and (LAW, kk, sub) not in seen:
                    try:
                        sel = (sess["nv_tr"] >= MIN_SEG) & np.isin(sess["car_s_tr"], np.asarray(u["train_cars"]))
                        if sel.sum() > 0:
                            cc = float(np.median(sess["ytr_s"][sel] / sess["law_tr"][sel]))
                            pred = cc * sess["law_te"]
                            us = sess["use"]
                            err = pred[us] - sess["y_s"][us]
                            rows.append(dict(d=d, s=s, k=kk, run=int(sub), arm=LAW,
                                             rmse=100 * float(np.sqrt(np.mean(err ** 2))),
                                             mae=100 * float(np.mean(np.abs(err))),
                                             snip=np.nan, secs=np.nan))
                            seen.add((LAW, kk, sub))
                    except Exception:
                        pass
    return pd.DataFrame(rows), PS, SESS


def _csv_rows(RUNS_list):
    """GCNN / GPR jaise external results ev_transformer_*.csv se (fuzzy column names)."""
    found = 0
    for p in _find_result_files("csv"):
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        low = {c.lower().strip(): c for c in df.columns}
        def pick(*keys):
            for k in keys:
                for lc, orig in low.items():
                    if k in lc:
                        return orig
            return None
        cd, cs = pick("dataset", "ds"), pick("split")
        ck, ca = pick("budget", "k"), pick("arm", "method", "model")
        cr, cm = pick("sess_rmse", "rmse"), pick("sess_mae", "mae")
        if cd is None or ck is None or ca is None or cr is None:
            continue
        for _, r0 in df.iterrows():
            astr = str(r0[ca])
            al = astr.lower()
            if "gcnn" in al or "lu" in al:
                arm = GCNN
            elif "gpr" in al or "gaussian" in al or "li" in al:
                arm = GPR
            else:
                continue
            try:
                d = int(re.sub(r"\D", "", str(r0[cd])))
            except Exception:
                continue
            if d not in DS:
                continue
            try:
                s = int(r0[cs]) if cs is not None else SPLITS[0]
            except Exception:
                s = SPLITS[0]
            kk = str(r0[ck]).strip().replace(".0", "")
            if kk not in KS:
                continue
            try:
                rm = float(r0[cr])
            except Exception:
                continue
            if rm < 1.5:                                # fraction diya ho to points mein
                rm *= 100
            ma = np.nan
            if cm is not None:
                try:
                    ma = float(r0[cm]); ma = ma * 100 if ma < 1.5 else ma
                except Exception:
                    pass
            RUNS_list.append(dict(d=d, s=s, k=kk, run=0, arm=arm, rmse=rm, mae=ma, snip=np.nan, secs=np.nan))
            found += 1
    if found:
        print(f"csv se {found} external rows mili (GCNN/GPR)")


RUNS, PS, SESS = _collect()
if len(RUNS) == 0:
    print("!! koi ev_transformer_*.pkl result file nahi mili -- result wale panels (fig1 h,i / fig2-6) nahi ban sakte.")
    print("   Search locations:", OUT_DIR, ",", OUT_DIR_ABL, ", analysis directory, cwd")
else:
    _tmp = []
    _csv_rows(_tmp)
    if _tmp:
        RUNS = pd.concat([RUNS, pd.DataFrame(_tmp)], ignore_index=True)
    print(f"RUNS: {len(RUNS)} rows | arms milin: {sorted(RUNS.arm.unique())}")
    print(f"      coverage (d, split): {sorted(SESS.keys())}")

# ================================================================
# laboratory (TJU) data + slope features + healthy reference curve
# ================================================================
def lab_channels(lab, idx, seed=0):
    """(n, 128, 2): V (field-jaisi 0.5 mV noise + 1 mV quantisation) aur I / window capacity."""
    rng = np.random.default_rng(seed)
    V = np.round(lab["V"][idx].astype(np.float64) + rng.normal(0, 0.0005, (len(idx), 128)), 3).astype(np.float32)
    I = (lab["I"][idx] / lab["qref"][idx][:, None]).astype(np.float32)
    return np.stack([V, I], -1)


def slope_feats(V, I, qref, dt=DT):
    """scale-free slope features (charge window units mein, qref se divide)."""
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


def in_band(F_):
    return (F_.beta_n.notna() & (F_.v_mean >= BAND[0]) & (F_.v_mean < BAND[1])).values


def healthy_curve(Fl, yl, ok, width=0.025, q=0.8):
    """har voltage bin mein healthiest 20% lab snippets ka median slope."""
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


LAB = None           # dict: Fl (features), yl, rho_l, okl, cen, med
if os.path.exists(LAB_NPZ):
    _lab = dict(np.load(LAB_NPZ))
    _ncm = np.flatnonzero(np.asarray(_lab["domain"]) == 1)          # sirf NCM cells
    _rng = np.random.default_rng(0)
    _li = np.sort(_rng.choice(_ncm, size=min(60000, len(_ncm)), replace=False))
    _Lc = lab_channels(_lab, _li)
    _Fl = slope_feats(_Lc[:, :, 0].astype(np.float64), _lab["I"][_li].astype(np.float64),
                      _lab["qref"][_li].astype(np.float64))
    _yl = _lab["y"][_li].astype(np.float64)
    _okl = np.array(in_band(_Fl), dtype=bool)
    _cen, _med = healthy_curve(_Fl, _yl, _okl)
    with np.errstate(all="ignore"):
        _rho_l = np.interp(_Fl.v_mean.values, _cen, _med) / _Fl.beta_n.values
    _im = _lab["I"][_li].astype(np.float64).mean(1) / _lab["qref"][_li].astype(np.float64)
    if np.nanmedian(_im) > 100:                      # mA/Ah -> A/Ah
        _im = _im / 1000.0
    LAB = dict(Fl=_Fl, yl=_yl, okl=_okl, cen=_cen, med=_med, rho_l=_rho_l, im=_im)
    print(f"lab: {len(_li)} NCM snippets, healthy curve bins = {len(_cen)}")
else:
    print("!! lab file nahi mili:", LAB_NPZ, "-- figB/figC/figD/fig1c nahi ban sakte")


# ================================================================
# field (D1/D2) data: snippet examples + distribution features
# ================================================================
def load_ev(out_dir, d, clean=True):
    X = np.load(f"{out_dir}/ds{d}_X.npy", mmap_mode="r")
    meta = pd.read_csv(f"{out_dir}/ds{d}_meta.csv", dtype={"label_str": str})
    meta["label_str"] = meta["label_str"].fillna("0")
    meta["anom"] = meta.label_str.str[0] == "1"
    if clean:
        bad = (meta.capacity > 0) & ((meta.capacity < CAP_MIN) | (meta.capacity > CAP_MAX))
        meta.loc[bad, "capacity"] = 0.0
    return X, meta


def early_q0(meta):
    """dataset ki reference window capacity: labeled cars ki shuru ki 10% capacity ka median."""
    lab = meta[meta.capacity > 0].sort_values(["car", "charge_segment"])
    vals = [g.capacity.iloc[:max(3, len(g) // 10)].median() for _, g in lab.groupby("car") if len(g) >= 10]
    return float(np.median(vals)) if vals else np.nan


EV = {}              # d -> (X, meta, q0)
FFEATS = {}          # d -> sampled per-snippet features (v_mean, i_mean/q0, soh)
for _d in DS:
    try:
        _X, _meta = load_ev(EV_DIR, _d)
        _q0 = early_q0(_meta)
        EV[_d] = (_X, _meta, _q0)
        _rng = np.random.default_rng(_d)
        _idx = np.sort(_rng.choice(len(_meta), size=min(20000, len(_meta)), replace=False))
        _x = np.asarray(_X[_idx], dtype=np.float64)
        _soh = _meta.capacity.values[_idx] / _q0
        FFEATS[_d] = dict(v_mean=_x[:, :, 0].mean(1), i_mean=(-_x[:, :, 1]).mean(1) / _q0,
                          soh=_soh, has_lab=_meta.capacity.values[_idx] > 0)
        print(f"D{_d}: {len(_meta)} snippets ({int((_meta.capacity > 0).sum())} labeled), q0 = {_q0:.2f} Ah")
    except Exception as e:
        print(f"!! D{_d} field data nahi mila ({EV_DIR}/ds{_d}_X.npy) ->", e)


def pick_snippet(d, seed=0):
    """ek labeled snippet jo band ke achhe hisse ko cover kare (example panels ke liye)."""
    X, meta, q0 = EV[d]
    rng = np.random.default_rng(seed)
    labidx = np.flatnonzero(meta.capacity.values > 0)
    best = labidx[0]
    for _ in range(400):
        i = int(rng.choice(labidx))
        v = np.asarray(X[i, :, 0], dtype=np.float64)
        if v.min() < 3.85 and v.max() > 4.0 and np.isfinite(v).all():
            return i
    return int(best)

# ================================================================
# RUNS table se data nikalne ke chhote helpers
# ================================================================
def have(arm):
    return len(RUNS) and arm in set(RUNS.arm)

HERO = PP if have(PP) else (PT if have(PT) else R)     # hero arm: pp, warna pt, warna r

def curve_stat(d, arm, metric="rmse"):
    """(ks, mean, sd) -- runs + splits ke upar."""
    df = RUNS[(RUNS.d == d) & (RUNS.arm == arm)]
    ks = [k for k in KS if (df.k == k).any()]
    m = np.array([df[df.k == k][metric].mean() for k in ks])
    sd = np.array([df[df.k == k][metric].std(ddof=0) for k in ks])
    return ks, m, sd

def paired_diff(d, A, B, k, metric="rmse"):
    """same (split, run) mein A - B (positive = A zyada kharaab)."""
    a = RUNS[(RUNS.d == d) & (RUNS.arm == A) & (RUNS.k == k)]
    b = RUNS[(RUNS.d == d) & (RUNS.arm == B) & (RUNS.k == k)]
    j = a.merge(b, on=["s", "run"], suffixes=("_a", "_b"))
    return (j[metric + "_a"] - j[metric + "_b"]).values

def cloud_points(d, k, arm):
    """session-level (true, pred) pools over splits+runs; SOH points mein."""
    ys, ps = [], []
    for (dd, ss, kk, rr, aa), (p_u, y_u, c_u) in PS.items():
        if dd == d and kk == str(k) and aa == arm:
            ys.append(y_u); ps.append(p_u)
    if not ys:
        return None, None
    return 100 * np.concatenate(ys), 100 * np.concatenate(ps)

def _need_runs():
    if not len(RUNS):
        raise SystemExit("koi result data nahi (ev_transformer pkl nahi mili) -- sirf Section 2 wale figures ban sakte hain.")


# ================================================================
# panel functions -- fig1
# ================================================================
def p1_voltage(ax):
    i = pick_snippet(1, seed=3)
    ax.plot(np.asarray(EV[1][0][i, :, 0]), color=DCOL[1], lw=1.2)
    ax.set_xlabel("Sample (10 s)"); ax.set_ylabel("Voltage (V)")

def p1_current(ax):
    i = pick_snippet(1, seed=3)
    ax.plot(-np.asarray(EV[1][0][i, :, 1]), color=DCOL[1], lw=1.2)
    ax.set_xlabel("Sample (10 s)"); ax.set_ylabel("Current (A)")

def p_slopes_lab(ax):
    Fl, ok = LAB["Fl"], LAB["okl"]
    rng = np.random.default_rng(0)
    ii = rng.choice(np.flatnonzero(ok), size=min(4000, int(ok.sum())), replace=False)
    ax.plot(Fl.v_mean.values[ii], Fl.beta_n.values[ii], ".", ms=2, alpha=0.12, color=DCOL[0], rasterized=True)
    ax.plot(LAB["cen"], LAB["med"], color=GRP_COL["phy"], lw=1.8, label="healthy reference")
    ax.set_xlabel("Mean voltage (V)"); ax.set_ylabel(r"Slope $\beta_n$")
    ax.legend(loc="upper left")

def p_dist(d):
    def _f(ax):
        f = FFEATS[d]
        ax.hist(100 * f["soh"][f["has_lab"]], bins=30, color=DCOL[d], alpha=0.85)
        ax.set_xlabel("SOH (%)"); ax.set_ylabel("Snippets")
    return _f

def p_rho(d):
    def _f(ax):
        for s in SPLITS:
            if (d, s) in SESS:
                se = SESS[(d, s)]
                ax.plot(100 * se["y_s"][se["use"]], se["rho_s"][se["use"]], ".", ms=4, alpha=0.35, color=DCOL[d], rasterized=True)
        ax.set_xlabel("True session SOH (%)"); ax.set_ylabel(r"Session $\rho$")
    return _f

def p_box(d, arms=(NR, R, PT), metric="rmse"):
    def _f(ax):
        _need_runs()
        aa = [a for a in arms if have(a)]
        w = 0.8 / max(len(aa), 1)
        for ai, a in enumerate(aa):
            data, pos = [], []
            for k in KS:
                v = RUNS[(RUNS.d == d) & (RUNS.arm == a) & (RUNS.k == k)][metric].values
                if len(v):
                    data.append(v); pos.append(KPOS[k] + (ai - (len(aa) - 1) / 2) * w)
            if data:
                ax.boxplot(data, positions=pos, widths=w * 0.85, showfliers=False, patch_artist=True,
                           medianprops=dict(color="black", lw=1.0), boxprops=dict(facecolor=ACOL[a], alpha=0.75),
                           whiskerprops=dict(color=ACOL[a]), capprops=dict(color=ACOL[a]))
        ax.set_xticks(range(len(KS))); ax.set_xticklabels(KS)
        ax.set_xlabel("Labeled vehicles $k$"); ax.set_ylabel("Session RMSE (points)" if metric == "rmse" else "Session MAE (points)")
        if len(aa) > 1:
            ax.legend([plt.Line2D([0], [0], color=ACOL[a], lw=3) for a in aa], [SHORT[a] for a in aa], loc="upper right")
            ax._share_leg = True
    return _f


# ================================================================
# panel functions -- fig2 / fig6 (curves, benefit, violin, consistency, heat)
# ================================================================
def p_curves(d, metric="rmse", arms=(NR, R, PT, PP)):
    def _f(ax):
        _need_runs()
        for a in arms:
            if not have(a):
                continue
            ks, m, sd = curve_stat(d, a, metric)
            x = [KPOS[k] for k in ks]
            ax.plot(x, m, marker=AMARK[a], color=ACOL[a], label=SHORT[a])
            ax.fill_between(x, m - sd, m + sd, color=ACOL[a], alpha=0.15, linewidth=0)
        ax.set_xticks(range(len(KS))); ax.set_xticklabels(KS)
        ax.set_xlabel("Labeled vehicles $k$")
        ax.set_ylabel("Session RMSE (points)" if metric == "rmse" else "Session MAE (points)")
        ax.legend(loc="upper right")
        ax._share_leg = True
    return _f

def p_benefit(d, metric="rmse", arms=(R, PT)):
    def _f(ax):
        _need_runs()
        aa = [a for a in arms if have(a) and have(NR)]
        w = 0.8 / max(len(aa), 1)
        for ai, a in enumerate(aa):
            xs, ys, es = [], [], []
            for k in KS:
                df_ = paired_diff(d, NR, a, k, metric)
                if len(df_):
                    xs.append(KPOS[k] + (ai - (len(aa) - 1) / 2) * w)
                    ys.append(df_.mean()); es.append(df_.std(ddof=0))
            ax.bar(xs, ys, width=w * 0.85, yerr=es, color=ACOL[a], alpha=0.85, label=SHORT[a], error_kw=dict(lw=0.8))
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(KS))); ax.set_xticklabels(KS)
        ax.set_xlabel("Labeled vehicles $k$")
        ax.set_ylabel("RMSE improvement (points)" if metric == "rmse" else "MAE improvement (points)")
        if aa:
            ax.legend(loc="upper left")
            ax._share_leg = True
    return _f

def p_violin(d):
    def _f(ax):
        _need_runs()
        aa, data = [], []
        for a in (R, PT, PP):
            if not (have(a) and have(NR)):
                continue
            parts = [paired_diff(d, NR, a, k) for k in KS]
            parts = [x for x in parts if len(x)]
            if parts:
                aa.append(a); data.append(np.concatenate(parts))
        if data:
            vp = ax.violinplot(data, positions=range(len(data)), widths=0.75, showmeans=True)
            for b, a in zip(vp["bodies"], aa):
                b.set_facecolor(ACOL[a]); b.set_alpha(0.7)
            for part in ("cbars", "cmins", "cmaxes", "cmeans"):
                vp[part].set_color("#444444"); vp[part].set_linewidth(0.8)
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_xticks(range(len(data))); ax.set_xticklabels([SHORT[a] for a in aa])
        ax.set_ylabel("RMSE improvement over nr (points)")
    return _f

def p_consistency(d):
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
        ax.set_xlabel(f"Session RMSE, split {SPLITS[0]} (points)")
        ax.set_ylabel(f"Session RMSE, split {SPLITS[1]} (points)")
    return _f

def p_heat(ax):
    _need_runs()
    M = np.full((2, len(KS)), np.nan)
    for di, d in enumerate(DS):
        for ki, k in enumerate(KS):
            df_ = paired_diff(d, NR, HERO, k)
            if len(df_):
                M[di, ki] = df_.mean()
    im = ax.imshow(M, cmap="Greens", aspect="auto")
    ax.set_xticks(range(len(KS))); ax.set_xticklabels(KS)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["D1", "D2"])
    ax.set_xlabel("Labeled vehicles $k$")
    for di in range(2):
        for ki in range(len(KS)):
            if np.isfinite(M[di, ki]):
                ax.text(ki, di, f"{M[di, ki]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if M[di, ki] > np.nanmax(M) * 0.6 else "black")
    plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)


# ================================================================
# panel functions -- fig3 (prediction quality, arm r)
# ================================================================
def p_cloud(d, k, arm=R):
    def _f(ax):
        _need_runs()
        y, p = cloud_points(d, k, arm)
        if y is None:
            ax.text(0.5, 0.5, "data nahi", transform=ax.transAxes, ha="center"); return
        ax.plot(y, p, ".", ms=2.5, alpha=0.2, color=ACOL[arm], rasterized=True)
        lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
        ax.plot([lo, hi], [lo, hi], "--", color="#888888", lw=0.9)
        rm = float(np.sqrt(np.mean((p - y) ** 2)))
        ax.text(0.03, 0.97, f"RMSE = {rm:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=7)
        ax.set_xlabel("True session SOH (%)"); ax.set_ylabel("Predicted session SOH (%)")
    return _f

def p_bias(d, arm=R, ks=("1", "10", "all")):
    def _f(ax):
        _need_runs()
        mk = ["o", "s", "^"]
        for ki, k in enumerate(ks):
            y, p = cloud_points(d, k, arm)
            if y is None:
                continue
            e = p - y
            edges = np.arange(np.floor(y.min()) - 1, np.ceil(y.max()) + 2, 2.0)
            cen = 0.5 * (edges[1:] + edges[:-1])
            ib = np.clip(np.digitize(y, edges) - 1, 0, len(cen) - 1)
            cnt = np.bincount(ib, minlength=len(cen))
            mb = np.bincount(ib, weights=e, minlength=len(cen)) / np.maximum(cnt, 1)
            ok = cnt >= 5
            ax.plot(cen[ok], mb[ok], marker=mk[ki % 3], ms=3.5, lw=1.1, color=ACOL[{ "1": NR, "10": PT, "all": PP}.get(k, R)], label=f"k={k}")
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_xlabel("True session SOH (%)"); ax.set_ylabel("Mean signed error (points)")
        ax.legend(loc="best")
        ax._share_leg = True
    return _f

def p_cdf(d, k="10", arm=R):
    def _f(ax):
        _need_runs()
        y, p = cloud_points(d, k, arm)
        if y is None:
            ax.text(0.5, 0.5, "data nahi", transform=ax.transAxes, ha="center"); return
        e = np.sort(np.abs(p - y))
        ax.plot(e, np.linspace(0, 1, len(e)), color=ACOL[arm], lw=1.5)
        ax.set_xlabel("Absolute session error (points)"); ax.set_ylabel("Cumulative share")
        ax.set_xlim(left=0); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3, lw=0.4)
    return _f

# ================================================================
# panel functions -- fig4 (external comparison)
# ================================================================
def _mus_present():
    return [m for m in MUS if have(m)]

def p4_curves(d):
    def _f(ax):
        _need_runs()
        for a in _mus_present():
            ks, m, _ = curve_stat(d, a, "rmse")
            lw = 2.0 if a == HERO else 1.2
            ax.plot([KPOS[k] for k in ks], m, marker=AMARK[a], color=ACOL[a], lw=lw, label=SHORT[a])
        ax.set_yscale("log")
        ax.set_xticks(range(len(KS))); ax.set_xticklabels(KS)
        ax.set_xlabel("Labeled vehicles $k$"); ax.set_ylabel("Session RMSE (points, log)")
        ax.legend(loc="upper right", ncol=2)
        ax._share_leg = True
    return _f

def _settings_table():
    """har (d, s, k, arm) ka mean rmse/mae."""
    g = RUNS.groupby(["d", "s", "k", "arm"], as_index=False).agg(rmse=("rmse", "mean"), mae=("mae", "mean"))
    return g

def p4_score(ax):
    _need_runs()
    g = _settings_table()
    arms = _mus_present()
    scores = {a: [] for a in arms}
    for (d, s, k), sub in g.groupby(["d", "s", "k"]):
        sub = sub[sub.arm.isin(arms)]
        if len(sub) < 2:
            continue
        best = sub.rmse.min()
        for _, r0 in sub.iterrows():
            scores[r0.arm].append(r0.rmse / best)
    arms = [a for a in arms if len(scores[a]) >= 3]
    vals = [np.mean(scores[a]) for a in arms]
    order = np.argsort(vals)
    ax.bar([SHORT[arms[i]] for i in order], [vals[i] for i in order],
           color=[ACOL[arms[i]] for i in order], alpha=0.85)
    ax.axhline(1.0, color="black", lw=0.8, ls="--")
    ax.set_ylabel("Normalized RMSE score"); ax.tick_params(axis="x", rotation=45)

def p4_wins(ax):
    _need_runs()
    g = _settings_table()
    arms = _mus_present()
    wr, wm = {a: 0 for a in arms}, {a: 0 for a in arms}
    for _, sub in g.groupby(["d", "s", "k"]):
        sub = sub[sub.arm.isin(arms)]
        if len(sub) < 2:
            continue
        wr[sub.sort_values("rmse").arm.iloc[0]] += 1
        if sub.mae.notna().sum() >= 2:
            wm[sub.sort_values("mae").arm.iloc[0]] += 1
    x = np.arange(len(arms)); w = 0.38
    ax.bar(x - w / 2, [wr[a] for a in arms], width=w, color="#4C72B0", label="RMSE wins")
    ax.bar(x + w / 2, [wm[a] for a in arms], width=w, color="#DD8452", label="MAE wins")
    ax.set_xticks(x); ax.set_xticklabels([SHORT[a] for a in arms], rotation=45)
    ax.set_ylabel("Settings won"); ax.legend(loc="upper left")

def p4_winrate(ax):
    _need_runs()
    others = [m for m in _mus_present() if m != HERO]
    vals = []
    for m in others:
        diffs = []
        for d in DS:
            df_ = paired_diff(d, m, HERO, "all")       # m - hero (positive = hero behtar)
            if len(df_):
                diffs.append(df_ > 0)
        vals.append(100 * np.concatenate(diffs).mean() if diffs else np.nan)
    ax.barh([SHORT[m] for m in others], vals, color=[ACOL[m] for m in others], alpha=0.85)
    ax.set_xlim(0, 100); ax.set_xlabel(f"Paired runs won by {SHORT[HERO]} (%)")
    for i, v in enumerate(vals):
        if np.isfinite(v):
            ax.text(min(v + 1, 95), i, f"{v:.0f}%", va="center", fontsize=6.5)

def p4_time(d):
    def _f(ax):
        _need_runs()
        arms = [a for a in _mus_present() if RUNS[(RUNS.d == d) & (RUNS.arm == a)].secs.notna().any()]
        vals = [RUNS[(RUNS.d == d) & (RUNS.arm == a)].secs.mean() / 60 for a in arms]
        ax.bar([SHORT[a] for a in arms], vals, color=[ACOL[a] for a in arms], alpha=0.85)
        ax.set_ylabel("Training time per run (min)"); ax.tick_params(axis="x", rotation=45)
    return _f

def p4_snipsess(d):
    def _f(ax):
        _need_runs()
        for a in _mus_present():
            df_ = RUNS[(RUNS.d == d) & (RUNS.arm == a)].dropna(subset=["snip"])
            if len(df_):
                ax.plot(df_.snip, df_.rmse, AMARK[a], ms=3.5, alpha=0.6, color=ACOL[a], label=SHORT[a])
        ax.set_xlabel("Snippet-level RMSE (points)"); ax.set_ylabel("Session RMSE (points)")
        ax.legend(loc="upper left", ncol=2)
        ax._share_leg = True
    return _f


# ================================================================
# panel functions -- fig5 (ablation + physics)
# ================================================================
ABL_MATCH = [("no physics", "no physics"), ("no pack", "no pack"),
             ("no waveform", "no waveform"), ("no wave", "no waveform"), ("no rho", r"no $\rho$")]

def _ablation_arms(full):
    """RUNS mein mojood ablation arms dhoondo (fuzzy names)."""
    out = []
    for a in sorted(set(RUNS.arm)):
        al = a.lower()
        if a in (MEAN, NR, R, PT, PP, GCNN, GPR, LAW):
            continue
        for key, label in ABL_MATCH:
            if key in al:
                out.append((a, label)); break
    # unique labels, pehla match rakho
    seen, res = set(), []
    for a, l in out:
        if l not in seen:
            seen.add(l); res.append((a, l))
    return res

def _full_arm():
    for a in (PP, R, PT):
        if have(a):
            return a
    return None

def p_ablation(d, metric="rmse"):
    def _f(ax):
        _need_runs()
        full = _full_arm()
        abl = _ablation_arms(full)
        if full is None or not abl:
            ax.text(0.5, 0.5, "ablation results nahi mile\n(OUT_DIR_ABL check karo)", transform=ax.transAxes,
                    ha="center", va="center", fontsize=7)
            return
        ks = [k for k in KS if len(RUNS[(RUNS.d == d) & (RUNS.arm == full) & (RUNS.k == k)])]
        w = 0.8 / len(abl)
        for ai, (a, label) in enumerate(abl):
            xs, ys = [], []
            for k in ks:
                df_ = paired_diff(d, a, full, k, metric)     # ablation - full
                if len(df_):
                    xs.append(KPOS[k] + (ai - (len(abl) - 1) / 2) * w); ys.append(df_.mean())
            ax.bar(xs, ys, width=w * 0.85, alpha=0.85, label=label)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(KS))); ax.set_xticklabels(KS)
        ax.set_xlabel("Labeled vehicles $k$")
        ax.set_ylabel(("RMSE" if metric == "rmse" else "MAE") + f" change vs {SHORT[full]} (points)")
        ax.legend(loc="upper left", fontsize=6)
        ax._share_leg = True
    return _f

def p_law(d):
    def _f(ax):
        _need_runs()
        if not have(LAW):
            ax.text(0.5, 0.5, "law baseline compute nahi ho saki", transform=ax.transAxes, ha="center", fontsize=7)
            return
        for a in (LAW, NR, R, PT):
            if not have(a):
                continue
            ks, m, sd = curve_stat(d, a, "rmse")
            ax.plot([KPOS[k] for k in ks], m, marker=AMARK[a], color=ACOL[a],
                    ls="--" if a == LAW else "-", label=SHORT[a])
        ax.set_xticks(range(len(KS))); ax.set_xticklabels(KS)
        ax.set_xlabel("Labeled vehicles $k$"); ax.set_ylabel("Session RMSE (points)")
        ax.legend(loc="upper right")
        ax._share_leg = True
    return _f

def p_perveh(d, arm=PP, metric="mae"):
    def _f(ax):
        _need_runs()
        a_use = arm if have(arm) else (_full_arm() or R)
        vals = {}
        for (dd, ss, kk, rr, aa), (p_u, y_u, c_u) in PS.items():
            if dd == d and kk == "all" and aa == a_use:
                for car, ee in zip(c_u, np.abs(p_u - y_u)):
                    vals.setdefault(car, []).append(ee)
        if not vals:
            ax.text(0.5, 0.5, "data nahi", transform=ax.transAxes, ha="center"); return
        cars = sorted(vals, key=lambda c: -np.mean(vals[c]))
        v = 100 * np.array([np.mean(vals[c]) for c in cars])
        ax.bar(range(len(v)), v, color=ACOL.get(a_use, "#4C72B0"), width=0.9, alpha=0.85)
        ax.set_xlabel("Test vehicle (sorted)"); ax.set_ylabel(("MAE" if metric == "mae" else "RMSE") + " (points)")
        ax.set_xlim(-0.5, len(v) - 0.5)
    return _f

# ================================================================
# panel functions -- figB / figC / figD (Section 2)
# ================================================================
def pB_voltage(ax):
    i = pick_snippet(1, seed=11)
    ax.plot(np.asarray(EV[1][0][i, :, 0]), color=DCOL[1], lw=1.2)
    ax.set_xlabel("Sample (10 s)"); ax.set_ylabel("Voltage (V)")

def pB_current(ax):
    i = pick_snippet(1, seed=11)
    ax.plot(-np.asarray(EV[1][0][i, :, 1]), color=DCOL[1], lw=1.2)
    ax.set_xlabel("Sample (10 s)"); ax.set_ylabel("Current (A)")

def pB_qv(ax):
    i = pick_snippet(1, seed=11)
    v = np.asarray(EV[1][0][i, :, 0], dtype=np.float64)
    ii = -np.asarray(EV[1][0][i, :, 1], dtype=np.float64)
    q = np.cumsum(ii * DT / 3600.0)
    q = (q - q[0]) / max(q[-1] - q[0], 1e-9)
    ax.plot(v, q, ".", ms=2, color=DCOL[1], label="field snippet")
    m = (v >= BAND[0]) & (v <= BAND[1])
    if m.sum() >= 5:
        b, a = np.polyfit(v[m], q[m], 1)
        vv = np.linspace(v.min(), v.max(), 100)
        ax.plot(vv, a + b * vv, "--", color="black", lw=1.2, label="local fit")
    # healthy lab reference: healthy slope curve ko snippet ke voltage window pe integrate kar ke
    cen, med = LAB["cen"], LAB["med"]
    vv = np.linspace(v.min(), v.max(), 100)
    mr = np.interp(vv, cen, med)                     # window ke bahar edge value clamp
    q_ref = np.r_[0.0, np.cumsum(0.5 * (mr[1:] + mr[:-1]) * np.diff(vv))]
    q_ref = q_ref / max(q_ref[-1], 1e-9)
    ax.plot(vv, q_ref, color=GRP_COL["phy"], lw=1.6, label="healthy lab reference")
    ax.set_xlabel("Voltage (V)"); ax.set_ylabel("Charge (window units)")
    ax.legend(loc="upper left")

# ---- token strip (21 tokens: CLS + 7 waveform + 5 physics + 8 pack) ----
TOKENS = ([("CLS", "cls")] + [(n, "wav") for n in CH_NAMES] +
          [(n, "phy") for n in PHY_NAMES] + [(n, "pack") for n in PACK_NAMES])

def token_strip(ax, masked=(), y=0.0, h=1.0, fontsize=5.2):
    for i, (name, grp) in enumerate(TOKENS):
        col = GRP_COL[grp]
        off = grp in masked or name in masked
        ax.add_patch(FancyBboxPatch((i + 0.05, y), 0.9, h, boxstyle="round,pad=0.02",
                                    fc="white" if off else col, ec=col, lw=0.9,
                                    hatch="//" if off else None))
        ax.text(i + 0.5, y + h / 2, name, rotation=90, ha="center", va="center",
                fontsize=fontsize, color=col if off else "white")
    ax.set_xlim(-0.1, len(TOKENS) + 0.1)
    ax.set_ylim(-0.6, y + h + 0.9)
    ax.axis("off")

def pB_tokens(ax):
    token_strip(ax)
    ax.text(0.5, 1.45, "CLS", ha="center", fontsize=6, color=GRP_COL["cls"])
    ax.text(4.5, 1.45, "waveform x7", ha="center", fontsize=6.5, color=GRP_COL["wav"])
    ax.text(11.5, 1.45, "physics x5", ha="center", fontsize=6.5, color=GRP_COL["phy"])
    ax.text(17.0, 1.45, "pack x8", ha="center", fontsize=6.5, color=GRP_COL["pack"])

def _hist3(ax, lab_vals, d1_vals, d2_vals, xlabel, bins=40):
    for vals, c, lb in ((lab_vals, DCOL[0], "lab (TJU)"), (d1_vals, DCOL[1], "D1"), (d2_vals, DCOL[2], "D2")):
        vals = np.asarray(vals, float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            ax.hist(vals, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=c, label=lb)
            ax.hist(vals, bins=bins, density=True, histtype="step", color=c, lw=1.0)
    ax.set_xlabel(xlabel); ax.set_ylabel("Density")
    ax.legend(loc="best")
    ax._share_leg = True

def pC_v(ax):
    _hist3(ax, LAB["Fl"].v_mean.values[LAB["okl"]],
           FFEATS[1]["v_mean"], FFEATS[2]["v_mean"], "Mean cell voltage per snippet (V)")

def pC_crate(ax):
    _hist3(ax, LAB["im"][LAB["okl"]],
           FFEATS[1]["i_mean"], FFEATS[2]["i_mean"], "Mean current / pack capacity (1/h)")

def pC_soh(ax):
    _hist3(ax, 100 * LAB["yl"][LAB["okl"]],
           100 * FFEATS[1]["soh"][FFEATS[1]["has_lab"]],
           100 * FFEATS[2]["soh"][FFEATS[2]["has_lab"]], "SOH label (%)")

def pD_lab_rho(ax):
    ok = LAB["okl"] & np.isfinite(LAB["rho_l"]) & (LAB["rho_l"] > 0)
    rho = np.clip(LAB["rho_l"][ok], 0, np.nanquantile(LAB["rho_l"][ok], 0.995))
    ax.plot(100 * LAB["yl"][ok], rho, ".", ms=2.5, alpha=0.18, color=DCOL[0], rasterized=True)
    ax.set_xlabel("SOH label (%)"); ax.set_ylabel(r"$\rho$")

def pD_rho(d):
    def _f(ax):
        for s in SPLITS:
            if (d, s) in SESS:
                se = SESS[(d, s)]
                m = se["ib"] & np.isfinite(se["rho_te"]) & (se["rho_te"] > 0)
                idx = np.flatnonzero(m)
                if len(idx) > 6000:
                    idx = np.random.default_rng(d * 10 + s).choice(idx, 6000, replace=False)
                ax.plot(100 * se["y"][idx], se["rho_te"][idx], ".", ms=2.5, alpha=0.18, color=DCOL[d], rasterized=True)
        ax.set_xlabel("SOH label (%)"); ax.set_ylabel(r"$\rho$")
    return _f

# ================================================================
# schematic helpers + builders (fig_pipeline, fig_architecture, fig_batches)
# ================================================================
def box(ax, x, y, w, h, text, fc, fs=7, tc="black", lw=1.0, ec=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec or fc, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)

def arrow(ax, x1, y1, x2, y2, color="#444444", ls="-", lw=1.2, label=None, fs=6, dy=0.16):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10,
                                 color=color, lw=lw, linestyle=ls, shrinkA=2, shrinkB=2))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, fontsize=fs, color=color, ha="center")

def DTv(ax, x, y, w, h, color="#4C72B0"):
    """mini charging-voltage glyph (schematics ke andar chhoti curve)."""
    t = np.linspace(0, 1, 40)
    ax.plot(x + w * t, y + h * (0.15 + 0.7 / (1 + np.exp(-8 * (t - 0.5)))), color=color, lw=1.0)

def draw_pipeline(ax):
    ax.set_xlim(0, 20); ax.set_ylim(0, 6.6); ax.axis("off")
    box(ax, 0.3, 4.3, 4.2, 1.6, "TJU laboratory\ncells (NCM)", "#EAEAEA", fs=7.5)
    box(ax, 0.3, 0.7, 4.2, 1.6, "field fleets\nD1 and D2", "#E3EDF7", fs=7.5)
    DTv(ax, 0.7, 4.7, 1.0, 0.7, color=DCOL[0]); DTv(ax, 0.7, 1.1, 1.0, 0.7, color=DCOL[1])
    box(ax, 5.6, 2.5, 4.6, 1.6, "charging snippets\nsame tokenization\n(21 tokens)", "#F3EAF5", fs=7.5)
    box(ax, 11.4, 2.5, 4.0, 1.6, "Proposed method\ntransformer encoder", "#EFE7F5", fs=7.5)
    box(ax, 16.3, 2.5, 3.4, 1.6, "SOH head\nmean + log-variance", "#F7E9D7", fs=7.5)
    arrow(ax, 4.5, 5.1, 5.6, 3.9)
    arrow(ax, 4.5, 1.5, 5.6, 2.7)
    arrow(ax, 10.2, 3.3, 11.4, 3.3)
    arrow(ax, 15.4, 3.3, 16.3, 3.3)
    arrow(ax, 2.4, 5.9, 12.4, 4.3, color=GRP_COL["phy"], ls="-", lw=1.4)
    ax.text(7.2, 5.35, r"healthy curve $\rightarrow$ $\rho$ token (feature level)", fontsize=6, color=GRP_COL["phy"], ha="center")
    arrow(ax, 3.6, 5.9, 13.4, 4.3, color="#8172B3", ls="--", lw=1.4)
    ax.text(10.4, 6.15, "laboratory pre-training (weight level)", fontsize=6, color="#8172B3", ha="center")
    box(ax, 16.3, 0.4, 3.4, 1.2, "session fusion\nvehicle SOH", "#DDEBD9", fs=7)
    arrow(ax, 18.0, 2.5, 18.0, 1.6)

def draw_architecture(ax):
    ax.set_xlim(0, 20); ax.set_ylim(0, 9.4); ax.axis("off")
    # inputs
    box(ax, 0.3, 6.9, 4.6, 1.7, "waveform channels\nV, I, SOC, Vmax, Vmin,\nTmax, Tmin (128 each)", "#DCE6F2", fs=6.5)
    box(ax, 0.3, 3.9, 4.6, 1.7, "physics features\n$v_{mean}$, $\\beta_n$, $b_{1n}$,\n$b_{2n}$, $\\rho$", "#E3F0E3", fs=6.5)
    box(ax, 0.3, 0.9, 4.6, 1.7, "pack features\n$i_{mean}$, $i_{std}$, $t_{max}$, $t_{min}$,\n$soc_{mean}$, dSOC, spread, $dQ_n$", "#F8ECD9", fs=6.5)
    # embeddings
    box(ax, 6.1, 6.9, 4.2, 1.7, "shared BiLSTM (16)\nmean over time\nlinear to 64-d", "#EDEDED", fs=6.5)
    box(ax, 6.1, 3.9, 4.2, 1.7, "learned affine map\n(value w + b)", "#EDEDED", fs=6.5)
    box(ax, 6.1, 0.9, 4.2, 1.7, "learned affine map\n(value w + b)", "#EDEDED", fs=6.5)
    # tokens
    box(ax, 11.5, 7.2, 2.6, 1.1, "7 channel\ntokens", GRP_COL["wav"], fs=6.5, tc="white")
    box(ax, 11.5, 4.2, 2.6, 1.1, "5 physics\ntokens", GRP_COL["phy"], fs=6.5, tc="white")
    box(ax, 11.5, 1.2, 2.6, 1.1, "8 pack\ntokens", GRP_COL["pack"], fs=6.5, tc="white")
    box(ax, 11.5, 8.5, 2.6, 0.8, "[CLS] token", GRP_COL["cls"], fs=6.5, tc="white")
    # encoder
    ax.add_patch(FancyBboxPatch((15.0, 0.7), 3.2, 7.6, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="#F1EAF8", ec="#8172B3", lw=1.2))
    ax.text(16.6, 7.9, "transformer\nencoder x2", ha="center", fontsize=7, color="#5B4B8A", fontweight="bold")
    box(ax, 15.3, 6.3, 2.6, 0.8, "LayerNorm", "#FFFFFF", fs=6, ec="#8172B3")
    box(ax, 15.3, 5.1, 2.6, 0.9, "multi-head\nself-attention (4)", "#FFFFFF", fs=6, ec="#8172B3")
    box(ax, 15.3, 3.9, 2.6, 0.8, "LayerNorm", "#FFFFFF", fs=6, ec="#8172B3")
    box(ax, 15.3, 2.7, 2.6, 0.9, "feed-forward (128)", "#FFFFFF", fs=6, ec="#8172B3")
    ax.text(16.6, 1.5, "absent tokens are\nmasked in attention", ha="center", fontsize=5.5, style="italic", color="#666666")
    # head
    box(ax, 18.45, 5.2, 1.5, 2.1, "SOH\nhead\n$\\mu$,\nlog $\\sigma^2$", "#F7E9D7", fs=6)
    # arrows
    arrow(ax, 4.9, 7.75, 6.1, 7.75); arrow(ax, 4.9, 4.75, 6.1, 4.75); arrow(ax, 4.9, 1.75, 6.1, 1.75)
    arrow(ax, 10.3, 7.75, 11.5, 7.75); arrow(ax, 10.3, 4.75, 11.5, 4.75); arrow(ax, 10.3, 1.75, 11.5, 1.75)
    arrow(ax, 14.1, 7.75, 15.0, 6.9); arrow(ax, 14.1, 4.75, 15.0, 4.6); arrow(ax, 14.1, 1.75, 15.0, 2.3)
    arrow(ax, 12.8, 8.5, 15.4, 8.0)
    arrow(ax, 18.2, 6.2, 18.6, 6.2)
    arrow(ax, 16.6, 6.3, 16.6, 6.0); arrow(ax, 16.6, 5.1, 16.6, 4.7); arrow(ax, 16.6, 3.9, 16.6, 3.6)

def draw_batches(ax):
    ax.set_xlim(0, 20); ax.set_ylim(0, 6.8); ax.axis("off")
    # stage 1
    box(ax, 0.3, 4.6, 8.6, 1.6, "STAGE 1: laboratory pre-training\nTJU snippets, pack tokens masked\nGaussian NLL loss", "#EAEAEA", fs=7)
    iax = ax.inset_axes([0.03, 0.06, 0.42, 0.42])
    token_strip(iax, masked=("pack",), h=1.0, fontsize=4.6)
    # stage 2
    box(ax, 11.0, 4.6, 8.6, 1.6, "STAGE 2: field fine-tune\nlabeled field vehicles (k), all tokens\nGaussian NLL loss, lr 3e-4", "#DDEBD9", fs=7)
    iax2 = ax.inset_axes([0.56, 0.06, 0.42, 0.42])
    token_strip(iax2, h=1.0, fontsize=4.6)
    arrow(ax, 9.2, 3.4, 11.0, 3.4, color="#8172B3", ls="--", lw=1.6)
    ax.text(10.1, 3.7, "copy weights", fontsize=6.5, color="#8172B3", ha="center")

print("CELL 0 READY -- ab kisi bhi figure wala cell chalao")