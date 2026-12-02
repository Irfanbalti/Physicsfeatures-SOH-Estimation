# Local data caches (not distributed)

Download the public datasets using the citations in the paper. Do not commit raw records, generated caches, labels, result states, or trained models.

## Field cache

`EV_DIR` must contain:

```text
ds1_X.npy
ds1_meta.csv
ds2_X.npy
ds2_meta.csv
```

The supplied `load_ev` implementation expects `X` with shape `(N, 128, 8)` and channels:

1. average cell voltage (V)
2. charging current (A; charging negative)
3. SOC (%)
4. maximum cell voltage (V)
5. minimum cell voltage (V)
6. maximum temperature
7. minimum temperature
8. time channel (seconds in the cached representation)

The 128 samples use the paper's 10-second sampling interval. Each metadata row corresponds to one snippet and supplies at least `car`, `charge_segment`, `mileage`, `capacity`, and `label_str`. `capacity == 0` denotes an unlabeled snippet; `charge_segment` identifies the charging session.

The original raw-record reader and final full-cache builder were recovered from executed IPython history and are included in `src/prepare_data.py`. Run `python run_experiments.py prepare-field-cache` with `RAW_EV_DIR` and `EV_DIR` configured. The default `CACHE_STRIDE=1` matches the original full-cache command.

## Laboratory cache

`LAB_NPZ` points to `tju_snippets.npz`. The loader uses arrays including `V`, `I`, `y`, `yfull`, `cell`, `cycle`, `temp`, `crate`, `qref`, `domain`, and `qnom`. Domain `1` denotes the NCM cells used in the reported experiments.

The original `build_tju(folder, domain_id, q_nom_ah, ...)` and `concat_lab(parts)` functions are preserved in `src/physics_guided_transformer.py`. Their exact three-subset invocation and `np.savez_compressed(..., **lab)` serialization were recovered and are exposed by `python run_experiments.py prepare-lab-cache`; configure `TJU_DIR` and `LAB_NPZ` first.
