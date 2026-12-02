"""Recovered raw-data cache preparation for EVBattery and Tongji datasets.

The EVBattery reader and final stride-aware cache builder come from executed
IPython Session 79, Lines 14--16. The Tongji serialization loop comes from
Session 79, Line 24. Paths and execution are exposed through explicit runner
jobs; importing this module performs no data processing.
"""

import os
import pickle
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd


def _read_ev_record(path):
    """Read one original EVBattery torch-pickle record."""
    with open(path, "rb") as fh:
        for _ in range(3):
            pickle.load(fh)  # torch header: magic, protocol, sys_info
        x, metadata = pickle.load(fh)  # (array[128,8], OrderedDict)
    x = np.asarray(x, dtype=np.float32)
    assert x.shape == (128, 8), x.shape
    return x, dict(metadata)


def build_field_cache(root, out_dir, datasets=(1, 2, 3), stride=1, workers=None):
    """Serialize raw EVBattery records as NPY arrays and metadata CSV files."""
    os.makedirs(out_dir, exist_ok=True)
    for dataset in datasets:
        data_dir = os.path.join(root, f"battery_dataset{dataset}", "data")
        names = sorted(os.listdir(data_dir), key=lambda s: int(s.split(".")[0]))[::stride]
        n_files = len(names)
        print(f"dataset {dataset}: {n_files} files (stride={stride})")
        started = time.time()
        X = np.lib.format.open_memmap(
            os.path.join(out_dir, f"ds{dataset}_X.npy"),
            mode="w+", dtype=np.float32, shape=(n_files, 128, 8),
        )
        records = []
        paths = [os.path.join(data_dir, name) for name in names]
        with Pool(workers) as pool:
            for i, (x, metadata) in enumerate(pool.imap(_read_ev_record, paths, chunksize=256)):
                X[i] = x
                records.append((
                    int(names[i].split(".")[0]), metadata["car"],
                    float(metadata["charge_segment"]), float(metadata["mileage"]),
                    float(metadata["capacity"]), str(metadata["label"]),
                ))
                if (i + 1) % 20000 == 0:
                    print(f"  done {i + 1}/{n_files} ({time.time() - started:.0f}s)")
        X.flush()
        meta = pd.DataFrame(records, columns=[
            "file_id", "car", "charge_segment", "mileage", "capacity", "label_str",
        ])
        meta["dataset"] = dataset
        meta.to_csv(os.path.join(out_dir, f"ds{dataset}_meta.csv"), index=False)
        print(f"dataset {dataset} finished in {time.time() - started:.0f}s")


def prepare_field_cache_from_environment():
    root = os.environ.get("RAW_EV_DIR")
    if not root:
        raise SystemExit("Set RAW_EV_DIR to the extracted Tsinghua_EV_Datasets directory.")
    out_dir = os.environ.get("EV_DIR", "./data/ev_cache")
    datasets = tuple(int(x) for x in os.environ.get("RAW_DATASETS", "1,2,3").split(","))
    stride = int(os.environ.get("CACHE_STRIDE", "1"))
    workers = int(os.environ["CACHE_WORKERS"]) if os.environ.get("CACHE_WORKERS") else None
    if stride < 1:
        raise ValueError("CACHE_STRIDE must be at least 1; use 1 for the original full cache.")
    build_field_cache(root, out_dir, datasets=datasets, stride=stride, workers=workers)


def prepare_laboratory_cache_from_environment(build_tju, concat_lab):
    """Run the recovered three-subset loop and compressed NPZ serialization."""
    root = os.environ.get("TJU_DIR")
    if not root:
        raise SystemExit("Set TJU_DIR to the extracted TJU_datasets directory.")
    output = os.environ.get("LAB_NPZ", "./data/tju_snippets.npz")
    output_parent = os.path.dirname(os.path.abspath(output))
    os.makedirs(output_parent, exist_ok=True)
    parts = []
    subsets = [
        ("Dataset_1_NCA_battery", 0, 3.5),
        ("Dataset_2_NCM_battery", 1, 3.5),
        ("Dataset_3_NCM_NCA_battery", 2, 2.5),
    ]
    for name, domain, nominal_capacity in subsets:
        array, _ = build_tju(
            os.path.join(root, name), domain, nominal_capacity, snippets_per_cycle=6,
        )
        parts.append(array)
        print(name, len(array["y"]), "snippets")
    laboratory = concat_lab(parts)
    np.savez_compressed(output, **laboratory)
    print(f"Saved {len(laboratory['y'])} snippets to {output}")
