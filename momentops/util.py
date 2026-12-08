"""Shared paths, deterministic seeds and output helpers."""
from contextlib import contextmanager
from pathlib import Path
import os
import time
import numpy as np

PKG_ROOT = Path(__file__).resolve().parent.parent
BASE_SEED = 20260829
RESULTS_DIR = Path(os.environ.get("MOMENT_FORECASTING_RESULTS_DIR", PKG_ROOT / "runs" / "results")).expanduser().resolve()
FIG_DIR = RESULTS_DIR / "figures"
DATA_V2 = Path(os.environ.get("MOMENT_FORECASTING_SYNTHETIC_DATA_DIR", PKG_ROOT / "data" / "synthetic")).expanduser().resolve()

def rng(offset=0):
    return np.random.default_rng(BASE_SEED + offset)

def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

@contextmanager
def timed(name, extra=None):
    start = time.perf_counter()
    yield
    print(f"{name}: {time.perf_counter() - start:.1f}s")

def save_csv(df, name, subdir=None):
    directory = RESULTS_DIR / subdir if subdir else RESULTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"wrote {path} ({len(df)} rows)")
    return path
