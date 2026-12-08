"""Deterministically regenerate the four frozen single-series synthetic inputs.

This is a minimal entry point around the repository simulator.  It preserves
the original seed schedule and direct Gaussian initialization exactly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from momentops.sdes import SYSTEMS, simulate_reference_series


BASE_SEED = 20260823
N_PATHS = 20_000
K_MAX = 10
REFERENCE = {
    "OU": dict(T=50.0, mean=1.0, sd=1.0,
               note="theta=1, mu=0, sigma=0.3, tau=1; T=50tau, Delta=tau/20, x0~N(1,1)"),
    "ForcedOU": dict(T=50.0, mean=1.0, sd=1.0,
                     note="theta=1, A=1, period=5tau (10 cycles), sigma=0.3; x0~N(1,1)"),
    "Cubic": dict(T=50.0, mean=0.0, sd=1.0,
                  note="beta=1, sigma=0.5; quartic single well; x0~N(0,1)"),
    "DW": dict(T=100.0, mean=0.0, sd=1.0,
               note="alpha=beta=1, sigma=0.25, tau~2; T~50tau, Delta=tau/20, x0~N(0,1)"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for offset, (name, cfg) in enumerate(REFERENCE.items()):
        spec = SYSTEMS[name]
        seed = BASE_SEED + offset
        moments = simulate_reference_series(
            spec, cfg["mean"], cfg["sd"], cfg["T"], N_PATHS,
            np.random.default_rng(seed), k_max=K_MAX)
        output = args.output_dir / f"{name}_raw_moments.csv"
        np.savetxt(output, moments, delimiter=",")
        print(f"{name}: {moments.shape} -> {output}")


if __name__ == "__main__":
    main()
