"""Exp 01 - the exact moment hierarchy as the anchor, and closure baselines.

Review items addressed
----------------------
1. The exact hierarchy's falsifiable predictions are tested head-on:
   - OU: the raw-moment hierarchy is closed and lower-triangular, so a
     correctly specified affine model in RAW moments should match the exact
     propagator (no memory, no regimes, no nonlinearity needed).
   - Cubic / DW: the hierarchy couples m_k to m_{k+2}; no finite-K
     current-state model is exact.
2. The missing learned-closure baseline: m_{K+1}, m_{K+2} ~ f(m_1..m_K) fit
   on training data by ridge (degree 1 and 2), plugged into the KNOWN moment
   ODEs and integrated from each origin (RK4).  Classical Gaussian (normal)
   closure and naive zero-truncation are included; divergence is flagged and
   reported, never silently repaired.

Outputs: exp01_closure_summary / exp01_per_target / exp01_closure_fit /
exp01_divergence, all CSVs in results/.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from momentops.util import timed, save_csv, rng
from momentops.sdes import SYSTEMS
from momentops.data import load_synthetic
from momentops.hierarchy import (GaussianClosure, LearnedClosure, ZeroClosure,
                                 integrate_hierarchy)
from momentops.models import (Persistence, RidgeOperator, OracleModel,
                              ClosureModel, single_series_fold, fraction_folds)
from momentops.metrics import score_runs, run_models
from common import ALPHA_GRID, cv_select, final_eval, macro_summary

PHYS_HORIZONS = (0.1, 0.5, 1.0, 2.0, 4.0, 6.0)
K_LIST = (2, 4, 6, 8)


def steps_for(delta):
    return tuple(int(round(t / delta)) for t in PHYS_HORIZONS)


def build_specs(system, K, M_full, fit_end, delta):
    spec = SYSTEMS[system]
    closed = spec.c3 == 0.0
    train_full = M_full[: fit_end + 1]

    def _affine(space):
        def b(params, fold, gc):
            return RidgeOperator(params["alpha"],
                                 increment=params.get("inc", False)).fit(fold.train_X)
        return b

    specs = [
        dict(name="Persistence", grid=[{}],
             build=lambda p, fold, gc: Persistence()),
        dict(name="Affine|rooted", grid=[dict(alpha=a) for a in ALPHA_GRID],
             build=_affine("rooted")),
    ]
    if closed:
        specs.append(dict(name="Oracle", grid=[{}], is_ceiling=True,
                          build=lambda p, fold, gc: OracleModel(fold, spec, delta)))
    else:
        def mk_closure(kind, deg=1):
            def b(params, fold, gc):
                if kind == "zero":
                    cl = ZeroClosure()
                elif kind == "gaussian":
                    cl = GaussianClosure()
                else:
                    cl = LearnedClosure(alpha=params.get("alpha", 1e-6),
                                        degree=deg).fit(train_full[:, :K + 2], K)
                return ClosureModel(fold, spec, delta, cl)
            return b
        specs += [
            dict(name="Closure|zero", grid=[{}], build=mk_closure("zero")),
            dict(name="Closure|gaussian", grid=[{}], build=mk_closure("gaussian")),
            dict(name="Closure|learned_d1",
                 grid=[dict(alpha=a) for a in (1e-8, 1e-4, 1e-2, 1.0)],
                 build=mk_closure("learned", 1)),
            dict(name="Closure|learned_d2",
                 grid=[dict(alpha=a) for a in (1e-8, 1e-4, 1e-2, 1.0)],
                 build=mk_closure("learned", 2)),
        ]
    return specs


def closure_fit_quality(system, K, M_full, fit_end, n_train):
    """R^2 of the learned instantaneous closure, fit on the first 80% of the
    training block and evaluated on the held-back last 20%."""
    rows = []
    fit_hi = int(0.8 * n_train)
    val = slice(fit_hi, n_train)
    for deg in (1, 2):
        lc = LearnedClosure(alpha=1e-6, degree=deg).fit(M_full[:fit_hi, :K + 2], K)
        for split, sl in (("train", slice(0, fit_hi)), ("val", val)):
            X = M_full[sl, :K]
            Y = M_full[sl, K:K + 2]
            pred = lc(X, 0.0)
            for j, target in enumerate((K + 1, K + 2)):
                ss_res = np.sum((pred[:, j] - Y[:, j]) ** 2)
                ss_tot = np.sum((Y[:, j] - Y[:, j].mean()) ** 2) + 1e-300
                rows.append(dict(system=system, K=K, degree=deg, split=split,
                                 closed_order=target, r2=1 - ss_res / ss_tot))
    return rows


def divergence_probe(system, K, M_full, test_rows, delta, hmax_steps, closures):
    """Integrate each closure from every test origin over the full horizon and
    record the fraction of diverged trajectories (blow-up flagged, frozen)."""
    spec = SYSTEMS[system]
    out = []
    M0 = M_full[test_rows][:, :K]
    for name, cl in closures.items():
        _, div = integrate_hierarchy(M0, 0.0, hmax_steps, delta, spec, closure=cl,
                                     substeps=10)
        out.append(dict(system=system, K=K, closure=name,
                        frac_diverged=float(div.mean()), n=len(M0),
                        hmax_steps=hmax_steps))
    return out


def main():
    all_macro, all_pt, fit_rows, div_rows, oracle_rows = [], [], [], [], []
    for system in ("OU", "ForcedOU", "Cubic", "DW"):
        d = load_synthetic(system)
        M_full, delta = d["M"], d["delta"]
        horizons = steps_for(delta)
        n = len(M_full)
        folds_def, n_train = fraction_folds(n)
        n_val = int(0.2 * n)
        test_lo, test_hi = n_train + n_val, n - 1
        spec = SYSTEMS[system]

        for K in K_LIST:
            t0 = time.time()
            specs = build_specs(system, K, M_full, n_train - 1, delta)

            def mk_fold(fd, K=K):
                return single_series_fold(M_full, K, "rooted", fd["fit_end"],
                                          fd["val_start"], fd["val_end"],
                                          horizons, delta=delta,
                                          name=fd["name"])

            cv, best = cv_select(mk_fold, specs, folds_def,
                                 base_builder=lambda f: Persistence())
            final_fold = single_series_fold(M_full, K, "rooted", n_train - 1,
                                            test_lo, test_hi, horizons,
                                            delta=delta, name="final")
            res = final_eval(final_fold, specs, best)
            pt, macro = res["per_target"], res["macro"]
            pt.insert(0, "system", system)
            pt.insert(1, "K", K)
            macro.insert(0, "system", system)
            macro.insert(1, "K", K)
            all_pt.append(pt)
            all_macro.append(macro)

            if spec.c3 == 0.0 and K >= 2:
                # The closed-hierarchy prediction: a correctly specified affine
                # model in RAW moments should match the exact propagator.  Two
                # estimation variants: native raw units, and standardized raw
                # (an affine reparameterization - identical model class, better
                # conditioned ridge geometry at high K).
                for tag, stdz in (("raw_inc", None), ("raw_std_inc", True)):
                    raw_specs = [
                        dict(name="Persistence", grid=[{}],
                             build=lambda p, fold, gc: Persistence()),
                        dict(name=f"Affine|{tag}",
                             grid=[dict(alpha=a) for a in
                                   (1e-10, 1e-8, 1e-6, 1e-4, 1e-2)],
                             build=lambda p, fold, gc: RidgeOperator(
                                 p["alpha"], increment=True).fit(fold.train_X)),
                        dict(name="Oracle", grid=[{}], is_ceiling=True,
                             build=lambda p, fold, gc: OracleModel(fold, spec, delta)),
                    ]
                    raw_cv, raw_best = cv_select(
                        lambda fd, s=stdz: single_series_fold(
                            M_full, K, "raw", fd["fit_end"], fd["val_start"],
                            fd["val_end"], horizons, delta=delta, standardize=s),
                        raw_specs, folds_def, base_builder=lambda f: Persistence())
                    raw_fold = single_series_fold(M_full, K, "raw", n_train - 1,
                                                  test_lo, test_hi, horizons,
                                                  delta=delta, name="final_raw",
                                                  standardize=stdz)
                    rr = final_eval(raw_fold, raw_specs, raw_best)
                    ms = macro_summary(rr["macro"])
                    for _, row in ms.iterrows():
                        oracle_rows.append(dict(
                            system=system, K=K, variant=tag, model=row["model"],
                            selected=repr(raw_best.get(row["model"], {})),
                            mean_raw_macro_ratio=row["mean_raw_macro_ratio"],
                            mean_raw_macro_skill=row["mean_raw_macro_skill"]))

            if spec.c3 != 0.0:
                fit_rows += closure_fit_quality(system, K, M_full, n_train - 1, n_train)
                test_origins = np.arange(test_lo, test_hi, 10)
                closures = {"zero": ZeroClosure(), "gaussian": GaussianClosure(),
                            "learned_d1": LearnedClosure(1e-6, 1).fit(
                                M_full[:n_train, :K + 2], K),
                            "learned_d2": LearnedClosure(1e-6, 2).fit(
                                M_full[:n_train, :K + 2], K)}
                div_rows += divergence_probe(system, K, M_full, test_origins,
                                             delta, max(horizons), closures)
            print(f"  {system} K={K} done in {time.time()-t0:.1f}s")

    pt = pd.concat(all_pt, ignore_index=True)
    macro = pd.concat(all_macro, ignore_index=True)
    save_csv(pt, "exp01_per_target")
    save_csv(macro, "exp01_macro")
    summ = (macro.groupby(["system", "K", "model"], as_index=False)
            .agg(mean_ratio=("raw_macro_ratio", "mean"),
                 mean_skill=("raw_macro_skill", "mean"),
                 mean_rooted_ratio=("E_macro_ratio", "mean")))
    save_csv(summ, "exp01_closure_summary")
    save_csv(pd.DataFrame(fit_rows), "exp01_closure_fit")
    save_csv(pd.DataFrame(div_rows), "exp01_divergence")
    save_csv(pd.DataFrame(oracle_rows), "exp01_oracle_vs_affine_raw")
    print("\n== headline (mean E_macro ratio vs persistence; lower is better) ==")
    print(summ.pivot_table(index=["system", "model"], columns="K",
                           values="mean_ratio").round(4).to_string())


if __name__ == "__main__":
    with timed("exp01_hierarchy_closure"):
        main()
