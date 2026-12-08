"""Exp 03 - representation controls (review section 3).

The signed-root map turns the exactly-affine OU raw-moment system into a
nonlinear one, so memory/regime gains measured in rooted coordinates can be
representation-induced.  Controls demanded by the review, per system and K:

  representations : raw (native + standardized-affine reparam), signed-root,
                    central, standardized moments
  model families  : affine (level and increment), flexible memoryless
                    nonlinear (degree-2 polynomial ridge; MLP spot check),
                    multi-lag VAR, K-means switching, HMM switching (exact
                    rollout), exact propagator oracle (OU / ForcedOU)

Headline output: memory gain (best lagged minus best memoryless-affine) and
regime gain (best switching minus best memoryless-affine) BY REPRESENTATION -
if the K=2 OU gains are representation artifacts they must vanish in raw
coordinates, where the true map is affine.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from momentops.util import timed, save_csv
from momentops.sdes import SYSTEMS
from momentops.data import load_synthetic
from momentops.models import (Persistence, RidgeOperator, RidgeVAR, PolyRidge,
                              MLPModel, KMeansSwitch, HMMSwitchModel,
                              OracleModel, single_series_fold, fraction_folds)
from common import ALPHA_GRID, GateCache, cv_select, final_eval, macro_summary

K_LIST = (2, 4, 6, 8)
PHYS_HORIZONS = (0.1, 0.5, 1.0, 2.0, 4.0, 6.0)
REPS = ("rooted", "raw", "central", "standardized")
R_SWITCH = 3


def steps_for(delta):
    return tuple(int(round(t / delta)) for t in PHYS_HORIZONS)


def build_specs(system, K, delta, rep):
    spec = SYSTEMS[system]
    inc_variants = rep in ("raw", "central")
    out = [
        dict(name="Persistence", grid=[{}], build=lambda p, f, gc: Persistence()),
        dict(name="Affine", grid=[dict(alpha=a) for a in ALPHA_GRID],
             build=lambda p, f, gc: RidgeOperator(p["alpha"]).fit(f.train_X)),
        dict(name="Poly2", grid=[dict(alpha=a) for a in ALPHA_GRID],
             build=lambda p, f, gc: PolyRidge(p["alpha"]).fit(f.train_X)),
        dict(name="VAR", grid=[dict(p=p_, alpha=a) for p_ in (2, 5, 22)
                               for a in ALPHA_GRID],
             build=lambda p, f, gc: RidgeVAR(p["p"], p["alpha"]).fit(f.train_X)),
        dict(name="KMeansSwitch",
             grid=[dict(alpha=a) for a in ALPHA_GRID],
             build=lambda p, f, gc: KMeansSwitch(R_SWITCH, p["alpha"]).fit(f.train_X)),
        dict(name="HMMSwitch",
             grid=[dict(alpha=a) for a in ALPHA_GRID],
             build=lambda p, f, gc: HMMSwitchModel(R_SWITCH, p["alpha"]).fit(
                 f.train_X, hmm=gc.hmm((system, K, rep, f.name), f.train_X, R_SWITCH))),
    ]
    if inc_variants:
        out.append(dict(name="Affine|inc", grid=[dict(alpha=a) for a in ALPHA_GRID],
                        build=lambda p, f, gc: RidgeOperator(
                            p["alpha"], increment=True).fit(f.train_X)))
    if spec.c3 == 0.0:
        out.append(dict(name="Oracle", grid=[{}], is_ceiling=True,
                        build=lambda p, f, gc: OracleModel(f, spec, delta)))
    return out


def main():
    all_macro, gain_rows = [], []
    for system in ("OU", "ForcedOU", "Cubic", "DW"):
        d = load_synthetic(system)
        M_full, delta = d["M"], d["delta"]
        horizons = steps_for(delta)
        n = len(M_full)
        folds_def, n_train = fraction_folds(n)
        n_val = int(0.2 * n)
        test_lo, test_hi = n_train + n_val, n - 1

        for K in K_LIST:
            for rep in REPS:
                t0 = time.time()
                gc = GateCache(seed=42, n_restarts=3)
                specs = build_specs(system, K, delta, rep)

                def mk_fold(fd, K=K, rep=rep):
                    return single_series_fold(M_full, K, rep, fd["fit_end"],
                                              fd["val_start"], fd["val_end"],
                                              horizons, delta=delta, name=fd["name"])

                cv, best = cv_select(mk_fold, specs, folds_def,
                                     base_builder=lambda f: Persistence(),
                                     gate_cache=gc)
                final_fold = single_series_fold(M_full, K, rep, n_train - 1,
                                                test_lo, test_hi, horizons,
                                                delta=delta, name="final")
                res = final_eval(final_fold, specs, best, gate_cache=gc)
                ms = macro_summary(res["macro"])
                ms.insert(0, "system", system)
                ms.insert(1, "K", K)
                ms.insert(2, "rep", rep)
                ms["params"] = ms["model"].map(lambda m: repr(best.get(m)))
                all_macro.append(ms)

                sk = ms.set_index("model")["mean_raw_macro_skill"]
                affine_best = max(sk.get("Affine", -9), sk.get("Affine|inc", -9))
                Xtr = np.concatenate(final_fold.train_X)
                design = np.column_stack([Xtr, np.ones(len(Xtr))])
                gain_rows.append(dict(
                    system=system, K=K, rep=rep,
                    cond_design=float(np.linalg.cond(design)),
                    skill_affine=affine_best,
                    skill_poly2=sk.get("Poly2", np.nan),
                    skill_var=sk.get("VAR", np.nan),
                    skill_kmeans=sk.get("KMeansSwitch", np.nan),
                    skill_hmm=sk.get("HMMSwitch", np.nan),
                    skill_oracle=sk.get("Oracle", np.nan),
                    memory_gain=sk.get("VAR", np.nan) - affine_best,
                    regime_gain=max(sk.get("KMeansSwitch", -9),
                                    sk.get("HMMSwitch", -9)) - affine_best,
                    nonlin_gain=sk.get("Poly2", np.nan) - affine_best))
                print(f"  {system} K={K} rep={rep}: affine {affine_best:+.3f} "
                      f"mem {gain_rows[-1]['memory_gain']:+.3f} "
                      f"reg {gain_rows[-1]['regime_gain']:+.3f} "
                      f"({time.time()-t0:.0f}s)")

    macro = pd.concat(all_macro, ignore_index=True)
    save_csv(macro, "exp03_representation_macro")
    gains = pd.DataFrame(gain_rows)
    save_csv(gains, "exp03_representation_gains")

    # MLP spot check on the OU confound cell
    d = load_synthetic("OU")
    horizons = steps_for(d["delta"])
    n = len(d["M"])
    folds_def, n_train = fraction_folds(n)
    n_val = int(0.2 * n)
    mlp_rows = []
    for rep in ("rooted", "raw"):
        f = single_series_fold(d["M"], 2, rep, n_train - 1, n_train + n_val,
                               n - 1, horizons, delta=d["delta"])
        from momentops.metrics import run_models, score_runs
        models = dict(Persistence=Persistence(),
                      MLP=MLPModel(seed=1).fit(f.train_X),
                      Affine=RidgeOperator(1e-3).fit(f.train_X))
        _, macro_mlp, _ = score_runs(f, run_models(f, models))
        for name, g in macro_mlp.groupby("model"):
            mlp_rows.append(dict(rep=rep, model=name,
                                 skill=float(np.average(g["raw_macro_skill"],
                                                        weights=g["n"]))))
    save_csv(pd.DataFrame(mlp_rows), "exp03_mlp_spotcheck_ou_k2")

    print("\n== OU K=2 gains by representation (the review's confound test) ==")
    print(gains[(gains.system == "OU") & (gains.K == 2)]
          [["rep", "skill_affine", "memory_gain", "regime_gain", "nonlin_gain",
            "skill_oracle"]].round(4).to_string(index=False))


if __name__ == "__main__":
    with timed("exp03_representation"):
        main()
