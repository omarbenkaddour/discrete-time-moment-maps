"""Exp 06 - fixed forecast target, growing input state (review section 6).

Figure 1 of the draft averaged error over all k <= K, so increasing K changed
inputs and targets simultaneously.  Here the TARGET IS FIXED (m2; secondarily
m4) and only the input state grows, K = 2, 4, 6, 8, with the model family,
its capacity, and the alpha grid held identical.  Direct h-step ridge
regressions (this also supplies the review's direct-multi-step models);
recursive full-state rollouts are reported alongside for the matched setting.

Hierarchy predictions being tested:
  OU        dm2/dt = -2 m2 + sigma^2            closed: no gain from K > 2
  ForcedOU  needs the clock, not higher moments: flat in K
  Cubic     dm2/dt = -2 m4 + sigma^2            gain exactly when m4 enters
  DW        dm2/dt = 2 m2 - 2 m4 + sigma^2      gain exactly when m4 enters

Feature validity controls at (target m2, K = 8): leave-one-coordinate-out
refits, test-time permutation importance, and an appended irrelevant N(0,1)
feature.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from momentops.util import timed, save_csv, rng
from momentops.data import load_synthetic
from momentops.moments import m_to_q
from momentops.models import (single_series_fold, fraction_folds, RidgeOperator,
                              Persistence)
from momentops.metrics import run_models, score_runs
from common import ALPHA_GRID

PHYS_H = (0.1, 0.5, 2.0)
TARGETS = (2, 4)


def direct_fit_eval(Xall, y_all, h, fit_end, val_lo, val_hi, test_lo, test_hi,
                    alphas=ALPHA_GRID):
    """Direct h-step ridge: X(t) -> y(t+h).  alpha chosen on the val block."""
    t_or = np.arange(0, len(Xall) - h)
    tgt = t_or + h
    F, y = Xall[t_or], y_all[tgt]
    is_fit = tgt <= fit_end
    is_val = (tgt >= val_lo) & (tgt <= val_hi)
    is_test = (tgt >= test_lo) & (tgt <= test_hi)
    sc = StandardScaler().fit(F[is_fit])
    best = (None, np.inf)
    for a in alphas:
        r = Ridge(alpha=a).fit(sc.transform(F[is_fit]), y[is_fit])
        v = np.mean(np.abs(r.predict(sc.transform(F[is_val])) - y[is_val]))
        if v < best[1]:
            best = ((a, r), v)
    a, r = best[0]
    pred = r.predict(sc.transform(F[is_test]))
    mae = float(np.mean(np.abs(pred - y[is_test])))
    mae_pers = float(np.mean(np.abs(y_all[t_or[is_test]] - y[is_test])))
    return dict(alpha=a, mae=mae, mae_persistence=mae_pers,
                skill=1 - mae / mae_pers, model=r, scaler=sc,
                F_test=F[is_test], y_test=y[is_test],
                F_fit=F[is_fit], y_fit=y[is_fit], is_val=(is_val, F, y))


def main():
    g = rng(606)
    skill_rows, control_rows, contrast_rows, dvr_rows = [], [], [], []

    for system in ("OU", "ForcedOU", "Cubic", "DW"):
        d = load_synthetic(system)
        M, delta = d["M"], d["delta"]
        n = len(M)
        folds_def, n_train = fraction_folds(n)
        n_val = int(0.2 * n)
        fit_end = int(folds_def[-1]["val_end"])          # end of CV region
        fit_end = n_train - 1
        val_lo, val_hi = n_train, n_train + n_val - 1
        test_lo, test_hi = n_train + n_val, n - 1
        Q = m_to_q(M)                                    # rooted coords

        for target in TARGETS:
            y_all = M[:, target - 1]
            for ph in PHYS_H:
                h = int(round(ph / delta))
                for K in (2, 4, 6, 8):
                    if target > K:
                        continue
                    for rep, Xall in (("rooted", Q[:, :K]), ("raw", M[:, :K])):
                        r = direct_fit_eval(Xall, y_all, h, fit_end, val_lo,
                                            val_hi, test_lo, test_hi)
                        skill_rows.append(dict(system=system, target=f"m{target}",
                                               h_phys=ph, K=K, rep=rep,
                                               alpha=r["alpha"], mae_raw=r["mae"],
                                               mae_raw_persistence=r["mae_persistence"],
                                               skill=r["skill"]))

        # ---- feature controls at target m2, K=8, h_phys=0.5, rooted inputs
        h = int(round(0.5 / delta))
        base = direct_fit_eval(Q[:, :8], M[:, 1], h, fit_end, val_lo, val_hi,
                               test_lo, test_hi)
        control_rows.append(dict(system=system, control="baseline", coord="all",
                                 mae=base["mae"], delta_mae=0.0,
                                 skill=base["skill"]))
        for j in range(8):
            keep = [c for c in range(8) if c != j]
            r = direct_fit_eval(Q[:, keep], M[:, 1], h, fit_end, val_lo, val_hi,
                                test_lo, test_hi)
            control_rows.append(dict(system=system, control="loco",
                                     coord=f"q{j+1}", mae=r["mae"],
                                     delta_mae=r["mae"] - base["mae"],
                                     skill=r["skill"]))
        for j in range(8):
            Fp = base["F_test"].copy()
            Fp[:, j] = g.permutation(Fp[:, j])
            pred = base["model"].predict(base["scaler"].transform(Fp))
            mae_p = float(np.mean(np.abs(pred - base["y_test"])))
            control_rows.append(dict(system=system, control="permutation",
                                     coord=f"q{j+1}", mae=mae_p,
                                     delta_mae=mae_p - base["mae"],
                                     skill=np.nan))
        noise_col = g.normal(size=(len(Q), 1))
        r = direct_fit_eval(np.hstack([Q[:, :8], noise_col]), M[:, 1], h,
                            fit_end, val_lo, val_hi, test_lo, test_hi)
        coefs = np.abs(r["model"].coef_)
        control_rows.append(dict(system=system, control="irrelevant_feature",
                                 coord="noise", mae=r["mae"],
                                 delta_mae=r["mae"] - base["mae"],
                                 skill=r["skill"],
                                 noise_coef_share=float(coefs[-1] / coefs.sum())))

        # ---- minimal contrast: {m1,m2} vs {m1,m2,m4} vs {m1,m2,noise}
        h_short = int(round(0.1 / delta))
        for label, cols in (("m1_m2", [0, 1]), ("m1_m2_m4", [0, 1, 3])):
            r = direct_fit_eval(M[:, cols], M[:, 1], h_short, fit_end, val_lo,
                                val_hi, test_lo, test_hi)
            contrast_rows.append(dict(system=system, inputs=label, mae=r["mae"],
                                      skill=r["skill"]))
        Xn = np.hstack([M[:, [0, 1]], g.normal(size=(n, 1))])
        r = direct_fit_eval(Xn, M[:, 1], h_short, fit_end, val_lo, val_hi,
                            test_lo, test_hi)
        contrast_rows.append(dict(system=system, inputs="m1_m2_noise",
                                  mae=r["mae"], skill=r["skill"]))

        # ---- direct vs recursive at matched (K, h)
        horizons = tuple(int(round(t / delta)) for t in PHYS_H)
        for K in (2, 8):
            fold = single_series_fold(M, K, "rooted", n_train - 1, test_lo,
                                      test_hi, horizons, delta=delta)
            models = dict(Persistence=Persistence())
            best_v, best_a = np.inf, None
            vf = single_series_fold(M, K, "rooted", n_train - 1, val_lo, val_hi,
                                    horizons, delta=delta)
            for a in ALPHA_GRID:
                mm = RidgeOperator(a).fit(vf.train_X)
                _, mv, _ = score_runs(vf, run_models(
                    vf, dict(Persistence=Persistence(), m=mm)))
                s = mv[mv.model == "m"]["E_macro_ratio"].mean()
                if s < best_v:
                    best_v, best_a = s, a
            models["AffineRecursive"] = RidgeOperator(best_a).fit(fold.train_X)
            pt, _, _ = score_runs(fold, run_models(fold, models))
            for ph in PHYS_H:
                h = int(round(ph / delta))
                rec = pt[(pt.model == "AffineRecursive") & (pt.horizon == h)
                         & (pt.order == 2)]
                if len(rec) == 0:
                    continue
                dir_row = [r_ for r_ in skill_rows
                           if r_["system"] == system and r_["target"] == "m2"
                           and r_["h_phys"] == ph and r_["K"] == K
                           and r_["rep"] == "rooted"][0]
                dvr_rows.append(dict(system=system, K=K, h_phys=ph,
                                     skill_direct=dir_row["skill"],
                                     skill_recursive=float(rec["mae_raw_skill"].iloc[0])))
        print(f"  {system} done")

    save_csv(pd.DataFrame(skill_rows), "exp06_fixed_target_skill")
    save_csv(pd.DataFrame(control_rows), "exp06_feature_controls")
    save_csv(pd.DataFrame(contrast_rows), "exp06_minimal_contrast")
    save_csv(pd.DataFrame(dvr_rows), "exp06_direct_vs_recursive")

    sk = pd.DataFrame(skill_rows)
    print("\n== target m2, rooted inputs: raw-MAE skill by input order K ==")
    piv = sk[(sk.target == "m2") & (sk.rep == "rooted")].pivot_table(
        index=["system", "h_phys"], columns="K", values="skill")
    print(piv.round(3).to_string())
    print("\n== minimal contrast at h=0.1 (does m4 specifically help m2?) ==")
    print(pd.DataFrame(contrast_rows).pivot_table(
        index="system", columns="inputs", values="skill").round(4).to_string())


if __name__ == "__main__":
    with timed("exp06_fixed_target"):
        main()
