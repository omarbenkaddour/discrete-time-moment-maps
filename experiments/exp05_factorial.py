"""Exp 05 - factorial separation of memory, nonlinearity, state dependence.

The review's 2x2 design (section 5), run per system and K in the paper's
rooted representation with matched regime count R = 3, one shared ridge-alpha
axis, and reported parameter counts:

                       global dynamics          state-dependent dynamics
  current state only   Affine  /  Poly2 (NL)    StaticMoE (GMM-gated experts)
  state + lags         VAR(5)  /  Poly2-lag     HMMSwitch (persistent latent
                                                regimes, exact rollout)

StaticMoE is gated by the CURRENT state only (Gaussian-mixture
responsibilities, no temporal persistence), so the contrast
StaticMoE-vs-Affine isolates state dependence WITHOUT memory, while
HMMSwitch-vs-StaticMoE isolates the persistent latent state, and
VAR-vs-Affine isolates explicit delays.  The HMM's filtered probabilities are
themselves a form of memory - that is exactly why StaticMoE is in the grid.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from momentops.util import timed, save_csv
from momentops.data import load_synthetic
from momentops.models import (Persistence, RidgeOperator, RidgeVAR, PolyRidge,
                              StaticMoE, HMMSwitchModel, single_series_fold,
                              fraction_folds, make_lag_pairs)
from common import ALPHA_GRID, GateCache, cv_select, final_eval, macro_summary

K_LIST = (2, 4, 6, 8)
PHYS_HORIZONS = (0.1, 0.5, 1.0, 2.0, 4.0, 6.0)
R = 3
P_LAG = 5


class PolyLag(PolyRidge):
    """Degree-2 polynomial ridge on (x_t, x_{t-1}): the nonlinear-delay cell."""
    L = 2

    def fit(self, train_X, train_times=None):
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler
        from sklearn.linear_model import Ridge
        F, Y = make_lag_pairs(train_X, 2)
        self.poly = PolynomialFeatures(self.degree, include_bias=False)
        Ff = self.poly.fit_transform(F)
        self.fsc = StandardScaler().fit(Ff)
        self.reg = Ridge(alpha=self.alpha).fit(self.fsc.transform(Ff), Y)
        self.n_params = self.reg.coef_.size + self.reg.intercept_.size
        return self

    def step(self, buf, ctx):
        F = buf[:, ::-1, :].reshape(buf.shape[0], -1)
        return self.reg.predict(self.fsc.transform(self.poly.transform(F))), ctx


def n_params(model, K):
    if isinstance(model, RidgeVAR):
        return K * (K * model.p + 1)
    if isinstance(model, (StaticMoE,)):
        gm = model.gmm
        gate = gm.weights_.size + gm.means_.size + gm.covariances_.size
        return model.A.size + model.b.size + int(gate)
    if isinstance(model, HMMSwitchModel):
        h = model.hmm
        gate = h.startprob_.size + h.transmat_.size + h.means_.size + h.vars_.size
        return model.sw.A.size + model.sw.b.size + int(gate)
    if isinstance(model, (PolyLag, PolyRidge)):
        return int(model.n_params)
    if isinstance(model, RidgeOperator):
        return K * (K + 1)
    return 0


def main():
    all_ms, cells = [], []
    for system in ("OU", "ForcedOU", "Cubic", "DW"):
        d = load_synthetic(system)
        M_full, delta = d["M"], d["delta"]
        horizons = tuple(int(round(t / delta)) for t in PHYS_HORIZONS)
        n = len(M_full)
        folds_def, n_train = fraction_folds(n)
        n_val = int(0.2 * n)
        test_lo, test_hi = n_train + n_val, n - 1

        for K in K_LIST:
            t0 = time.time()
            gc = GateCache(seed=42, n_restarts=3)
            specs = [
                dict(name="Persistence", grid=[{}],
                     build=lambda p, f, g: Persistence()),
                dict(name="Affine", grid=[dict(alpha=a) for a in ALPHA_GRID],
                     build=lambda p, f, g: RidgeOperator(p["alpha"]).fit(f.train_X)),
                dict(name="Poly2", grid=[dict(alpha=a) for a in ALPHA_GRID],
                     build=lambda p, f, g: PolyRidge(p["alpha"]).fit(f.train_X)),
                dict(name="StaticMoE", grid=[dict(alpha=a) for a in ALPHA_GRID],
                     build=lambda p, f, g: StaticMoE(R, p["alpha"], seed=7).fit(f.train_X)),
                dict(name="VAR5", grid=[dict(alpha=a) for a in ALPHA_GRID],
                     build=lambda p, f, g: RidgeVAR(P_LAG, p["alpha"]).fit(f.train_X)),
                dict(name="Poly2Lag", grid=[dict(alpha=a) for a in ALPHA_GRID],
                     build=lambda p, f, g: PolyLag(p["alpha"]).fit(f.train_X)),
                dict(name="HMMSwitch", grid=[dict(alpha=a) for a in ALPHA_GRID],
                     build=lambda p, f, g: HMMSwitchModel(R, p["alpha"]).fit(
                         f.train_X, hmm=g.hmm((system, K, f.name), f.train_X, R))),
            ]

            def mk_fold(fd, K=K):
                return single_series_fold(M_full, K, "rooted", fd["fit_end"],
                                          fd["val_start"], fd["val_end"],
                                          horizons, delta=delta, name=fd["name"])

            cv, best = cv_select(mk_fold, specs, folds_def,
                                 base_builder=lambda f: Persistence(), gate_cache=gc)
            final_fold = single_series_fold(M_full, K, "rooted", n_train - 1,
                                            test_lo, test_hi, horizons,
                                            delta=delta, name="final")
            res = final_eval(final_fold, specs, best, gate_cache=gc)
            ms = macro_summary(res["macro"])
            ms.insert(0, "system", system)
            ms.insert(1, "K", K)
            ms["n_params"] = ms["model"].map(
                lambda m: n_params(res["models"][m], K))
            ms["params"] = ms["model"].map(lambda m: repr(best.get(m)))
            all_ms.append(ms)

            sk = ms.set_index("model")["mean_raw_macro_skill"]
            cells.append(dict(
                system=system, K=K,
                affine=sk["Affine"], poly2=sk["Poly2"], moe_static=sk["StaticMoE"],
                var5=sk["VAR5"], poly2lag=sk["Poly2Lag"], hmm=sk["HMMSwitch"],
                effect_nonlinearity=sk["Poly2"] - sk["Affine"],
                effect_state_dep_memoryless=sk["StaticMoE"] - sk["Affine"],
                effect_memory_linear=sk["VAR5"] - sk["Affine"],
                effect_persistent_latent=sk["HMMSwitch"] - sk["StaticMoE"],
                effect_hmm_vs_var=sk["HMMSwitch"] - sk["VAR5"]))
            print(f"  {system} K={K} done ({time.time()-t0:.0f}s)")

    save_csv(pd.concat(all_ms, ignore_index=True), "exp05_factorial_macro")
    cells = pd.DataFrame(cells)
    save_csv(cells, "exp05_factorial_effects")
    print("\n== factorial effects (test E_macro skill differences) ==")
    print(cells.round(3).to_string(index=False))


if __name__ == "__main__":
    with timed("exp05_factorial"):
        main()
