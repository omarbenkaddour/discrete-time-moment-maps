"""Exp 04 - episode-based operator learning (review section 4).

The single-trajectory design cannot establish operator learning: 20,000 paths
are particles of ONE evolving law, so there is one moment trajectory, split
chronologically, mostly near stationarity.  This experiment replaces it:

  - E = 80 independent ensemble episodes per system (48 train / 12 val / 20
    test), each with FRESH particles, its own varied initial law (Gaussian or
    two-component mixture, jittered mean/scale), and - for ForcedOU - its own
    forcing phase ~ U[0, 2 pi).
  - Whole-episode holdout: selection on validation episodes, one report-only
    pass over test episodes.  Episode-level t confidence intervals (episodes
    are genuinely independent).
  - Learning curves in ensemble size N (nested sub-ensembles 500 / 2000 /
    8000 / 20000), training-episode count, and sequence length.
  - Origin-time decomposition (transient / mid / stationary) so transient
    forecastability is separated from stationary particle noise.
  - The ForcedOU oracle-phase baseline (sin/cos clock features) demanded by
    the review, the exact propagator oracles, and the learned-closure
    integrator on the non-closed systems.
  - Arm B (OU): sigma varies across episodes - a mixed-parameter task where
    no single current-state affine map is exact and memory must identify the
    episode's parameters.

Wall-clock note: simulation is the dominant cost (~2,400 EM steps x 20,000
paths x 380 episodes).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from momentops.util import timed, save_csv, rng
from momentops.sdes import SYSTEMS, generate_episodes
from momentops.hierarchy import LearnedClosure
from momentops.models import (Persistence, MeanModel, TrailingMean, RidgeOperator, RidgeVAR,
                              PolyRidge, KMeansSwitch, HMMSwitchModel,
                              OracleModel, PhaseRidge, ClosureModel,
                              episode_fold)
from momentops.metrics import run_models, score_runs
from momentops.stats import episode_ci
from common import ALPHA_GRID, GateCache, cv_select, final_eval

PHYS_HORIZONS = (0.1, 0.5, 1.0, 2.0, 4.0, 6.0)
K_LIST = (2, 4, 6, 8)
SUBENS = (500, 2000, 8000)
N_PATHS = 20_000
E_TRAIN, E_VAL, E_TEST = 48, 12, 20
R_SWITCH = 3

SEED_BASE = {"OU": 10_000, "ForcedOU": 20_000, "Cubic": 30_000, "DW": 40_000,
             "OU_paramvar": 50_000}


def sim_all(system, arm_b=False):
    spec = SYSTEMS[system]
    T = 24.0 if system == "DW" else 12.0
    n_ep = E_TRAIN + E_VAL + E_TEST
    t0 = time.time()
    eps = generate_episodes(system, n_ep, T, N_PATHS,
                            SEED_BASE[system + ("_paramvar" if arm_b else "")],
                            subensembles=SUBENS, vary_phase=True,
                            sigma_range=(0.2, 0.4) if arm_b else None)
    print(f"  [{system}{'/B' if arm_b else ''}] simulated {n_ep} episodes "
          f"in {time.time()-t0:.0f}s")
    return eps


def build_specs(system, K, delta, train_eps):
    spec = SYSTEMS[system]
    out = [
        dict(name="Persistence", grid=[{}], build=lambda p, f, g: Persistence()),
        dict(name="Mean", grid=[{}], build=lambda p, f, g: MeanModel().fit(f.train_X)),
        dict(name="TrailingMean22", grid=[{}],
             build=lambda p, f, g: TrailingMean(22).fit(f.train_X)),
        dict(name="Affine", grid=[dict(alpha=a) for a in ALPHA_GRID],
             build=lambda p, f, g: RidgeOperator(p["alpha"]).fit(f.train_X)),
        dict(name="Poly2", grid=[dict(alpha=a) for a in ALPHA_GRID],
             build=lambda p, f, g: PolyRidge(p["alpha"]).fit(f.train_X)),
        dict(name="VAR5", grid=[dict(alpha=a) for a in ALPHA_GRID],
             build=lambda p, f, g: RidgeVAR(5, p["alpha"]).fit(f.train_X)),
        dict(name="KMeansSwitch", grid=[dict(alpha=a) for a in ALPHA_GRID],
             build=lambda p, f, g: KMeansSwitch(R_SWITCH, p["alpha"]).fit(f.train_X)),
        dict(name="HMMSwitch", grid=[dict(alpha=a) for a in ALPHA_GRID],
             build=lambda p, f, g: HMMSwitchModel(R_SWITCH, p["alpha"]).fit(
                 f.train_X, hmm=g.hmm((system, K, f.name), f.train_X, R_SWITCH))),
    ]
    if spec.c3 == 0.0:
        out.append(dict(name="Oracle", grid=[{}], is_ceiling=True,
                        build=lambda p, f, g: OracleModel(f, spec, delta)))
    if spec.famp != 0.0:
        out.append(dict(
            name="PhaseOracleRidge", grid=[dict(alpha=a) for a in ALPHA_GRID],
            is_ceiling=True,
            build=lambda p, f, g: PhaseRidge(p["alpha"], spec.omega).fit(
                f.train_X, f.train_times, train_phases=f.train_phases)))
    if spec.c3 != 0.0:
        M_train_full = np.concatenate([e.M[:, :K + 2] for e in train_eps])
        out.append(dict(
            name="ClosureLearned_d2",
            grid=[dict(alpha=a) for a in (1e-8, 1e-4, 1e-2)],
            build=lambda p, f, g: ClosureModel(
                f, spec, delta,
                LearnedClosure(alpha=p["alpha"], degree=2).fit(M_train_full, K))))
    return out


def episode_summaries(macro, model_names, extra):
    """Origin-weighted horizon skill per episode, then equal-episode t intervals."""
    rows = []
    for name in model_names:
        g = macro[macro.model == name]
        per_ep = g.groupby("seq").apply(
            lambda d: np.average(d["raw_macro_skill"], weights=d["n"]),
            include_groups=False)
        ci = episode_ci(per_ep.to_numpy())
        rows.append(dict(model=name, **extra, skill_mean=ci["mean"],
                         skill_lo=ci["lo"], skill_hi=ci["hi"], sd=ci["sd"],
                         n_episodes=ci["n"]))
    return rows


def main():
    headline, per_h_rows, curves, bucket_rows = [], [], [], []

    for system in ("OU", "ForcedOU", "Cubic", "DW"):
        eps = sim_all(system)
        spec = SYSTEMS[system]
        delta = spec.delta
        horizons = tuple(int(round(t / delta)) for t in PHYS_HORIZONS)
        train_eps = eps[:E_TRAIN]
        val_eps = eps[E_TRAIN:E_TRAIN + E_VAL]
        test_eps = eps[E_TRAIN + E_VAL:]

        for K in K_LIST:
            t0 = time.time()
            gc = GateCache(seed=42, n_restarts=3)
            specs = build_specs(system, K, delta, train_eps)

            def mk_fold(fd, K=K):
                return episode_fold(train_eps, val_eps, K, "rooted", horizons,
                                    delta, name="val")

            cv, best = cv_select(mk_fold, specs, [dict(name="val")],
                                 base_builder=lambda f: Persistence(),
                                 gate_cache=gc)
            final_fold = episode_fold(train_eps, test_eps, K, "rooted",
                                      horizons, delta, name="final")
            res = final_eval(final_fold, specs, best, gate_cache=gc)
            macro = res["macro"]
            names = [s["name"] for s in specs]
            headline += [dict(system=system, K=K, arm="A",
                              params=repr(best[r["model"]]), **r)
                         for r in episode_summaries(macro, names, {})]

            for h in horizons:
                mh = macro[macro.horizon == h]
                for name in names:
                    g = mh[mh.model == name]
                    ci = episode_ci(g["raw_macro_skill"].to_numpy())
                    per_h_rows.append(dict(system=system, K=K, model=name,
                                           horizon_steps=h,
                                           horizon_phys=h * delta,
                                           skill_mean=ci["mean"],
                                           skill_lo=ci["lo"], skill_hi=ci["hi"]))

            # ---- origin-time buckets (transient / mid / stationary)
            T_rows = len(test_eps[0].M)
            b1, b2 = int(2.0 / delta), int(6.0 / delta)
            for bname, (lo, hi) in (("transient", (0, b1)),
                                    ("mid", (b1 + 1, b2)),
                                    ("stationary", (b2 + 1, T_rows - 1))):
                bf = episode_fold(train_eps, test_eps, K, "rooted", horizons,
                                  delta, name=f"bucket_{bname}")
                bf.eval_ranges = [(lo, hi)] * len(test_eps)
                use = {n_: res["models"][n_] for n_ in ("Affine", "HMMSwitch", "VAR5")
                       if n_ in res["models"]}
                use["Persistence"] = res["models"]["Persistence"]
                _, bmacro, _ = score_runs(bf, run_models(bf, use))
                bucket_rows += [dict(system=system, K=K, bucket=bname, **r)
                                for r in episode_summaries(
                                    bmacro, list(use), {})]

            # ---- learning curves (K = 4 only, to bound compute)
            if K == 4:
                aff_a = best["Affine"]["alpha"]
                hmm_a = best["HMMSwitch"]["alpha"]
                for E_tr in (6, 12, 24, 48):
                    f_e = episode_fold(train_eps[:E_tr], test_eps, K, "rooted",
                                       horizons, delta)
                    models = dict(Persistence=Persistence(),
                                  Affine=RidgeOperator(aff_a).fit(f_e.train_X),
                                  VAR5=RidgeVAR(5, best["VAR5"]["alpha"]).fit(f_e.train_X),
                                  HMMSwitch=HMMSwitchModel(R_SWITCH, hmm_a).fit(f_e.train_X))
                    _, m_e, _ = score_runs(f_e, run_models(f_e, models))
                    curves += [dict(system=system, K=K, curve="n_train_episodes",
                                    x=E_tr, **r)
                               for r in episode_summaries(m_e, list(models), {})]
                for N_sub in SUBENS + (N_PATHS,):
                    def eps_at(N, group):
                        out = []
                        for e in group:
                            M = e.M if N == N_PATHS else e.M_sub[N]
                            out.append(type(e)(system=e.system, M=M, times=e.times,
                                               phase=e.phase, law=e.law))
                        return out
                    f_n = episode_fold(eps_at(N_sub, train_eps),
                                       eps_at(N_sub, test_eps), K, "rooted",
                                       horizons, delta)
                    models = dict(Persistence=Persistence(),
                                  Affine=RidgeOperator(aff_a).fit(f_n.train_X),
                                  HMMSwitch=HMMSwitchModel(R_SWITCH, hmm_a).fit(f_n.train_X))
                    if spec.c3 == 0.0:
                        models["Oracle"] = OracleModel(f_n, spec, delta)
                    _, m_n, _ = score_runs(f_n, run_models(f_n, models))
                    curves += [dict(system=system, K=K, curve="ensemble_size",
                                    x=N_sub, **r)
                               for r in episode_summaries(m_n, list(models), {})]
                for L_frac in (0.25, 0.5, 1.0):
                    L = int(L_frac * len(train_eps[0].M))
                    cut = [type(e)(system=e.system, M=e.M[:L], times=e.times[:L],
                                   phase=e.phase, law=e.law) for e in train_eps]
                    f_l = episode_fold(cut, test_eps, K, "rooted", horizons, delta)
                    models = dict(Persistence=Persistence(),
                                  Affine=RidgeOperator(aff_a).fit(f_l.train_X),
                                  HMMSwitch=HMMSwitchModel(R_SWITCH, hmm_a).fit(f_l.train_X))
                    _, m_l, _ = score_runs(f_l, run_models(f_l, models))
                    curves += [dict(system=system, K=K, curve="train_length_frac",
                                    x=L_frac, **r)
                               for r in episode_summaries(m_l, list(models), {})]
            print(f"  {system} K={K} done ({time.time()-t0:.0f}s)")

    # ---------------- Arm B: parameter-varied OU
    eps_b = sim_all("OU", arm_b=True)
    spec = SYSTEMS["OU"]
    delta = spec.delta
    horizons = tuple(int(round(t / delta)) for t in PHYS_HORIZONS)
    train_b, val_b, test_b = eps_b[:E_TRAIN], eps_b[E_TRAIN:E_TRAIN + E_VAL], eps_b[E_TRAIN + E_VAL:]
    for K in (2, 4):
        gc = GateCache(seed=42, n_restarts=3)
        specs = [s for s in build_specs("OU", K, delta, train_b)
                 if s["name"] != "Oracle"]           # no single oracle exists now

        def mk_fold(fd, K=K):
            return episode_fold(train_b, val_b, K, "rooted", horizons, delta,
                                name="val")

        cv, best = cv_select(mk_fold, specs, [dict(name="val")],
                             base_builder=lambda f: Persistence(), gate_cache=gc)
        f_b = episode_fold(train_b, test_b, K, "rooted", horizons, delta)
        res = final_eval(f_b, specs, best, gate_cache=gc)
        headline += [dict(system="OU_sigma_varied", K=K, arm="B",
                          params=repr(best[r["model"]]), **r)
                     for r in episode_summaries(res["macro"],
                                                [s["name"] for s in specs], {})]
        print(f"  OU/B K={K} done")

    save_csv(pd.DataFrame(headline), "exp04_episode_headline")
    save_csv(pd.DataFrame(per_h_rows), "exp04_episode_by_horizon")
    save_csv(pd.DataFrame(curves), "exp04_learning_curves")
    save_csv(pd.DataFrame(bucket_rows), "exp04_origin_buckets")

    hd = pd.DataFrame(headline)
    print("\n== held-out-episode skill, mean [95% CI] ==")
    for (sysname, K), g in hd.groupby(["system", "K"]):
        if K != 4 and sysname != "OU_sigma_varied":
            continue
        print(f"\n{sysname} K={K}")
        for _, r in g.sort_values("skill_mean", ascending=False).iterrows():
            print(f"  {r['model']:>20s}  {r['skill_mean']:+.3f} "
                  f"[{r['skill_lo']:+.3f}, {r['skill_hi']:+.3f}]")


if __name__ == "__main__":
    with timed("exp04_episodes"):
        main()
