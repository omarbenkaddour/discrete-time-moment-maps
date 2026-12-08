"""Shared experiment harness: CV selection + one-shot test evaluation.

Protocol (identical to the reference benchmark): chronological 60/20/20
train/val/test on single series; five expanding-window CV folds inside the
training block; hyperparameters chosen on CV only; the test block is scored
once, report-only.  For episode data, selection uses held-out validation
episodes and the test episodes are scored once.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from momentops.models import (Fold, single_series_fold, episode_fold,
                              fraction_folds, rollout)
from momentops.metrics import score_runs, selection_score, run_models
from momentops.hmm import GaussianHMM

ALPHA_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


class GateCache:
    """HMM gates depend on (K, rep, fold, R) only - cache across alpha."""

    def __init__(self, seed=0, n_restarts=3):
        self.cache = {}
        self.seed, self.n_restarts = seed, n_restarts

    def hmm(self, key, train_X, R):
        k = ("hmm",) + key + (R,)
        if k not in self.cache:
            self.cache[k] = GaussianHMM(R, seed=self.seed,
                                        n_restarts=self.n_restarts).fit(train_X)
        return self.cache[k]


def cv_select(make_fold, model_specs, folds_def, base_builder, gate_cache=None,
              verbose=False):
    """make_fold(fold_def) -> Fold.  Returns (cv_frame, best_params)."""
    rows, best = [], {}
    folds = [make_fold(fd) for fd in folds_def]
    base_runs = []
    for f in folds:
        base = base_builder(f)
        base_runs.append([rollout(base, f, s) for s in range(len(f.eval_X))])
    for spec in model_specs:
        for cid, params in enumerate(spec["grid"]):
            scores = []
            for f, brun in zip(folds, base_runs):
                try:
                    m = spec["build"](params, f, gate_cache)
                    run = [rollout(m, f, s) for s in range(len(f.eval_X))]
                    scores.append(selection_score(f, run, brun))
                except Exception as e:
                    if verbose:
                        print(f"  CV fail {spec['name']} {params}: {e}")
                    scores.append(np.inf)
            rows.append(dict(model=spec["name"], candidate=cid, params=repr(params),
                             cv_score=float(np.mean(scores)),
                             cv_sd=float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
                             **{f"fold{i+1}": s for i, s in enumerate(scores)}))
    cv = pd.DataFrame(rows)
    for name, g in cv.groupby("model"):
        if not np.isfinite(g["cv_score"]).any():
            raise RuntimeError(f"No finite validation candidate for {name}")
        b = g.sort_values(["cv_score", "candidate"]).iloc[0]
        spec = next(s for s in model_specs if s["name"] == name)
        best[name] = spec["grid"][int(b["candidate"])]
    return cv, best


def final_eval(final_fold: Fold, model_specs, best, base_name="Persistence",
               gate_cache=None, keep_losses=True):
    """Fit selected candidates on the final training block, roll out on test."""
    models, meta = {}, {}
    for spec in model_specs:
        m = spec["build"](best[spec["name"]], final_fold, gate_cache)
        models[spec["name"]] = m
        meta[spec["name"]] = dict(params=best[spec["name"]],
                                  is_ceiling=spec.get("is_ceiling", False))
    runs = run_models(final_fold, models)
    per_target, macro, losses = score_runs(final_fold, runs, base_name=base_name,
                                           keep_losses=keep_losses)
    stab = []
    for name, m in models.items():
        st = m.stability()
        stab.append(dict(model=name, params=repr(meta[name]["params"]),
                         is_ceiling=meta[name]["is_ceiling"],
                         spectral_radius=st.get("spectral_radius", np.nan),
                         regime_radii=repr(st.get("regime_radii")),
                         occupancy=repr(st.get("occupancy"))))
    return dict(per_target=per_target, macro=macro, losses=losses,
                stability=pd.DataFrame(stab), models=models, runs=runs)


def macro_summary(macro: pd.DataFrame, extra_group=()):
    """Pool macro rows over sequences and horizons -> one skill per model.

    Primary columns use the per-order raw-MAE-ratio aggregation (see
    metrics.score_runs); the legacy rooted macro is carried for reference."""
    keys = ["model", *extra_group]
    g = (macro.groupby(keys, as_index=False)
         .apply(lambda d: pd.Series(dict(
             mean_raw_macro_ratio=float(np.average(d["raw_macro_ratio"], weights=d["n"])),
             mean_raw_macro_skill=float(np.average(d["raw_macro_skill"], weights=d["n"])),
             mean_std_macro_skill=float(np.average(d["std_macro_skill"], weights=d["n"])),
             mean_E_macro_ratio=float(np.average(d["E_macro_ratio"], weights=d["n"])),
             mean_E_macro_skill=float(np.average(d["E_macro_skill"], weights=d["n"])),
             n=int(d["n"].sum()))), include_groups=False))
    return g.sort_values(keys)
