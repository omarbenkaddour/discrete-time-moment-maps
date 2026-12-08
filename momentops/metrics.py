"""Error families and fold scoring.

Reported per (model, horizon, order):

mae_raw      mean |mhat_k - m_k|                  raw moment units (interpretable)
rmse_raw     root mean square of the same
E_rooted     mean |mhat_k - m_k|^{1/k}            the paper's root-after-error
mae_q        mean |qhat_k - q_k|                  signed-root coordinate MAE
mae_std      mean |mhat_k - m_k| / sd_k           standardized by the training SD
rmse_std     RMS  |mhat_k - m_k| / sd_k           of the target coordinate

plus matched persistence baselines. The primary paper score uses raw-moment
MAE ratios; rooted and standardized errors are additional diagnostics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import Fold, pairs, rollout


def train_raw_sd(fold: Fold):
    """Training-period SD of each raw-moment coordinate (for mae_std)."""
    M = np.concatenate([fold.decode(X) for X in fold.train_X], axis=0)
    sd = M.std(0)
    return np.where(sd > 0, sd, 1.0)


def loss_tables(Mhat, Mtrue, sd):
    from .moments import m_to_q
    A = np.abs(Mhat - Mtrue)
    K = A.shape[1]
    root = np.empty_like(A)
    for k in range(1, K + 1):
        root[:, k - 1] = A[:, k - 1] ** (1.0 / k)
    q_abs = np.abs(m_to_q(Mhat) - m_to_q(Mtrue))
    std = A / sd[None, :]
    return dict(raw=A, rooted=root, q=q_abs, std=std)


def run_models(fold: Fold, models: dict):
    """Roll out every model on every eval sequence once."""
    runs = {}
    for name, m in models.items():
        runs[name] = [rollout(m, fold, s) for s in range(len(fold.eval_X))]
    return runs


def score_runs(fold: Fold, runs: dict, base_name="Persistence",
               keep_losses=False, extra_cols=None):
    """Long-form scores per (model, sequence, horizon, order) plus macro rows.

    Returns (per_target_df, macro_df, losses) where losses[(model, seq, h)] is
    the (n, K) rooted loss table (kept only if keep_losses, for DM tests /
    bootstrap)."""
    sd = train_raw_sd(fold)
    base = runs[base_name]
    rows, macro_rows = [], []
    losses = {}
    for name, per_seq in runs.items():
        for s, (o, out, sat) in enumerate(per_seq):
            bo, bout, _ = base[s]
            sel = np.searchsorted(bo, o)
            assert np.array_equal(bo[sel], o), "origin alignment failed"
            for h in fold.horizons:
                r, t = pairs(fold, s, o, h)
                if len(r) == 0:
                    continue
                Mtrue = fold.eval_M[s][t]
                Mhat = fold.decode(out[h][r])
                Mbase = fold.decode(bout[h][sel][r])
                L = loss_tables(Mhat, Mtrue, sd)
                Lb = loss_tables(Mbase, Mtrue, sd)
                if keep_losses:
                    losses[(name, s, h)] = L
                    losses[(base_name + "@base", s, h)] = Lb
                em = float(np.nanmean(L["rooted"]))
                eb = float(np.nanmean(Lb["rooted"]))
                # Primary aggregation (paper): per-order raw-MAE ratios to the
                # matched persistence baseline, averaged over orders.  Each
                # order enters through its own dimensionless ratio; raw units
                # are never mixed and no root reweighting is applied.  The
                # rooted macro is retained as a legacy diagnostic only.
                r_k = np.nanmean(L["raw"], axis=0) / np.maximum(
                    np.nanmean(Lb["raw"], axis=0), 1e-300)
                std_m = float(np.nanmean(L["std"]))
                std_b = float(np.nanmean(Lb["std"]))
                macro_rows.append(dict(model=name, seq=s, horizon=h, n=len(t),
                                       raw_macro_ratio=float(np.mean(r_k)),
                                       raw_macro_skill=float(1 - np.mean(r_k)),
                                       std_macro=std_m, std_macro_base=std_b,
                                       std_macro_skill=(1 - std_m / std_b
                                                        if std_b > 0 else np.nan),
                                       E_macro=em, E_macro_base=eb,
                                       E_macro_ratio=em / eb if eb > 0 else np.nan,
                                       E_macro_skill=1 - em / eb if eb > 0 else np.nan,
                                       sat_frac=sat,
                                       **(extra_cols or {})))
                for k in range(1, fold.K + 1):
                    d = dict(model=name, seq=s, horizon=h, order=k, n=len(t),
                             **(extra_cols or {}))
                    for fam in ("raw", "rooted", "q", "std"):
                        v = float(np.nanmean(L[fam][:, k - 1]))
                        vb = float(np.nanmean(Lb[fam][:, k - 1]))
                        key = {"raw": "mae_raw", "rooted": "E_rooted",
                               "q": "mae_q", "std": "mae_std"}[fam]
                        d[key] = v
                        d[key + "_base"] = vb
                        d[key + "_skill"] = 1 - v / vb if vb > 0 else np.nan
                    d["rmse_raw"] = float(np.sqrt(np.nanmean(L["raw"][:, k - 1] ** 2)))
                    d["rmse_std"] = float(np.sqrt(np.nanmean(L["std"][:, k - 1] ** 2)))
                    rows.append(d)
    return pd.DataFrame(rows), pd.DataFrame(macro_rows), losses


def pool_over_seqs(per_target: pd.DataFrame, weights="n"):
    """n-weighted pooling of per-sequence scores to per (model, horizon, order)."""
    def agg(g):
        w = g["n"].to_numpy(dtype="float64")
        out = {"n": int(w.sum())}
        for c in g.columns:
            if c in ("model", "horizon", "order", "seq", "n") or g[c].dtype == object:
                continue
            out[c] = float(np.average(g[c].to_numpy(dtype="float64"), weights=w))
        return pd.Series(out)
    keys = ["model", "horizon"] + (["order"] if "order" in per_target else [])
    return per_target.groupby(keys, as_index=False).apply(agg, include_groups=False)


def selection_score(fold: Fold, run, base_run):
    """CV objective: per-order raw-MAE ratio to matched persistence, averaged
    over orders, then averaged equally over horizons (pooled over eval
    sequences). Reporting instead weights horizons by origin counts within
    each episode and then averages episodes equally."""
    ratios = []
    for h in fold.horizons:
        num = np.zeros(fold.K)
        den = np.zeros(fold.K)
        cnt = 0
        for s, (o, out, _) in enumerate(run):
            bo, bout, _ = base_run[s]
            sel = np.searchsorted(bo, o)
            r, t = pairs(fold, s, o, h)
            if len(r) == 0:
                continue
            Mtrue = fold.eval_M[s][t]
            Mhat = fold.decode(out[h][r])
            Mbase = fold.decode(bout[h][sel][r])
            num += np.nansum(np.abs(Mhat - Mtrue), axis=0)
            den += np.nansum(np.abs(Mbase - Mtrue), axis=0)
            cnt += 1
        if cnt == 0 or not np.isfinite(num).all() or (den <= 0).any():
            return np.inf
        ratios.append(float(np.mean(num / den)))
    return float(np.mean(ratios))
