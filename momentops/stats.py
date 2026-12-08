"""Statistical inference: episode CIs, stationary bootstrap, HAC DM tests."""
from __future__ import annotations

import numpy as np
from scipy import stats as sps


def episode_ci(values, conf=0.95):
    """Mean and t-interval across INDEPENDENT episodes (the unit of inference
    for the synthetic experiments)."""
    v = np.asarray(values, dtype="float64")
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return dict(mean=float(v.mean()) if n else np.nan, lo=np.nan, hi=np.nan,
                    sd=np.nan, n=n)
    m, s = v.mean(), v.std(ddof=1)
    half = sps.t.ppf(0.5 + conf / 2, n - 1) * s / np.sqrt(n)
    return dict(mean=float(m), lo=float(m - half), hi=float(m + half),
                sd=float(s), n=n)


def paired_t(a, b):
    """Paired t-test across matched units (folds, episodes)."""
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    d = a - b
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return dict(t=np.nan, p=np.nan, mean_diff=np.nan, n=len(d))
    t, p = sps.ttest_1samp(d, 0.0)
    return dict(t=float(t), p=float(p), mean_diff=float(d.mean()), n=len(d))


# ------------------------------------------------------------- HAC / DM test
def newey_west_var(d, lag):
    """Bartlett-kernel long-run variance of the mean of d."""
    d = np.asarray(d, dtype="float64")
    n = len(d)
    dc = d - d.mean()
    v = dc @ dc / n
    for l in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - l / (lag + 1)) * (dc[l:] @ dc[:-l]) / n
    return v / n


def dm_test(loss_a, loss_b, h, min_n=30):
    """Diebold-Mariano with Bartlett HAC through lag h-1 and the
    Harvey-Leybourne-Newbold small-sample correction; p from t_{n-1}.

    Negative stat means model A has smaller loss.  For overlapping h-step
    forecasts the moving-average order of the loss differential is h-1, which
    sets the HAC lag."""
    d = np.asarray(loss_a, dtype="float64") - np.asarray(loss_b, dtype="float64")
    d = d[np.isfinite(d)]
    n = len(d)
    if n < min_n:
        return dict(stat=np.nan, p=np.nan, n=n, mean_diff=np.nan)
    var = newey_west_var(d, max(h - 1, 0))
    if not np.isfinite(var) or var <= 0:
        return dict(stat=np.nan, p=np.nan, n=n, mean_diff=float(d.mean()))
    stat = d.mean() / np.sqrt(var)
    hln = np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    stat *= hln
    p = 2 * (1 - sps.t.cdf(abs(stat), df=n - 1))
    return dict(stat=float(stat), p=float(p), n=n, mean_diff=float(d.mean()))


# ------------------------------------------------------ stationary bootstrap
def stationary_bootstrap_indices(n, mean_block, rng):
    """Politis-Romano stationary bootstrap: geometric block lengths with mean
    `mean_block`, wrap-around."""
    p = 1.0 / float(mean_block)
    idx = np.empty(n, dtype=np.int64)
    t = rng.integers(n)
    for i in range(n):
        idx[i] = t
        if rng.random() < p:
            t = rng.integers(n)
        else:
            t = (t + 1) % n
    return idx


def bootstrap_skill_ci(loss_model, loss_base, mean_block, n_boot=2000,
                       conf=0.95, seed=0):
    """CI for skill = 1 - mean(loss_model)/mean(loss_base) under the paired
    stationary bootstrap (same resampled time indices in both series, so the
    cross-series dependence and the serial dependence are both preserved)."""
    a = np.asarray(loss_model, dtype="float64")
    b = np.asarray(loss_base, dtype="float64")
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    n = len(a)
    if n < 10:
        return dict(skill=np.nan, lo=np.nan, hi=np.nan, n=n)
    rng = np.random.default_rng(seed)
    skills = np.empty(n_boot)
    for i in range(n_boot):
        idx = stationary_bootstrap_indices(n, mean_block, rng)
        denom = b[idx].mean()
        skills[i] = 1 - a[idx].mean() / denom if denom > 0 else np.nan
    lo, hi = np.nanpercentile(skills, [(1 - conf) / 2 * 100, (1 + conf) / 2 * 100])
    return dict(skill=float(1 - a.mean() / b.mean()), lo=float(lo), hi=float(hi),
                n=n, mean_block=float(mean_block))


def stationary_bootstrap_mean_diff(loss_a, loss_b, mean_block, n_boot=10000,
                                   conf=0.95, seed=0):
    """Paired stationary-bootstrap sensitivity for a mean loss differential.

    The same time indices resample both model losses.  The confidence interval
    is the percentile interval for ``mean(loss_a - loss_b)``.  The two-sided
    p-value resamples the centered differential under the null and uses the
    finite-bootstrap correction ``(b + 1) / (B + 1)``.
    """
    a = np.asarray(loss_a, dtype="float64")
    b = np.asarray(loss_b, dtype="float64")
    valid = np.isfinite(a) & np.isfinite(b)
    d = a[valid] - b[valid]
    n = len(d)
    if n < 10:
        return dict(mean_diff=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=n,
                    mean_block=float(mean_block), n_boot=int(n_boot))
    generator = np.random.default_rng(seed)
    observed = float(d.mean())
    centered = d - observed
    boot = np.empty(n_boot)
    boot_null = np.empty(n_boot)
    for i in range(n_boot):
        idx = stationary_bootstrap_indices(n, mean_block, generator)
        boot[i] = d[idx].mean()
        boot_null[i] = centered[idx].mean()
    lo, hi = np.percentile(
        boot, [(1 - conf) / 2 * 100, (1 + conf) / 2 * 100])
    p = (1 + np.count_nonzero(np.abs(boot_null) >= abs(observed))) / (n_boot + 1)
    return dict(mean_diff=observed, lo=float(lo), hi=float(hi), p=float(p), n=n,
                mean_block=float(mean_block), n_boot=int(n_boot))


def benjamini_hochberg(pvalues):
    """Benjamini-Hochberg adjusted p-values in the original input order."""
    p = np.asarray(pvalues, dtype="float64")
    out = np.full_like(p, np.nan)
    finite = np.flatnonzero(np.isfinite(p))
    if len(finite) == 0:
        return out
    order = finite[np.argsort(p[finite], kind="mergesort")]
    ranked = p[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out[order] = np.minimum(adjusted, 1.0)
    return out
