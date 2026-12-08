"""Truncated-Hamburger realizability: checks, margins, calibration, projection.

Margin definitions
------------------
Balance a moment vector by its own top-order scale, s = |m_K|^{1/K},
m~_j = m_j / s^j (a diagonal congruence of the Hankel matrix: PSD and rank are
invariant, conditioning is not).  Two margins are reported:

  margin_lmin  = lambda_min( H(m~) )          (the paper's definition)
  margin_ratio = lambda_min / lambda_max      (scale-free variant)

Calibration (review section 8): the margin is NOT a coordinate-free distance
to the moment cone - it contracts with K even for exact distributions.
`shape_margin_table` evaluates it on exact Gaussian / uniform / Laplace /
Student-t / exponential moment sequences so every reported margin can be read
against the value an exact law of the same order would produce, and matched
forecast-vs-target comparisons replace cross-K comparisons.

Distance to the cone
--------------------
`cone_projection` computes the Euclidean projection of the balanced Hankel
matrix onto {H PSD} intersect {Hankel structure, mu_0 = 1} by Dykstra's
alternating projections.  The PSD Hankel set is the closure of the realizable
set (moment matrices of measures are dense in it), so the reported residual is
an honest distance to the closed moment cone, unlike the raw eigenvalue.
"""
from __future__ import annotations

import numpy as np

from .moments import m_to_q, signed_root


# ------------------------------------------------------------------- checks
def hankel_stack(M):
    """H_d = [m_{i+j}]_{i,j=0..d} with m_0 = 1, for K = 2d moments (batched)."""
    M = np.atleast_2d(np.asarray(M, dtype="float64"))
    n, K = M.shape
    assert K % 2 == 0, "K must be even"
    full = np.concatenate([np.ones((n, 1)), M], axis=1)
    idx = np.add.outer(np.arange(K // 2 + 1), np.arange(K // 2 + 1))
    return full[:, idx]


def balance(M):
    """m~_j = m_j / s^j with s = |m_K|^{1/K} (s=1 where m_K == 0)."""
    M = np.atleast_2d(np.asarray(M, dtype="float64"))
    n, K = M.shape
    s = np.abs(M[:, K - 1]) ** (1.0 / K)
    s = np.where(s > 0, s, 1.0)
    powers = np.arange(1, K + 1, dtype="float64")[None, :]
    return M / s[:, None] ** powers, s


def margins(M):
    """Balanced-Hankel margins. Returns dict of arrays (n,)."""
    Mb, s = balance(M)
    H = hankel_stack(Mb)
    fin = np.isfinite(H).all((1, 2))
    lmin = np.full(len(H), np.nan)
    lmax = np.full(len(H), np.nan)
    if fin.any():
        ev = np.linalg.eigvalsh(H[fin])
        lmin[fin], lmax[fin] = ev[:, 0], ev[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(lmax > 0, lmin / lmax, np.nan)
    return dict(margin_lmin=lmin, margin_ratio=ratio, lmax=lmax, scale=s)


def realizability(M, atol=1e-12, rtol=1e-10, rank_rtol=1e-12):
    """Reference finite-order Hamburger test: balanced-Hankel PSD plus the
    flat-extension rank condition in singular cases; delta_0 special-cased."""
    M = np.atleast_2d(np.asarray(M, dtype="float64"))
    n, K = M.shape
    assert K % 2 == 0
    fin = np.isfinite(M).all(1)
    s = signed_root(M[:, K - 1], K)
    positive = fin & (s > 0)
    zero_top = fin & (s == 0)
    zero_measure = zero_top & (np.max(np.abs(M), axis=1) <= atol)

    lmin = np.full(n, np.nan)
    lmax = np.full(n, np.nan)
    psd = np.zeros(n, bool)
    flat = np.zeros(n, bool)
    lmin[zero_measure], lmax[zero_measure] = 0.0, 1.0
    psd[zero_measure] = flat[zero_measure] = True

    if positive.any():
        powers = np.arange(1, K + 1, dtype="float64")[None, :]
        Mb = M[positive] / s[positive, None] ** powers
        H = hankel_stack(Mb)
        Hs = H[:, :-1, :-1]
        ev = np.linalg.eigvalsh(H)
        evs = np.linalg.eigvalsh(Hs)
        idx = np.flatnonzero(positive)
        lmin[idx], lmax[idx] = ev[:, 0], ev[:, -1]
        psd_local = ev[:, 0] >= -(atol + rtol * np.maximum(1.0, np.abs(ev[:, -1])))
        psd[idx] = psd_local
        thr = np.maximum(atol, rank_rtol * np.abs(ev[:, -1]))
        thrs = np.maximum(atol, rank_rtol * np.abs(evs[:, -1]))
        rank_h = (ev > thr[:, None]).sum(1)
        rank_hs = (evs > thrs[:, None]).sum(1)
        singular_psd = psd_local & (ev[:, 0] <= thr)
        flat[idx] = psd_local & ((~singular_psd) | (rank_h == rank_hs))

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(lmax > 0, lmin / lmax, np.nan)
    return dict(finite=fin, lmin=lmin, lmax=lmax, margin=ratio,
                margin_lmin=lmin, psd_ok=psd, flat_ok=flat,
                realizable=fin & psd & flat, zero_measure=zero_measure)


def domain_ok(M, tol=1e-12):
    Q = m_to_q(M)
    ok = np.isfinite(Q).all(1)
    for k in range(2, Q.shape[1] + 1, 2):
        ok &= Q[:, k - 1] >= -tol
    return ok


def ordering_ok(M, tol=1e-10):
    Q = m_to_q(M)
    ok = np.isfinite(Q).all(1)
    for k in range(2, Q.shape[1] + 1, 2):
        ok &= np.max(np.abs(Q[:, :k]), axis=1) <= Q[:, k - 1] + tol
    return ok


def count_realizability(raw):
    """Count finite invalid vectors separately from nonfinite predictions.

    The denominator of ``invalid_fraction`` is the number of finite vectors.
    Empty or entirely nonfinite inputs have an undefined (NaN) fraction.
    Inputs must contain all raw moments m1,...,mK for an even K.
    """
    raw = np.asarray(raw, dtype=float)
    if raw.ndim == 1:
        raw = raw[None, :]
    if raw.ndim != 2 or raw.shape[1] < 2 or raw.shape[1] % 2:
        raise ValueError("Supply complete vectors of even order K >= 2")
    finite = np.isfinite(raw).all(axis=1)
    valid = np.zeros(len(raw), dtype=bool)
    if finite.any():
        # Keep the original checker decision and tolerances. Domain and
        # power-order inequalities remain separately available diagnostics.
        valid[finite] = realizability(raw[finite])["realizable"]
    n = len(raw)
    n_finite = int(finite.sum())
    n_invalid = int((finite & ~valid).sum())
    return dict(n_total=n, n_nonfinite=n - n_finite,
                n_invalid=n_invalid,
                invalid_fraction=n_invalid / n_finite if n_finite else np.nan)


def audited_rollout(model, fold, s):
    """The original clipped rollout, with path-level safeguard indicators.

    Returns ``(origins, predictions, flags)``. Path flags have shape
    ``(max_horizon + 1, n_origins)``; ``saturation_fraction`` is the scalar
    coordinatewise fraction returned by the original rollout. A cumulative
    flag means the path used a safeguard, even when its output is finite.
    """
    from .models import ClosureModel, origins_for
    from .hierarchy import integrate_hierarchy

    X = fold.eval_X[s]
    L = model.L
    origins = origins_for(fold, s, L)
    origins = origins[origins >= L - 1]
    out = np.empty((fold.hmax + 1, len(origins), fold.K))
    flags = {key: np.zeros(out.shape[:2], dtype=bool) for key in
             ("pre_safeguard_nonfinite", "ever_nonfinite", "ever_clipped",
              "closure_ever_frozen")}
    if not len(origins):
        flags["saturation_fraction"] = 0.0
        return origins, out, flags
    buf = np.stack([X[origins - (L - 1) + j] for j in range(L)], axis=1)
    ctx = model.init_ctx(X, origins, times=fold.eval_times[s],
                         phase=fold.phases[s])
    out[0] = buf[:, -1]
    underlying = getattr(model, "model", model)
    lo, hi = fold.clip_lo, fold.clip_hi
    n_sat = 0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for h in range(1, fold.hmax + 1):
            frozen = np.zeros(len(origins), dtype=bool)
            if isinstance(underlying, ClosureModel):
                # Same arithmetic and reset semantics as ClosureModel.step.
                M = underlying.fold.decode(buf[:, -1])
                traj, frozen = integrate_hierarchy(
                    M, 0.0, 1, underlying.delta, underlying.spec,
                    closure=underlying.closure, substeps=underlying.substeps)
                y = underlying.fold.encode_raw(traj[1])
            else:
                y, ctx = model.step(buf, ctx)
            finite = np.isfinite(y)
            n_sat += int((~finite).sum()) + int(
                (finite & ((y < lo) | (y > hi))).sum())
            raw_finite = np.isfinite(fold.decode(y)).all(axis=1)
            nf = ~finite.all(axis=1) | ~raw_finite
            clipped = (finite & ((y < lo) | (y > hi))).any(axis=1)
            flags["pre_safeguard_nonfinite"][h] = nf
            flags["ever_nonfinite"][h] = flags["ever_nonfinite"][h - 1] | nf
            flags["ever_clipped"][h] = flags["ever_clipped"][h - 1] | clipped
            flags["closure_ever_frozen"][h] = (
                flags["closure_ever_frozen"][h - 1] | frozen)
            y = np.where(np.isposinf(y), hi, y)
            y = np.where(np.isneginf(y), lo, y)
            y = np.nan_to_num(y, nan=0.0)
            y = np.clip(y, lo, hi)
            out[h] = y
            buf = (np.concatenate([buf[:, 1:], y[:, None]], axis=1)
                   if L > 1 else y[:, None])
    flags["saturation_fraction"] = n_sat / (fold.hmax * len(origins) * fold.K)
    return origins, out, flags


# -------------------------------------------------------------- calibration
def exact_moment_sequences(K=8):
    """Raw moments m_1..m_K of exact reference laws (unit scale where natural)."""
    from math import factorial
    ks = np.arange(1, K + 1)
    gauss = np.array([0.0 if k % 2 else np.prod(np.arange(1, k, 2), dtype=float)
                      for k in ks])                       # (k-1)!! for even k
    uniform = np.array([0.0 if k % 2 else 1.0 / (k + 1) for k in ks])   # U[-1,1]
    laplace = np.array([0.0 if k % 2 else float(factorial(k)) for k in ks])
    expo = np.array([float(factorial(k)) for k in ks])                  # Exp(1)
    nu = 12.0
    tmom = []
    for k in ks:
        if k % 2:
            tmom.append(0.0)
        else:
            j = k // 2
            num = np.prod(np.arange(1, k, 2), dtype=float) * nu ** j
            den = np.prod([nu - 2 * i for i in range(1, j + 1)])
            tmom.append(num / den)
    rade = np.array([0.0 if k % 2 else 1.0 for k in ks])                # +/-1
    return {"gaussian": gauss, "uniform": uniform, "laplace": laplace,
            "exponential": expo, "student_t12": np.array(tmom), "rademacher": rade}


def shape_margin_table(K_list=(2, 4, 6, 8)):
    """Balanced margins of exact laws by K: the calibration the review asks for.
    Zero forecast error would still show these contractions."""
    import pandas as pd
    seqs = exact_moment_sequences(max(K_list))
    rows = []
    for name, m in seqs.items():
        for K in K_list:
            mg = margins(m[None, :K])
            rows.append(dict(distribution=name, K=K,
                             margin_lmin=float(mg["margin_lmin"][0]),
                             margin_ratio=float(mg["margin_ratio"][0])))
    return pd.DataFrame(rows)


# --------------------------------------------------------------- projection
def _proj_hankel_affine(H):
    """Average anti-diagonals -> nearest Hankel-structured matrix; pin H_00=1."""
    d = H.shape[0] - 1
    out = np.empty_like(H)
    for r in range(2 * d + 1):
        i0, i1 = max(0, r - d), min(r, d)
        vals = [H[i, r - i] for i in range(i0, i1 + 1)]
        v = float(np.mean(vals))
        for i in range(i0, i1 + 1):
            out[i, r - i] = v
    out[0, 0] = 1.0
    return out


def _proj_psd(H):
    w, V = np.linalg.eigh((H + H.T) / 2)
    w = np.maximum(w, 0.0)
    return (V * w) @ V.T


def cone_projection(m, max_iter=1000, tol=1e-12):
    """Dykstra projection of one moment vector onto the balanced moment cone.

    Returns dict with the projected RAW moment vector, the balanced Frobenius
    distance, a balanced coordinate-space distance (anti-diagonal multiplicity
    weights), and iterations used."""
    m = np.asarray(m, dtype="float64")
    K = len(m)
    Mb, s = balance(m[None])
    H0 = hankel_stack(Mb)[0]
    d = K // 2
    X = H0.copy()
    P = np.zeros_like(X)
    Q = np.zeros_like(X)
    for it in range(max_iter):
        Y = _proj_psd(X + P)
        P = X + P - Y
        X_new = _proj_hankel_affine(Y + Q)
        Q = Y + Q - X_new
        if np.linalg.norm(X_new - X) < tol:
            X = X_new
            break
        X = X_new
    # decode projected moments from the Hankel structure
    mu = np.empty(2 * d + 1)
    for r in range(2 * d + 1):
        i = min(r, d)
        mu[r] = X[i, r - i]
    m_proj_balanced = mu[1:]
    dist_f = float(np.linalg.norm(H0 - X))
    w = np.array([min(r, d) - max(0, r - d) + 1 for r in range(1, 2 * d + 1)],
                 dtype="float64")
    diff = Mb[0] - m_proj_balanced
    dist_c = float(np.sqrt(np.sum(w * diff ** 2)))
    powers = np.arange(1, K + 1, dtype="float64")
    return dict(m_projected=m_proj_balanced * s[0] ** powers,
                dist_frobenius=dist_f, dist_coord=dist_c, iterations=it + 1,
                scale=float(s[0]))


def cone_distances(M, **kw):
    """Batched cone_projection distances (loops; cheap for d <= 5)."""
    M = np.atleast_2d(M)
    out = np.empty((len(M), 2))
    for i, m in enumerate(M):
        r = cone_projection(m, **kw)
        out[i] = (r["dist_frobenius"], r["dist_coord"])
    return out


# -------------------------------------------------------------------- stress
def perturbation_stress(X_state, decode, resid, gammas, mode="joint",
                        n_mc=200, seed=0, block=5):
    """Fraction of perturbed forecasts leaving the realizable set.

    X_state (n, K): forecasts in MODEL space.  decode: model space -> raw.
    resid (m, K): one-step residuals in the same model space (validation-
    calibrated).  Modes:
      independent  N(0, diag(gamma^2 sd_k^2))     (the paper's original test)
      joint        N(0, gamma^2 Cov(resid))       (joint empirical covariance)
      empirical    gamma * (block-resampled actual residual VECTORS)
    """
    rng = np.random.default_rng(seed)
    X = np.atleast_2d(X_state)
    n, K = X.shape
    R = np.atleast_2d(resid)
    R = R[np.isfinite(R).all(1)]
    sd = R.std(0)
    cov = np.cov(R.T) if K > 1 else np.array([[R.var()]])
    try:
        L = np.linalg.cholesky(cov + 1e-12 * np.eye(K))
    except np.linalg.LinAlgError:
        L = np.diag(sd)
    rows = []
    for g in gammas:
        bad = 0
        tot = 0
        for _ in range(n_mc):
            if mode == "independent":
                eps = rng.normal(size=(n, K)) * sd[None] * g
            elif mode == "joint":
                eps = rng.normal(size=(n, K)) @ L.T * g
            elif mode == "empirical":
                # moving-block resample of residual rows, then scale by gamma
                m = len(R)
                nb = int(np.ceil(n / block))
                starts = rng.integers(0, m - block + 1, size=nb)
                idx = (starts[:, None] + np.arange(block)[None]).ravel()[:n]
                eps = R[idx] * g
            else:
                raise ValueError(mode)
            Mp = decode(X + eps)
            rz = realizability(Mp)
            bad += int((~rz["realizable"]).sum())
            tot += n
        rows.append(dict(gamma=float(g), mode=mode, frac_invalid=bad / tot,
                         n_forecasts=n, n_mc=n_mc))
    return rows
