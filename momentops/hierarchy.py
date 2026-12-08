"""Exact moment hierarchies for scalar polynomial-drift diffusions.

For dX = b(X,t) dt + sigma dW with b(x,t) = c0 + famp sin(omega t + phase)
+ c1 x + c3 x^3, Ito's formula gives, for every k >= 1 (m_0 = 1, m_{-1} = 0):

    dm_k/dt = k [ (c0 + famp sin(omega t + phase)) m_{k-1} + c1 m_k + c3 m_{k+2} ]
              + (1/2) k (k-1) sigma^2 m_{k-2}.

Specializations (matching the paper's four systems):

    OU        dm_k/dt = -k m_k + (1/2)k(k-1)(0.3)^2 m_{k-2}                 closed
    ForcedOU  dm_k/dt = k sin(2 pi t/5) m_{k-1} - k m_k + (1/2)k(k-1)(0.3)^2 m_{k-2}
                                                       closed, time-varying (clock)
    Cubic     dm_k/dt = -k m_{k+2} + (1/2)k(k-1)(0.5)^2 m_{k-2}         not closed
    DW        dm_k/dt = k m_k - k m_{k+2} + (1/2)k(k-1)(0.25)^2 m_{k-2} not closed

The truncation at order K therefore requires m_{K+1} and m_{K+2} exactly when
c3 != 0; a *closure* supplies them.  Closures implemented: zero truncation,
Gaussian (normal) closure, and a learned instantaneous closure
(m_{K+1}, m_{K+2}) ~ f(m_1..m_K) fit by ridge regression - the baseline the
paper is positioned against.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from .sdes import SDESpec
from .moments import gaussian_raw_moments


# ----------------------------------------------------------- RHS of hierarchy
def hierarchy_rhs(M, t, spec: SDESpec, phase: float = 0.0, M_top=None):
    """dM/dt for raw moments M (n, K).  M_top (n, 2) supplies m_{K+1}, m_{K+2}
    when the drift has a cubic term; ignored otherwise."""
    M = np.atleast_2d(M)
    n, K = M.shape
    full = np.concatenate([np.ones((n, 1)), M], axis=1)          # m_0..m_K
    force = spec.c0 + (spec.famp * np.sin(spec.omega * t + phase) if spec.famp else 0.0)
    out = np.empty_like(M)
    for k in range(1, K + 1):
        acc = force * full[:, k - 1] + spec.c1 * full[:, k]
        if spec.c3 != 0.0:
            if k + 2 <= K:
                m_k2 = full[:, k + 2]
            else:
                if M_top is None:
                    raise ValueError("hierarchy is not closed at this K: supply M_top")
                m_k2 = M_top[:, k + 2 - K - 1]
            acc = acc + spec.c3 * m_k2
        acc = k * acc
        if k >= 2:
            acc = acc + 0.5 * k * (k - 1) * spec.sigma ** 2 * full[:, k - 2]
        out[:, k - 1] = acc
    return out


# ------------------------------------------------------------------- closures
class ZeroClosure:
    name = "zero"

    def __call__(self, M, t):
        return np.zeros((np.atleast_2d(M).shape[0], 2))


class GaussianClosure:
    """Normal closure: replace m_{K+1}, m_{K+2} by the moments of
    N(m_1, m_2 - m_1^2).  Variance is floored at 0.  Vectorized via the
    recursion m_n = mu m_{n-1} + (n-1) v m_{n-2}."""
    name = "gaussian"

    def __call__(self, M, t):
        M = np.atleast_2d(M)
        n, K = M.shape
        mu = M[:, 0]
        var = np.maximum(M[:, 1] - mu ** 2, 0.0) if K >= 2 else np.zeros_like(mu)
        prev2 = np.ones(n)          # m_0
        prev1 = mu.copy()           # m_1
        for order in range(2, K + 3):
            cur = mu * prev1 + (order - 1) * var * prev2
            prev2, prev1 = prev1, cur
            if order == K + 1:
                mK1 = cur.copy()
        return np.column_stack([mK1, prev1])


class LearnedClosure:
    """Instantaneous learned closure (m_{K+1}, m_{K+2}) ~ f(m_1..m_K).

    Fit by ridge regression on training rows of the observed moment series
    (which extends through order K+2).  degree=2 adds pairwise polynomial
    features.  This is the 'learned moment closure' baseline: the known
    moment ODEs are integrated with f plugged in for the unresolved orders.
    """
    name = "learned"

    def __init__(self, alpha=1e-6, degree=1):
        self.alpha, self.degree = alpha, degree

    def fit(self, M_full, K):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler
        X = M_full[:, :K]
        Y = M_full[:, K:K + 2]
        self.K = K
        self.poly = (PolynomialFeatures(self.degree, include_bias=False)
                     if self.degree > 1 else None)
        F = self.poly.fit_transform(X) if self.poly is not None else X
        self.scaler = StandardScaler().fit(F)
        self.reg = Ridge(alpha=self.alpha).fit(self.scaler.transform(F), Y)
        return self

    def __call__(self, M, t):
        M = np.atleast_2d(M)
        F = self.poly.transform(M) if self.poly is not None else M
        return self.reg.predict(self.scaler.transform(F))


# ------------------------------------------------------------- RK4 integration
def integrate_hierarchy(M0, t0, n_steps, delta, spec: SDESpec, closure=None,
                        phase: float = 0.0, substeps: int = 10, blowup: float = 1e8):
    """RK4-integrate the truncated hierarchy from M0 (n, K) over n_steps saves.

    Returns (traj, diverged): traj (n_steps+1, n, K); rows after divergence are
    frozen at the last finite value and flagged.  The closure is evaluated at
    every RK4 stage (a genuine instantaneous closure, not a held constant).
    """
    M0 = np.atleast_2d(np.asarray(M0, dtype="float64"))
    n, K = M0.shape
    need_top = spec.c3 != 0.0
    if need_top and closure is None:
        raise ValueError("closure required for non-closed hierarchy")

    def rhs(M, t):
        top = closure(M, t) if need_top else None
        return hierarchy_rhs(M, t, spec, phase=phase, M_top=top)

    h = delta / substeps
    traj = np.empty((n_steps + 1, n, K))
    traj[0] = M0
    M = M0.copy()
    t = float(t0)
    alive = np.ones(n, dtype=bool)
    for s in range(1, n_steps + 1):
        for _ in range(substeps):
            k1 = rhs(M, t)
            k2 = rhs(M + 0.5 * h * k1, t + 0.5 * h)
            k3 = rhs(M + 0.5 * h * k2, t + 0.5 * h)
            k4 = rhs(M + h * k3, t + h)
            M_new = M + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            bad = ~np.isfinite(M_new).all(1) | (np.abs(M_new).max(1) > blowup)
            M_new[bad] = M[bad]                     # freeze diverged rows
            alive &= ~bad
            M = M_new
            t += h
        traj[s] = M
    return traj, ~alive


# --------------------------------------------- exact propagators (OU family)
def linear_moment_system(spec: SDESpec, K: int):
    """dm/dt = (L0 + sin(omega t + phase) L1) m + g0 + sin(...) g1 for c3 == 0."""
    assert spec.c3 == 0.0, "linear system requires no cubic drift"
    L0 = np.zeros((K, K))
    g0 = np.zeros(K)
    L1 = np.zeros((K, K))
    g1 = np.zeros(K)
    for k in range(1, K + 1):
        L0[k - 1, k - 1] = k * spec.c1
        if k >= 2:
            L0[k - 1, k - 2] += k * spec.c0
        else:
            g0[0] += spec.c0
        if k >= 3:
            L0[k - 1, k - 3] += 0.5 * k * (k - 1) * spec.sigma ** 2
        elif k == 2:
            g0[1] += spec.sigma ** 2
        if spec.famp != 0.0:
            if k >= 2:
                L1[k - 1, k - 2] += k * spec.famp
            else:
                g1[0] += spec.famp
    return L0, g0, L1, g1


class OUPropagator:
    """Exact Delta-step affine map for the closed OU hierarchy:
    m(t+Delta) = e^{L0 Delta} m(t) + L0^{-1}(e^{L0 Delta} - I) g0."""

    def __init__(self, spec: SDESpec, K: int, delta: float):
        L0, g0, _, _ = linear_moment_system(spec, K)
        self.A = expm(L0 * delta)
        self.b = np.linalg.solve(L0, (self.A - np.eye(K)) @ g0)

    def step(self, M):
        return np.atleast_2d(M) @ self.A.T + self.b


class ForcedOUPropagator:
    """Exact time-varying propagator, RK4 over the closed linear system."""

    def __init__(self, spec: SDESpec, K: int, delta: float, phase: float = 0.0,
                 substeps: int = 20):
        self.L0, self.g0, self.L1, self.g1 = linear_moment_system(spec, K)
        self.delta, self.phase, self.substeps = delta, phase, substeps
        self.omega = spec.omega

    def _deriv(self, M, t):
        s = np.sin(self.omega * t + self.phase)
        return (M @ self.L0.T + self.g0[None]) + s * (M @ self.L1.T + self.g1[None])

    def step(self, M, t0):
        """One Delta step from wall-clock t0 (scalar or per-row array)."""
        M = np.atleast_2d(M).astype("float64")
        t = np.broadcast_to(np.asarray(t0, dtype="float64"), (M.shape[0],)).copy()
        h = self.delta / self.substeps
        for _ in range(self.substeps):
            s1 = np.sin(self.omega * t + self.phase)[:, None]
            k1 = (M @ self.L0.T + self.g0[None]) + s1 * (M @ self.L1.T + self.g1[None])
            sh = np.sin(self.omega * (t + 0.5 * h) + self.phase)[:, None]
            k2 = ((M + 0.5 * h * k1) @ self.L0.T + self.g0[None]) + sh * ((M + 0.5 * h * k1) @ self.L1.T + self.g1[None])
            k3 = ((M + 0.5 * h * k2) @ self.L0.T + self.g0[None]) + sh * ((M + 0.5 * h * k2) @ self.L1.T + self.g1[None])
            se = np.sin(self.omega * (t + h) + self.phase)[:, None]
            k4 = ((M + h * k3) @ self.L0.T + self.g0[None]) + se * ((M + h * k3) @ self.L1.T + self.g1[None])
            M = M + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            t = t + h
        return M


# ------------------------------------------------- integral-form validation
def validate_hierarchy_integral(M_grid, times, spec: SDESpec, K: int,
                                phase: float = 0.0, t_max: float = None,
                                n_paths: int = None):
    """Integral form of the Ito identity: reconstruct m_k(t) as
    m_k(0) + int_0^t RHS_k(m(s), s) ds with the OBSERVED trajectory (through
    order K+2) plugged into the RHS, trapezoid rule on the save grid.

    Immune to the finite-difference noise problem near stationarity: MC noise
    in the RHS averages out under integration.  Returns per-order sup-norm
    error relative to the trajectory's range.

    Testability: a coordinate is only testable when its population dynamic
    range exceeds the MC noise floor of the estimator,
    sd(m_hat_k) = sqrt((m_{2k} - m_k^2)/n)   (Var of an empirical raw moment),
    computed from the observed higher orders where available.  Odd moments of
    symmetric systems are identically zero in population - their empirical
    range is a martingale random walk and the identity is 0 = 0 there."""
    times = np.asarray(times)
    sel = slice(None) if t_max is None else times <= t_max
    Msel, tsel = M_grid[sel], times[sel]
    top = Msel[:, K:K + 2] if spec.c3 != 0.0 else None
    rhs = hierarchy_rhs(Msel[:, :K], tsel, spec, phase=phase, M_top=top)
    dt = tsel[1] - tsel[0]
    integral = np.concatenate([np.zeros((1, K)),
                               np.cumsum(0.5 * (rhs[1:] + rhs[:-1]) * dt, axis=0)])
    recon = Msel[0, :K][None] + integral
    max_stored = M_grid.shape[1]
    out = []
    for k in range(K):
        rng_k = np.ptp(Msel[:, k]) + 1e-12
        if n_paths is not None and 2 * (k + 1) <= max_stored:
            var_level = (M_grid[sel][:, 2 * (k + 1) - 1] - Msel[:, k] ** 2) / n_paths
            noise = float(np.sqrt(np.maximum(var_level, 0.0).max()))
        else:
            inc = np.diff(Msel[:, k])
            noise = 1.4826 * np.median(np.abs(inc - np.median(inc))) / np.sqrt(2)
        testable = rng_k > 10 * max(noise, 1e-300)
        err = np.max(np.abs(recon[:, k] - Msel[:, k])) / rng_k
        out.append(dict(order=k + 1, sup_err_rel_range=float(err),
                        testable=bool(testable),
                        range=float(rng_k), noise_floor=float(noise)))
    return out, recon, Msel[:, :K], tsel


# ------------------------------------------------- finite-difference validation
def validate_hierarchy(M_grid, times, spec: SDESpec, K: int, phase: float = 0.0):
    """Central-difference dm_k/dt on an observed grid vs the Ito RHS.

    Uses the observed m_{K+1}, m_{K+2} columns as M_top, so this validates the
    *identity* (no closure involved).  Returns per-order relative RMS error and
    R^2 of RHS vs finite differences.  MC noise sets the error floor.
    """
    M = M_grid[:, :K]
    dt = times[1] - times[0]
    fd = (M[2:] - M[:-2]) / (2 * dt)                      # central difference
    mid = slice(1, -1)
    top = M_grid[mid, K:K + 2] if spec.c3 != 0.0 else None
    rhs = hierarchy_rhs(M[mid], np.asarray(times)[mid], spec, phase=phase, M_top=top)
    out = []
    for k in range(K):
        num = np.sqrt(np.mean((rhs[:, k] - fd[:, k]) ** 2))
        den = np.sqrt(np.mean(fd[:, k] ** 2)) + 1e-15
        ss_res = np.sum((rhs[:, k] - fd[:, k]) ** 2)
        ss_tot = np.sum((fd[:, k] - fd[:, k].mean()) ** 2) + 1e-15
        out.append(dict(order=k + 1, rel_rms=num / den, r2=1.0 - ss_res / ss_tot))
    return out
