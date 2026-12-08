"""Gaussian HMM (EM) and switching-linear forecasting with an EXACT rollout.

Every element the review asked to have specified is fixed here:

Emission model    z_t in {1..R} Markov(P), x_t | z_t = r ~ N(mu_r, diag(v_r))
                  (diagonal covariance, floor `min_covar`), on the model-space
                  (standardized) state used for gating.
Initialization    k-means++ (n_init=10) for means; within-cluster variances;
                  uniform start distribution; sticky transition init
                  0.90 I + 0.10/R.
Restarts          `n_restarts` independent EM runs (different seeds); the run
                  with the best final total log-likelihood is kept.
Convergence       |delta loglik| / n_obs < tol (default 1e-5) or max_iter.
Posterior labels  local operators are fit with per-transition weights from the
                  SMOOTHED posterior gamma_t(r) = p(z_t = r | x_{1:T}) by
                  default (`fit_weights='smoothed'`); `'filtered'` reproduces
                  the reference implementation p(z_t = r | x_{1:t}).
Dynamics index    `dynamics_index='zt'`: x_{t+1} = A_{z_t} x_t + b_{z_t} + e
                  (the regime at the origin of the transition drives it; this
                  is what weighting transition (t -> t+1) by the posterior of
                  z_t estimates).  'zt1' indexes by the destination regime.

Rollout (the material issue). Let w_h(r) = P(z_{t+h} = r | F_t) and
eta_h(r) = E[x_{t+h} 1{z_{t+h} = r} | F_t].  With zt-indexed dynamics,

    eta_{h+1}(r') = sum_r P[r, r'] (A_r eta_h(r) + b_r w_h(r)),
    w_{h+1}(r')   = sum_r P[r, r'] w_h(r),
    E[x_{t+h} | F_t] = sum_r eta_h(r).

This is the exact multi-step conditional mean under the fitted switching
model, because x_{t+h} and z_{t+h} are correlated after one step and the
recursion carries the joint quantity eta.  The reference ("naive") rollout
propagates only the marginal w_h and applies the single mixed operator
sum_r w_h(r) A_r to the mixed mean recursively, which is exact only when all
A_r coincide.  Both are implemented; exp07 quantifies the gap and validates
the exact recursion against brute-force Monte Carlo on a known model.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge

_LOG2PI = np.log(2.0 * np.pi)


class GaussianHMM:
    def __init__(self, R, n_iter=300, tol=1e-5, min_covar=1e-4,
                 n_restarts=5, seed=0, sticky_init=0.9):
        self.R, self.n_iter, self.tol = int(R), int(n_iter), float(tol)
        self.min_covar, self.n_restarts = float(min_covar), int(n_restarts)
        self.seed, self.sticky_init = int(seed), float(sticky_init)

    # ---------------------------------------------------------------- internals
    def _log_emission(self, X):
        d = X.shape[1]
        diff2 = (X[:, None, :] - self.means_[None]) ** 2 / self.vars_[None]
        return -0.5 * (diff2.sum(-1) + np.log(self.vars_).sum(-1)[None] + d * _LOG2PI)

    @staticmethod
    def _forward_backward(loge, startp, P):
        """Scaled forward-backward. Returns gamma, xi_sum, loglik, alpha_hat."""
        T, R = loge.shape
        e = np.exp(loge - loge.max(1, keepdims=True))
        alpha = np.empty((T, R))
        c = np.empty(T)                      # log normalizers
        a = startp * e[0]
        s = a.sum()
        alpha[0] = a / s
        c[0] = np.log(s) + loge[0].max()
        for t in range(1, T):
            a = (alpha[t - 1] @ P) * e[t]
            s = a.sum()
            if not np.isfinite(s) or s <= 0:
                a = np.full(R, 1.0 / R); s = 1.0
            alpha[t] = a / s
            c[t] = np.log(s) + loge[t].max()
        beta = np.empty((T, R))
        beta[-1] = 1.0
        xi_sum = np.zeros((R, R))
        for t in range(T - 2, -1, -1):
            m = e[t + 1] * beta[t + 1]
            beta[t] = P @ m
            z = beta[t].sum()
            if z > 0:
                beta[t] /= z
        gamma = alpha * beta
        gamma /= np.maximum(gamma.sum(1, keepdims=True), 1e-300)
        for t in range(T - 1):
            x = (alpha[t][:, None] * P) * (e[t + 1] * beta[t + 1])[None, :]
            z = x.sum()
            if z > 0:
                xi_sum += x / z
        return gamma, xi_sum, float(c.sum()), alpha

    def _init_params(self, Xc, rng):
        km = KMeans(self.R, n_init=10, random_state=int(rng.integers(2**31 - 1))).fit(Xc)
        self.means_ = km.cluster_centers_.copy()
        v = np.empty_like(self.means_)
        for r in range(self.R):
            pts = Xc[km.labels_ == r]
            v[r] = pts.var(0) if len(pts) > 1 else Xc.var(0)
        self.vars_ = np.maximum(v, self.min_covar)
        self.startprob_ = np.full(self.R, 1.0 / self.R)
        self.transmat_ = (self.sticky_init * np.eye(self.R)
                          + (1 - self.sticky_init) / self.R * np.ones((self.R, self.R)))
        self.transmat_ /= self.transmat_.sum(1, keepdims=True)

    def _em(self, seqs, rng):
        Xc = np.concatenate(seqs, axis=0)
        n_obs = len(Xc)
        self._init_params(Xc, rng)
        prev = -np.inf
        for it in range(self.n_iter):
            g_all, xi_tot, ll = [], np.zeros((self.R, self.R)), 0.0
            start_acc = np.zeros(self.R)
            for X in seqs:
                gamma, xi, l, _ = self._forward_backward(
                    self._log_emission(X), self.startprob_, self.transmat_)
                g_all.append(gamma)
                xi_tot += xi
                start_acc += gamma[0]
                ll += l
            G = np.concatenate(g_all, axis=0)
            w = G.sum(0)
            self.startprob_ = start_acc / start_acc.sum()
            rows = xi_tot.sum(1, keepdims=True)
            self.transmat_ = np.where(rows > 0, xi_tot / np.maximum(rows, 1e-300),
                                      1.0 / self.R)
            self.means_ = (G.T @ Xc) / np.maximum(w[:, None], 1e-300)
            v = (G.T @ (Xc ** 2)) / np.maximum(w[:, None], 1e-300) - self.means_ ** 2
            self.vars_ = np.maximum(v, self.min_covar)
            if abs(ll - prev) / n_obs < self.tol:
                prev = ll
                break
            prev = ll
        return prev, it + 1

    # ------------------------------------------------------------------- api
    def fit(self, seqs):
        """seqs: list of (T, D) arrays (or a single array)."""
        if isinstance(seqs, np.ndarray):
            seqs = [seqs]
        seqs = [np.atleast_2d(np.asarray(s, dtype="float64")) for s in seqs]
        best = None
        self.restart_lls_ = []
        for r in range(self.n_restarts):
            rng = np.random.default_rng(self.seed + 1009 * r)
            try:
                ll, n_it = self._em(seqs, rng)
            except Exception:
                continue
            self.restart_lls_.append(ll)
            if np.isfinite(ll) and (best is None or ll > best[0]):
                best = (ll, self.startprob_.copy(), self.transmat_.copy(),
                        self.means_.copy(), self.vars_.copy(), n_it)
        if best is None:
            raise RuntimeError(f"HMM EM failed for R={self.R}")
        (self.loglik_, self.startprob_, self.transmat_,
         self.means_, self.vars_, self.n_iter_used_) = best
        return self

    def filter(self, X):
        """Causal filtered probabilities p(z_t | x_{1:t})."""
        _, _, _, alpha = self._forward_backward(
            self._log_emission(np.atleast_2d(X)), self.startprob_, self.transmat_)
        return alpha

    def smooth(self, X):
        gamma, _, _, _ = self._forward_backward(
            self._log_emission(np.atleast_2d(X)), self.startprob_, self.transmat_)
        return gamma

    def loglik(self, X):
        _, _, ll, _ = self._forward_backward(
            self._log_emission(np.atleast_2d(X)), self.startprob_, self.transmat_)
        return ll


# ------------------------------------------------------- switching dynamics
class SwitchingLinear:
    """Per-regime affine operators on top of a fitted GaussianHMM gate.

    fit_weights   'smoothed' (default) or 'filtered' posterior of the indexing
                  regime for each transition.
    dynamics_index 'zt' (default): transition t->t+1 weighted by posterior of
                  z_t;  'zt1': weighted by posterior of z_{t+1}.
    rollout       'exact' (default) or 'naive' (reference behavior).
    """

    def __init__(self, hmm: GaussianHMM, alpha=1.0, fit_weights="smoothed",
                 dynamics_index="zt", rollout="exact", min_n_factor=5.0,
                 increment=False):
        assert fit_weights in ("smoothed", "filtered")
        assert dynamics_index in ("zt", "zt1")
        assert rollout in ("exact", "naive")
        self.hmm, self.alpha = hmm, float(alpha)
        self.fit_weights, self.dynamics_index = fit_weights, dynamics_index
        self.rollout_mode = rollout
        self.min_n_factor = min_n_factor
        self.increment = bool(increment)

    def fit(self, seqs, gate_seqs=None):
        """seqs: list of (T, K) model-space sequences. gate_seqs: what the HMM
        sees (defaults to seqs; lets the gate run on a subset of coordinates)."""
        if isinstance(seqs, np.ndarray):
            seqs = [seqs]
        gate_seqs = gate_seqs if gate_seqs is not None else seqs
        R = self.hmm.R
        K = seqs[0].shape[1]
        X0 = np.concatenate([s[:-1] for s in seqs], axis=0)
        Y = np.concatenate([s[1:] for s in seqs], axis=0)
        if self.increment:
            Y = Y - X0
        W = []
        for gs in gate_seqs:
            post = self.hmm.smooth(gs) if self.fit_weights == "smoothed" else self.hmm.filter(gs)
            W.append(post[:-1] if self.dynamics_index == "zt" else post[1:])
        W = np.concatenate(W, axis=0)
        glob = Ridge(alpha=self.alpha).fit(X0, Y)
        min_n = max(25, self.min_n_factor * K)
        A, b, used_global = [], [], []
        for r in range(R):
            w = W[:, r]
            n_eff = w.sum() ** 2 / max((w ** 2).sum(), 1e-12)
            if n_eff < min_n:
                A.append(glob.coef_); b.append(glob.intercept_); used_global.append(True)
            else:
                reg = Ridge(alpha=self.alpha).fit(X0, Y, sample_weight=w)
                A.append(reg.coef_); b.append(reg.intercept_); used_global.append(False)
        self.A = np.stack(A)
        self.b = np.stack(b)
        if self.increment:
            self.A = self.A + np.eye(K)[None]
        self.occupancy_ = W.mean(0)
        self.used_global_ = used_global
        return self

    # --- rollout state ------------------------------------------------------
    def init_state(self, w0, x0):
        """w0 (n, R) filtered probs at origin; x0 (n, K) origin state."""
        if self.rollout_mode == "naive":
            return dict(w=w0.copy())
        eta = w0[:, :, None] * x0[:, None, :]           # (n, R, K)
        return dict(w=w0.copy(), eta=eta)

    def step(self, x, state):
        """One-step-ahead conditional mean and updated rollout state."""
        P = self.hmm.transmat_
        w = state["w"]
        if self.rollout_mode == "naive":
            if self.dynamics_index == "zt":
                pred = np.einsum("rij,nj->nri", self.A, x) + self.b[None]
                y = np.einsum("nr,nri->ni", w, pred)
                state = dict(w=w @ P)
            else:
                w1 = w @ P
                pred = np.einsum("rij,nj->nri", self.A, x) + self.b[None]
                y = np.einsum("nr,nri->ni", w1, pred)
                state = dict(w=w1)
            return y, state
        eta = state["eta"]                               # (n, R, K)
        if self.dynamics_index == "zt":
            Aeta = np.einsum("rij,nrj->nri", self.A, eta)        # A_r eta_r
            contrib = Aeta + w[:, :, None] * self.b[None]        # + b_r w_r
            eta_new = np.einsum("rs,nri->nsi", P, contrib)
            w_new = w @ P
        else:
            u = np.einsum("rs,nri->nsi", P, eta)
            v = w @ P
            eta_new = np.einsum("sij,nsj->nsi", self.A, u) + v[:, :, None] * self.b[None]
            w_new = v
        y = eta_new.sum(1)
        return y, dict(w=w_new, eta=eta_new)

    def spectral_radii(self):
        return [float(np.max(np.abs(np.linalg.eigvals(a)))) for a in self.A]


# --------------------------------------------- ground-truth MC validation
def mc_conditional_mean(A, b, P, w0, x0, horizons, n_mc, noise_sd, rng,
                        dynamics_index="zt"):
    """Brute-force E[x_{t+h} | F_t] for a KNOWN switching model by simulation.

    z_t ~ w0, then z evolves by P; x evolves with the regime indexed as
    specified plus N(0, noise_sd^2) noise. Used to validate the exact rollout.
    """
    A, b, P = np.asarray(A), np.asarray(b), np.asarray(P)
    R, K = b.shape
    hmax = max(horizons)
    out = {h: np.zeros(K) for h in horizons}
    z = rng.choice(R, size=n_mc, p=w0)
    x = np.tile(np.asarray(x0, dtype="float64"), (n_mc, 1))
    cP = np.cumsum(P, axis=1)
    for h in range(1, hmax + 1):
        u = rng.random(n_mc)
        z_next = (u[:, None] > cP[z]).sum(1)             # vectorized categorical
        drive = z if dynamics_index == "zt" else z_next
        x = (np.einsum("nij,nj->ni", A[drive], x)
             + b[drive] + noise_sd * rng.normal(size=x.shape))
        z = z_next
        if h in out:
            out[h] = x.mean(0)
    return out
