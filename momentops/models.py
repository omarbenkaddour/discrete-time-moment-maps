"""Forecasting operators, folds, and the batched recursive rollout engine.

Model interface (mirrors the reference benchmark, extended to multiple
sequences and wall-clock time):

    fit(train_X, train_times=None)  train_X: list of (T, K) model-space arrays
    init_ctx(X, origins, times, phase) -> ctx     (per eval sequence)
    step(buf, ctx) -> (y, ctx)      buf: (n, L, K) history, most recent last
    L                                lag depth
    stability() -> dict

The rollout is one batched HMAX-step recursion per (model, sequence); states
are clipped at +/- CLIP_SD training SDs (reported as a saturation fraction),
identically for every model, so unstable operators saturate instead of
overflowing.  All models are fit one step ahead unless stated otherwise;
DirectRidge is the direct h-step family.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .hmm import GaussianHMM, SwitchingLinear
from .moments import REPRESENTATIONS

CLIP_SD = 20.0


# ------------------------------------------------------------------ scalers
class IdentityScaler:
    def fit(self, X):
        X = np.asarray(X, dtype="float64")
        self.mean_ = np.zeros(X.shape[1])
        self.scale_ = np.ones(X.shape[1])
        return self

    def transform(self, X):
        return np.asarray(X, dtype="float64").copy()

    def inverse_transform(self, X):
        return np.asarray(X, dtype="float64").copy()


def scaler_for(rep_name):
    """rooted/standardized are standardized; raw/central stay native
    (z-scoring raw moments hands full regressor weight to noise-dominated
    high orders - the reference measured skill -5..-10 on OU)."""
    return StandardScaler() if rep_name in ("rooted", "standardized") else IdentityScaler()


# -------------------------------------------------------------------- folds
@dataclass
class Fold:
    K: int
    rep_name: str
    horizons: tuple
    train_X: list          # model-space training sequences
    train_times: list
    eval_X: list           # model-space eval sequences (full, for buffers)
    eval_M: list           # aligned raw moments (targets)
    eval_times: list
    eval_ranges: list      # (lo, hi) inclusive target-index window per sequence
    phases: list           # forcing phase per eval sequence
    train_phases: list
    scaler: object = None
    clip_lo: np.ndarray = None
    clip_hi: np.ndarray = None
    name: str = ""

    @property
    def hmax(self):
        return max(self.horizons)

    def decode(self, X):
        """Model space -> raw moments."""
        return REPRESENTATIONS[self.rep_name].decode(self.scaler.inverse_transform(np.atleast_2d(X)))

    def encode_raw(self, M):
        return self.scaler.transform(REPRESENTATIONS[self.rep_name].encode(np.atleast_2d(M)))


def _finalize_fold(fold: Fold):
    Xtr = np.concatenate(fold.train_X, axis=0)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    fold.clip_lo, fold.clip_hi = mu - CLIP_SD * sd, mu + CLIP_SD * sd
    return fold


def single_series_fold(M_series, K, rep_name, fit_end, eval_lo, eval_hi,
                       horizons, delta=1.0, phase=0.0, name="",
                       standardize=None) -> Fold:
    """Chronological fold on one moment series (reference protocol).

    Fit on rows [0, fit_end]; evaluate forecasts whose targets fall in
    [eval_lo, eval_hi].  The scaler is fit on the fit rows only.
    standardize overrides the representation default (None); standardizing is
    an affine reparameterization, so for affine models it changes only the
    ridge penalty geometry, never the model class.
    """
    rep = REPRESENTATIONS[rep_name]
    V = rep.encode(np.asarray(M_series, dtype="float64")[:, :K])
    sc = (StandardScaler() if standardize else
          IdentityScaler() if standardize is False else
          scaler_for(rep_name)).fit(V[: fit_end + 1])
    X = sc.transform(V)
    times = np.arange(len(X)) * delta
    f = Fold(K=K, rep_name=rep_name, horizons=tuple(horizons),
             train_X=[X[: fit_end + 1]], train_times=[times[: fit_end + 1]],
             eval_X=[X], eval_M=[np.asarray(M_series, dtype="float64")[:, :K]],
             eval_times=[times], eval_ranges=[(int(eval_lo), int(eval_hi))],
             phases=[phase], train_phases=[phase], scaler=sc, name=name)
    return _finalize_fold(f)


def episode_fold(train_eps, eval_eps, K, rep_name, horizons, delta, name="") -> Fold:
    """Whole-episode holdout: fit on complete training episodes, evaluate every
    origin of the held-out episodes.  Scaler fit on training rows only."""
    rep = REPRESENTATIONS[rep_name]
    enc = [rep.encode(e.M[:, :K]) for e in train_eps]
    sc = scaler_for(rep_name).fit(np.concatenate(enc, axis=0))
    f = Fold(
        K=K, rep_name=rep_name, horizons=tuple(horizons),
        train_X=[sc.transform(v) for v in enc],
        train_times=[e.times for e in train_eps],
        eval_X=[sc.transform(rep.encode(e.M[:, :K])) for e in eval_eps],
        eval_M=[e.M[:, :K].copy() for e in eval_eps],
        eval_times=[e.times for e in eval_eps],
        eval_ranges=[(0, len(e.M) - 1) for e in eval_eps],
        phases=[e.phase for e in eval_eps],
        train_phases=[e.phase for e in train_eps],
        scaler=sc, name=name)
    return _finalize_fold(f)


def fraction_folds(n_rows, train_frac=0.6, n_folds=5):
    """Reference expanding-window CV folds inside the train block."""
    n_train = int(train_frac * n_rows)
    block = n_train // (n_folds + 1)
    folds = []
    for i in range(1, n_folds + 1):
        fit_end = block * i
        folds.append(dict(name=f"fold{i}", fit_end=fit_end,
                          val_start=fit_end + 1,
                          val_end=min(fit_end + block, n_train - 1)))
    return folds, n_train


# ---------------------------------------------------------------- lag pairs
def make_lag_pairs(seqs, L, times=None):
    """(F, Y[, T0]) with F = [x_t, x_{t-1}, ..., x_{t-L+1}] (most recent first),
    Y = x_{t+1}; pairs never cross sequence boundaries."""
    Fs, Ys, Ts = [], [], []
    for i, X in enumerate(seqs):
        T = len(X)
        if T <= L:
            continue
        idx = np.arange(L - 1, T - 1)
        F = np.concatenate([X[idx - j] for j in range(L)], axis=1)
        Fs.append(F)
        Ys.append(X[idx + 1])
        if times is not None:
            Ts.append(np.asarray(times[i])[idx])
    out = (np.concatenate(Fs), np.concatenate(Ys))
    if times is not None:
        out = out + (np.concatenate(Ts),)
    return out


# ------------------------------------------------------------------- models
def spectral_radius(A):
    A = np.asarray(A, dtype="float64")
    return np.inf if not np.isfinite(A).all() else float(np.max(np.abs(np.linalg.eigvals(A))))


def companion(blocks):
    p = len(blocks)
    K = blocks[0].shape[0]
    C = np.zeros((K * p, K * p))
    C[:K] = np.hstack(blocks)
    if p > 1:
        C[K:, :-K] = np.eye(K * (p - 1))
    return C


class Base:
    L = 1
    needs_times = False

    def fit(self, train_X, train_times=None):
        return self

    def init_ctx(self, X, origins, times=None, phase=0.0):
        return None

    def step(self, buf, ctx):
        raise NotImplementedError

    def stability(self):
        return dict(spectral_radius=np.nan)


class Persistence(Base):
    def step(self, buf, ctx):
        return buf[:, -1, :].copy(), ctx

    def stability(self):
        return dict(spectral_radius=1.0)


class MeanModel(Base):
    def fit(self, train_X, train_times=None):
        self.mu = np.concatenate(train_X).mean(0)
        return self

    def step(self, buf, ctx):
        return np.broadcast_to(self.mu, (buf.shape[0], buf.shape[2])).copy(), ctx

    def stability(self):
        return dict(spectral_radius=0.0)


class TrailingMean(Base):
    """Forecast each coordinate by its trailing-window mean.

    This is an explicit smooth naive baseline.  It has no fitted parameters;
    ``fit`` is retained only to satisfy the common model interface.
    """

    needs_times = False

    def __init__(self, window=22):
        self.window = int(window)
        if self.window < 1:
            raise ValueError("window must be positive")
        self.L = self.window

    def fit(self, train_X, train_times=None):
        return self

    def step(self, buf, ctx):
        w = min(self.window, buf.shape[1])
        return buf[:, -w:, :].mean(axis=1), ctx

    def stability(self):
        return dict(spectral_radius=1.0)


class ComponentAR(Base):
    def fit(self, train_X, train_times=None):
        X0, Y = make_lag_pairs(train_X, 1)
        xm, ym = X0.mean(0), Y.mean(0)
        v = ((X0 - xm) ** 2).sum(0)
        self.a = np.where(v > 0, ((X0 - xm) * (Y - ym)).sum(0) / np.where(v > 0, v, 1.0), 0.0)
        self.b = ym - self.a * xm
        return self

    def step(self, buf, ctx):
        return self.a * buf[:, -1, :] + self.b, ctx

    def stability(self):
        return dict(spectral_radius=float(np.max(np.abs(self.a))))


class RidgeOperator(Base):
    def __init__(self, alpha, increment=False):
        self.alpha, self.increment = float(alpha), bool(increment)

    def fit(self, train_X, train_times=None):
        X0, Y = make_lag_pairs(train_X, 1)
        tgt = (Y - X0) if self.increment else Y
        r = Ridge(alpha=self.alpha).fit(X0, tgt)
        self.A = r.coef_ + (np.eye(X0.shape[1]) if self.increment else 0.0)
        self.b = r.intercept_
        return self

    def step(self, buf, ctx):
        return buf[:, -1, :] @ self.A.T + self.b, ctx

    def stability(self):
        return dict(spectral_radius=spectral_radius(self.A))


class RidgeVAR(Base):
    def __init__(self, p, alpha, increment=False):
        self.L = self.p = int(p)
        self.alpha, self.increment = float(alpha), bool(increment)

    def fit(self, train_X, train_times=None):
        F, Y = make_lag_pairs(train_X, self.p)
        self.K = train_X[0].shape[1]
        X_cur = F[:, : self.K]
        tgt = (Y - X_cur) if self.increment else Y
        r = Ridge(alpha=self.alpha).fit(F, tgt)
        self.A, self.b = r.coef_.copy(), r.intercept_
        if self.increment:
            self.A[:, : self.K] += np.eye(self.K)
        return self

    def step(self, buf, ctx):
        F = buf[:, ::-1, :].reshape(buf.shape[0], -1)
        return F @ self.A.T + self.b, ctx

    def stability(self):
        blocks = [self.A[:, j * self.K:(j + 1) * self.K] for j in range(self.p)]
        return dict(spectral_radius=spectral_radius(companion(blocks)))




class PolyRidge(Base):
    """Flexible memoryless nonlinear operator: degree-d polynomial features."""

    def __init__(self, alpha, degree=2):
        self.alpha, self.degree = float(alpha), int(degree)

    def fit(self, train_X, train_times=None):
        X0, Y = make_lag_pairs(train_X, 1)
        self.poly = PolynomialFeatures(self.degree, include_bias=False)
        F = self.poly.fit_transform(X0)
        self.fsc = StandardScaler().fit(F)
        self.reg = Ridge(alpha=self.alpha).fit(self.fsc.transform(F), Y)
        self.n_params = self.reg.coef_.size + self.reg.intercept_.size
        return self

    def step(self, buf, ctx):
        F = self.fsc.transform(self.poly.transform(buf[:, -1, :]))
        return self.reg.predict(F), ctx


class NVAR(Base):
    """PolyRidge on a delay vector: linear and unique quadratic monomials."""
    def __init__(self, p, alpha):
        self.L, self.alpha = int(p), float(alpha)
    def fit(self, train_X, train_times=None):
        F, Y = make_lag_pairs(train_X, self.L)
        self.poly = PolynomialFeatures(2, include_bias=False)
        Z = self.poly.fit_transform(F)
        self.fsc = StandardScaler().fit(Z)
        self.reg = Ridge(alpha=self.alpha).fit(self.fsc.transform(Z), Y)
        self.n_params = self.reg.coef_.size + self.reg.intercept_.size
        return self
    def step(self, buf, ctx):
        F = buf[:, ::-1, :].reshape(len(buf), -1)
        return self.reg.predict(self.fsc.transform(self.poly.transform(F))), ctx

class CommonHistory(Base):
    """Use existing clipped rollout, starting all models at origin index >=4."""
    L = 5
    def __init__(self, model): self.model = model
    def init_ctx(self, X, origins, times=None, phase=0.0):
        return self.model.init_ctx(X, origins, times=times, phase=phase)
    def step(self, buf, ctx):
        return self.model.step(buf[:, -self.model.L:, :], ctx)


class MLPModel(Base):
    """Small MLP as a second flexible memoryless nonlinear control."""

    def __init__(self, hidden=(64, 64), seed=0, max_iter=400, alpha=1e-4):
        self.hidden, self.seed, self.max_iter, self.alpha = hidden, seed, max_iter, alpha

    def fit(self, train_X, train_times=None):
        from sklearn.neural_network import MLPRegressor
        X0, Y = make_lag_pairs(train_X, 1)
        self.reg = MLPRegressor(hidden_layer_sizes=self.hidden, alpha=self.alpha,
                                random_state=self.seed, max_iter=self.max_iter,
                                early_stopping=True, n_iter_no_change=20).fit(X0, Y)
        return self

    def step(self, buf, ctx):
        return self.reg.predict(buf[:, -1, :]), ctx


class StaticMoE(Base):
    """Static mixture of experts: memoryless state-dependent operator.

    Gate = Gaussian mixture responsibilities of the CURRENT state (no
    persistence, no history); experts = responsibility-weighted ridge maps.
    The factorial-design cell 'state dependence without memory'."""

    def __init__(self, R, alpha, seed=0):
        self.R, self.alpha, self.seed = int(R), float(alpha), int(seed)

    def fit(self, train_X, train_times=None):
        X0, Y = make_lag_pairs(train_X, 1)
        K = X0.shape[1]
        self.gmm = GaussianMixture(self.R, covariance_type="full", n_init=5,
                                   random_state=self.seed, reg_covar=1e-6).fit(X0)
        W = self.gmm.predict_proba(X0)
        glob = Ridge(alpha=self.alpha).fit(X0, Y)
        min_n = max(25, 5 * K)
        A, b = [], []
        for r in range(self.R):
            w = W[:, r]
            n_eff = w.sum() ** 2 / max((w ** 2).sum(), 1e-12)
            if n_eff < min_n:
                A.append(glob.coef_); b.append(glob.intercept_)
            else:
                reg = Ridge(alpha=self.alpha).fit(X0, Y, sample_weight=w)
                A.append(reg.coef_); b.append(reg.intercept_)
        self.A, self.b = np.stack(A), np.stack(b)
        self.occupancy_ = W.mean(0)
        return self

    def step(self, buf, ctx):
        x = buf[:, -1, :]
        W = self.gmm.predict_proba(x)
        pred = np.einsum("rij,nj->nri", self.A, x) + self.b[None]
        return np.einsum("nr,nri->ni", W, pred), ctx

    def stability(self):
        rho = [spectral_radius(a) for a in self.A]
        return dict(spectral_radius=float(np.max(rho)), regime_radii=rho)


class KMeansSwitch(Base):
    """Hard-gated switching operator (reference kmeans_full semantics)."""

    def __init__(self, R, alpha, seed=0, increment=False):
        self.R, self.alpha, self.seed = int(R), float(alpha), int(seed)
        self.increment = bool(increment)

    def fit(self, train_X, train_times=None):
        X0, Y = make_lag_pairs(train_X, 1)
        K = X0.shape[1]
        if self.increment:
            Y = Y - X0
        self.km = KMeans(self.R, n_init=10, random_state=self.seed).fit(X0)
        lab = self.km.labels_
        glob = Ridge(alpha=self.alpha).fit(X0, Y)
        min_n = max(25, 5 * K)
        A, b = [], []
        for r in range(self.R):
            i = np.flatnonzero(lab == r)
            if len(i) < min_n:
                A.append(glob.coef_); b.append(glob.intercept_)
            else:
                reg = Ridge(alpha=self.alpha).fit(X0[i], Y[i])
                A.append(reg.coef_); b.append(reg.intercept_)
        self.A, self.b = np.stack(A), np.stack(b)
        if self.increment:
            self.A = self.A + np.eye(K)[None]
        self.occupancy_ = np.bincount(lab, minlength=self.R) / len(lab)
        return self

    def step(self, buf, ctx):
        x = buf[:, -1, :]
        r = self.km.predict(x.astype("float64"))
        pred = np.einsum("rij,nj->nri", self.A, x) + self.b[None]
        return pred[np.arange(len(x)), r], ctx

    def stability(self):
        rho = [spectral_radius(a) for a in self.A]
        return dict(spectral_radius=float(np.max(rho)), regime_radii=rho)


class HMMSwitchModel(Base):
    """Persistent-latent-regime switching AR with naive or exact rollout."""

    def __init__(self, R, alpha, seed=0, rollout="exact", fit_weights="smoothed",
                 dynamics_index="zt", n_restarts=5, increment=False):
        self.R, self.alpha, self.seed = int(R), float(alpha), int(seed)
        self.rollout_mode, self.fit_weights = rollout, fit_weights
        self.dynamics_index, self.n_restarts = dynamics_index, int(n_restarts)
        self.increment = bool(increment)

    def fit(self, train_X, train_times=None, hmm=None):
        self.hmm = hmm if hmm is not None else GaussianHMM(
            self.R, seed=self.seed, n_restarts=self.n_restarts).fit(train_X)
        self.sw = SwitchingLinear(self.hmm, alpha=self.alpha,
                                  fit_weights=self.fit_weights,
                                  dynamics_index=self.dynamics_index,
                                  rollout=self.rollout_mode,
                                  increment=self.increment).fit(train_X)
        return self

    def init_ctx(self, X, origins, times=None, phase=0.0):
        alpha = self.hmm.filter(X[: origins.max() + 1])
        return self.sw.init_state(alpha[origins], X[origins])

    def step(self, buf, ctx):
        return self.sw.step(buf[:, -1, :], ctx)

    def stability(self):
        rho = self.sw.spectral_radii()
        return dict(spectral_radius=float(np.max(rho)), regime_radii=rho,
                    occupancy=self.sw.occupancy_.round(4).tolist())


class OracleModel(Base):
    """Exact propagator (OU: affine; ForcedOU: time-varying RK4) applied to the
    decoded raw state.  Learnability ceiling, excluded from selection."""
    needs_times = True

    def __init__(self, fold: Fold, spec, delta):
        from .hierarchy import OUPropagator, ForcedOUPropagator
        self.fold, self.delta = fold, float(delta)
        self.time_varying = spec.famp != 0.0
        if self.time_varying:
            self.prop = ForcedOUPropagator(spec, fold.K, self.delta)
        else:
            self.prop = OUPropagator(spec, fold.K, self.delta)

    def init_ctx(self, X, origins, times=None, phase=0.0):
        if not self.time_varying:
            return None
        self.prop.phase = phase
        return np.asarray(times)[origins].astype("float64")

    def step(self, buf, ctx):
        M = self.fold.decode(buf[:, -1, :])
        if self.time_varying:
            M2 = self.prop.step(M, ctx)
            return self.fold.encode_raw(M2), ctx + self.delta
        return self.fold.encode_raw(self.prop.step(M)), ctx

    def stability(self):
        A = getattr(self.prop, "A", None)
        return dict(spectral_radius=spectral_radius(A) if A is not None else np.nan)


class PhaseRidge(Base):
    """Global affine operator + oracle clock features sin/cos(omega t + phase).

    The exogenous phase evolves deterministically during rollout, so this is
    the 'oracle phase baseline': it tells us how much of the memory gain on
    ForcedOU is pure clock recovery."""
    needs_times = True

    def __init__(self, alpha, omega):
        self.alpha, self.omega = float(alpha), float(omega)

    def _phase_feat(self, t, phase):
        a = self.omega * t + phase
        return np.column_stack([np.sin(a), np.cos(a)])

    def fit(self, train_X, train_times=None, train_phases=None):
        Fs, Ys = [], []
        phases = train_phases if train_phases is not None else [0.0] * len(train_X)
        for X, tt, ph in zip(train_X, train_times, phases):
            F = np.concatenate([X[:-1], self._phase_feat(np.asarray(tt)[:-1], ph)], axis=1)
            Fs.append(F)
            Ys.append(X[1:])
        r = Ridge(alpha=self.alpha).fit(np.concatenate(Fs), np.concatenate(Ys))
        self.A, self.b = r.coef_, r.intercept_
        return self

    def init_ctx(self, X, origins, times=None, phase=0.0):
        return dict(t=np.asarray(times)[origins].astype("float64"), phase=phase,
                    delta=np.asarray(times)[1] - np.asarray(times)[0])

    def step(self, buf, ctx):
        F = np.concatenate([buf[:, -1, :], self._phase_feat(ctx["t"], ctx["phase"])], axis=1)
        y = F @ self.A.T + self.b
        ctx = dict(t=ctx["t"] + ctx["delta"], phase=ctx["phase"], delta=ctx["delta"])
        return y, ctx

    def stability(self):
        K = self.A.shape[0]
        return dict(spectral_radius=spectral_radius(self.A[:, :K]))


class ClosureModel(Base):
    """Moment-ODE integration with an instantaneous closure (zero / Gaussian /
    learned).  The state is decoded to raw moments, the truncated hierarchy is
    RK4-integrated over one save interval, and the result re-encoded.

    Only defined for the autonomous systems (Cubic, DW): those are exactly the
    ones whose hierarchy is not closed. OU/ForcedOU use exact propagators."""

    def __init__(self, fold: Fold, spec, delta, closure, substeps=10):
        assert spec.famp == 0.0, "closure models are for the autonomous systems"
        self.fold, self.spec, self.delta = fold, spec, float(delta)
        self.closure, self.substeps = closure, int(substeps)

    def step(self, buf, ctx):
        from .hierarchy import integrate_hierarchy
        M = self.fold.decode(buf[:, -1, :])
        traj, _ = integrate_hierarchy(M, 0.0, 1, self.delta, self.spec,
                                      closure=self.closure, substeps=self.substeps)
        return self.fold.encode_raw(traj[1]), ctx


class DirectRidge:
    """Direct h-step forecaster: fits x_{t+h} ~ ridge(x_t) separately per h.
    Not part of the recursive rollout; evaluated through direct_forecast()."""

    def __init__(self, alpha, horizons):
        self.alpha, self.horizons = float(alpha), tuple(horizons)

    def fit(self, train_X, train_times=None):
        self.reg = {}
        for h in self.horizons:
            Fs, Ys = [], []
            for X in train_X:
                if len(X) <= h:
                    continue
                Fs.append(X[:-h])
                Ys.append(X[h:])
            self.reg[h] = Ridge(alpha=self.alpha).fit(np.concatenate(Fs), np.concatenate(Ys))
        return self

    def predict(self, X_origin, h):
        return self.reg[h].predict(np.atleast_2d(X_origin))


# ------------------------------------------------------------------ rollout
def origins_for(fold: Fold, s: int, L: int = 1):
    lo, hi = fold.eval_ranges[s]
    start = max(L - 1, lo - fold.hmax)
    return np.arange(start, hi)


def rollout(model, fold: Fold, s: int):
    """Batched recursive rollout of one eval sequence.  Returns
    (origins, out, sat_frac) with out[h] the h-step model-space forecast."""
    X = fold.eval_X[s]
    L = model.L
    origins = origins_for(fold, s, L)
    origins = origins[origins >= L - 1]
    if len(origins) == 0:
        return origins, np.empty((fold.hmax + 1, 0, fold.K)), 0.0
    buf = np.stack([X[origins - (L - 1) + j] for j in range(L)], axis=1)
    ctx = model.init_ctx(X, origins, times=fold.eval_times[s], phase=fold.phases[s])
    out = np.empty((fold.hmax + 1, len(origins), fold.K))
    out[0] = buf[:, -1, :]
    n_sat = 0
    lo, hi = fold.clip_lo, fold.clip_hi
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for h in range(1, fold.hmax + 1):
            y, ctx = model.step(buf, ctx)
            finite = np.isfinite(y)
            n_sat += int((~finite).sum()) + int((finite & ((y < lo) | (y > hi))).sum())
            y = np.where(np.isposinf(y), hi, y)
            y = np.where(np.isneginf(y), lo, y)
            y = np.nan_to_num(y, nan=0.0)
            y = np.clip(y, lo, hi)
            out[h] = y
            buf = np.concatenate([buf[:, 1:], y[:, None]], axis=1) if L > 1 else y[:, None]
    return origins, out, n_sat / (fold.hmax * max(1, len(origins)) * fold.K)


def pairs(fold: Fold, s: int, origins, h: int):
    """(rows into origins, target indices) whose targets are inside eval range."""
    lo, hi = fold.eval_ranges[s]
    t = origins + h
    m = (t >= lo) & (t <= hi)
    return np.flatnonzero(m), t[m]
