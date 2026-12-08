"""SDE registry and vectorized Euler-Maruyama simulation.

All four systems are scalar diffusions  dX = b(X,t) dt + sigma dW  with
polynomial-plus-sinusoid drift

    b(x, t) = c0 + famp * sin(omega * t + phase) + c1 * x + c3 * x^3.

System        drift                              sigma   closed hierarchy?
OU            -x                                 0.30    yes (lower-triangular)
ForcedOU      sin(2 pi t / 5) - x                0.30    yes, time-varying
Cubic         -x^3                               0.50    no  (couples to m_{k+2})
DW            x - x^3                            0.25    no  (couples to m_{k+2})

Parameters and integration conventions replicate stefan_v2/generate_synthetic_data.py
(the data behind the paper): Euler-Maruyama at dt, drift evaluated at the
pre-step time, moments saved every `save_every` steps with row 0 at t = 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

MAX_ORDER = 10


@dataclass(frozen=True)
class SDESpec:
    name: str
    sigma: float
    c0: float = 0.0
    c1: float = 0.0
    c3: float = 0.0
    famp: float = 0.0            # amplitude of sinusoidal drift term
    period: float = np.inf       # forcing period (physical time)
    dt: float = 0.005
    save_every: int = 10
    theta: float = 1.0           # kept for oracle bookkeeping (OU family)

    @property
    def omega(self) -> float:
        return 2.0 * np.pi / self.period if np.isfinite(self.period) else 0.0

    @property
    def delta(self) -> float:
        return self.dt * self.save_every

    def drift(self, x, t, phase=0.0):
        out = self.c0 + self.c1 * x + self.c3 * x ** 3
        if self.famp != 0.0:
            out = out + self.famp * np.sin(self.omega * t + phase)
        return out


SYSTEMS = {
    "OU": SDESpec("OU", sigma=0.3, c1=-1.0),
    "ForcedOU": SDESpec("ForcedOU", sigma=0.3, c1=-1.0, famp=1.0, period=5.0),
    "Cubic": SDESpec("Cubic", sigma=0.5, c3=-1.0),
    "DW": SDESpec("DW", sigma=0.25, c1=1.0, c3=-1.0, dt=0.01),
}


# ------------------------------------------------------------- initial laws
@dataclass(frozen=True)
class InitialLaw:
    """Finite Gaussian mixture, or Rademacher (+/-1 with prob 1/2)."""
    kind: str = "gaussian"                 # gaussian | mixture | rademacher
    mus: tuple = (0.0,)
    sigmas: tuple = (1.0,)
    weights: tuple = (1.0,)

    def sample(self, n, rng):
        if self.kind == "rademacher":
            return rng.choice([-1.0, 1.0], size=n)
        comp = rng.choice(len(self.weights), size=n, p=np.asarray(self.weights))
        mus = np.asarray(self.mus)[comp]
        sds = np.asarray(self.sigmas)[comp]
        return rng.normal(mus, sds)

    def raw_moments(self, K):
        from .moments import mixture_raw_moments
        if self.kind == "rademacher":
            return np.array([0.0 if k % 2 else 1.0 for k in range(1, K + 1)])
        return mixture_raw_moments(self.weights, self.mus, self.sigmas, K)


def gaussian_law(mu, sd):
    return InitialLaw("gaussian", (float(mu),), (float(sd),), (1.0,))


# --------------------------------------------------------------- simulation
def simulate_moments(spec: SDESpec, law: InitialLaw, T: float, n_paths: int,
                     rng: np.random.Generator, phase: float = 0.0,
                     k_max: int = MAX_ORDER, subensembles=None):
    """Simulate n_paths and record raw moments m_1..m_{k_max} on the save grid.

    subensembles: optional increasing tuple of prefix sizes; moments are also
    recorded on each nested prefix of the path array (used for ensemble-size
    learning curves). Paths are exchangeable, so prefixes are valid subsamples.

    Returns dict with 'times' (n_save+1,), 'M' (n_save+1, k_max) for the full
    ensemble, and 'M_sub' mapping N -> array for each requested prefix size.
    """
    n_steps = int(round(T / spec.dt))
    x = law.sample(n_paths, rng)
    sq = np.sqrt(spec.dt)
    subs = tuple(int(N) for N in (subensembles or ()) if N < n_paths)

    def _record(x):
        row = np.empty(k_max)
        sub_rows = {N: np.empty(k_max) for N in subs}
        p = np.ones_like(x)
        for k in range(1, k_max + 1):
            p = p * x
            cs_needed = bool(subs)
            row[k - 1] = p.mean()
            if cs_needed:
                cs = np.cumsum(p)
                for N in subs:
                    sub_rows[N][k - 1] = cs[N - 1] / N
        return row, sub_rows

    rows, sub_acc = [], {N: [] for N in subs}
    r0, s0 = _record(x)
    rows.append(r0)
    for N in subs:
        sub_acc[N].append(s0[N])

    for i in range(1, n_steps + 1):
        t = (i - 1) * spec.dt
        x = x + spec.drift(x, t, phase) * spec.dt + spec.sigma * sq * rng.normal(size=n_paths)
        if i % spec.save_every == 0:
            r, s = _record(x)
            rows.append(r)
            for N in subs:
                sub_acc[N].append(s[N])

    M = np.asarray(rows)
    if not np.isfinite(M).all():
        raise FloatingPointError(f"{spec.name}: non-finite moments (EM instability)")
    times = np.arange(M.shape[0]) * spec.delta
    return dict(times=times, M=M,
                M_sub={N: np.asarray(v) for N, v in sub_acc.items()},
                phase=phase, n_paths=n_paths)


def simulate_reference_series(spec: SDESpec, mean: float, sd: float, T: float,
                              n_paths: int, rng: np.random.Generator,
                              k_max: int = MAX_ORDER) -> np.ndarray:
    """Exactly reproduce the original single-series generator's RNG sequence.

    This intentionally initializes with one direct ``rng.normal`` call instead
    of :class:`InitialLaw.sample`, whose component-choice draw is appropriate
    for episodes but would shift the historical single-series random stream.
    """
    n_steps = int(round(T / spec.dt))
    x = rng.normal(mean, sd, size=n_paths)
    rows = [[np.mean(x ** k) for k in range(1, k_max + 1)]]
    sqrt_dt = np.sqrt(spec.dt)
    for i in range(1, n_steps + 1):
        t = (i - 1) * spec.dt
        # Preserve the historical generator's operation ordering. Parallel or
        # platform-specific floating reductions may still differ in the last
        # few bits, so cross-platform verification uses a numerical tolerance.
        if spec.name == "OU":
            drift = 1.0 * (0.0 - x)
        elif spec.name == "ForcedOU":
            drift = 1.0 * (1.0 * np.sin(2 * np.pi / 5.0 * t) - x)
        elif spec.name == "Cubic":
            drift = -1.0 * x ** 3
        elif spec.name == "DW":
            drift = x - x ** 3
        else:
            raise ValueError(f"No frozen reference arithmetic for {spec.name}")
        x = x + drift * spec.dt + spec.sigma * sqrt_dt * rng.normal(
            size=n_paths)
        if i % spec.save_every == 0:
            rows.append([np.mean(x ** k) for k in range(1, k_max + 1)])
    moments = np.asarray(rows)
    if not np.isfinite(moments).all():
        raise FloatingPointError(f"{spec.name}: non-finite moments")
    return moments


# ----------------------------------------------------------------- episodes
@dataclass
class Episode:
    system: str
    M: np.ndarray            # (T, MAX_ORDER) raw moments, full ensemble
    times: np.ndarray
    phase: float
    law: InitialLaw
    M_sub: dict = field(default_factory=dict)
    sigma: float = None      # per-episode sigma (param-varied arm)


def sample_initial_law(system: str, rng: np.random.Generator) -> InitialLaw:
    """Varied initial laws: mean/sd jittered; 25% two-component mixtures."""
    lo, hi = (-1.5, 1.5) if system in ("OU", "ForcedOU") else (-1.2, 1.2)
    if rng.random() < 0.25:
        m1, m2 = rng.uniform(lo, hi, size=2)
        s1, s2 = rng.uniform(0.3, 1.2, size=2)
        w = rng.uniform(0.25, 0.75)
        return InitialLaw("mixture", (m1, m2), (s1, s2), (w, 1 - w))
    return gaussian_law(rng.uniform(lo, hi), rng.uniform(0.3, 1.5))


def generate_episodes(system: str, n_episodes: int, T: float, n_paths: int,
                      seed_offset: int, subensembles=None,
                      vary_phase: bool = True, sigma_range=None) -> list[Episode]:
    """Independent ensemble episodes with fresh particles and varied initial laws.

    Each episode gets its own RNG stream (seed_offset + episode index), its own
    initial law, and - for ForcedOU - its own forcing phase in [0, 2 pi).
    sigma_range activates the parameter-varied arm: sigma ~ U[sigma_range].
    """
    from .util import rng as _rng
    spec = SYSTEMS[system]
    eps = []
    for e in range(n_episodes):
        g = _rng(seed_offset + 7919 * e)
        law = sample_initial_law(system, g)
        phase = float(g.uniform(0, 2 * np.pi)) if (vary_phase and spec.famp != 0.0) else 0.0
        sp = spec
        if sigma_range is not None:
            sp = replace(spec, sigma=float(g.uniform(*sigma_range)))
        sim = simulate_moments(sp, law, T, n_paths, g, phase=phase,
                               subensembles=subensembles)
        eps.append(Episode(system=system, M=sim["M"], times=sim["times"],
                           phase=phase, law=law, M_sub=sim["M_sub"], sigma=sp.sigma))
    return eps
