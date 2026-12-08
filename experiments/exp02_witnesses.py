"""Exp 02 - concrete nonclosure witnesses (review section 2).

(a) STATE ambiguity, cubic drift.  N(0,1) and the symmetric Rademacher law
    share (m1, m2) = (0, 1) but have m4 = 3 vs 1.  Under dX = -X^3 dt + s dW,
    dm2/dt = -2 m4 + s^2, so the same retained K=2 state has two different
    derivatives (-5.75 vs -1.75): no universal current-state transition map on
    (m1, m2) exists.  We simulate both ensembles, verify the analytic slopes,
    track the trajectory divergence, and quantify the irreducible one-step
    error of ANY memoryless K=2 map on this pair.

(b) TEMPORAL ambiguity, forced OU.  At the periodic steady state the variance
    is constant (the forcing enters only the mean), so the full moment vector
    of ANY order is a function of the Gaussian pair (mu(t), v*).  Every
    interior mean level is visited twice per cycle with opposite dmu/dt: the
    moment vector cannot identify the clock phase, a single lag can.  We
    compute the analytic memoryless error floor for m1 prediction, show it is
    flat in K, and show a lagged model breaks it.
"""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from momentops.util import timed, save_csv, rng, FIG_DIR, ensure_dirs
from momentops.sdes import SYSTEMS, InitialLaw, gaussian_law, simulate_moments
from momentops.hierarchy import hierarchy_rhs
from momentops.moments import gaussian_raw_moments
from momentops.models import (single_series_fold, RidgeOperator, RidgeVAR,
                              Persistence, rollout)
from momentops.metrics import score_runs, run_models

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_PATHS = 400_000
SIGMA_CUB = 0.5


def witness_state_ambiguity():
    """Gaussian vs Rademacher under cubic drift."""
    spec = replace(SYSTEMS["Cubic"], save_every=1)     # fine save grid
    T = 2.0
    sims = {}
    for name, law in (("gaussian", gaussian_law(0.0, 1.0)),
                      ("rademacher", InitialLaw("rademacher"))):
        sims[name] = simulate_moments(spec, law, T, N_PATHS, rng(100 + hash(name) % 50))

    tg, Mg = sims["gaussian"]["times"], sims["gaussian"]["M"]
    tr, Mr = sims["rademacher"]["times"], sims["rademacher"]["M"]

    # analytic derivatives at t=0 from the hierarchy
    rows = []
    for name, law in (("gaussian", gaussian_law(0.0, 1.0)),
                      ("rademacher", InitialLaw("rademacher"))):
        m = law.raw_moments(4)
        d = hierarchy_rhs(m[None, :2], 0.0, SYSTEMS["Cubic"], M_top=m[None, 2:4])[0]
        # Empirical slope over the first 3 fine steps.  The window matters:
        # under the Gaussian IC, m4 itself relaxes on a timescale ~0.014, so a
        # longer window averages a rapidly shrinking derivative and
        # under-reads the instantaneous -5.75.
        M = sims[name]["M"]
        t = sims[name]["times"]
        emp = np.polyfit(t[:4], M[:4, 1], 1)[0]
        rows.append(dict(law=name, m1=m[0], m2=m[1], m4=m[3],
                         dm2_dt_analytic=float(d[1]), dm2_dt_empirical=float(emp)))
    tab = pd.DataFrame(rows)

    # irreducible error of any memoryless map f(m1, m2): both laws present the
    # identical state (0,1) at t=0; the best single prediction of m2(t) is the
    # midpoint, so |gap|/2 is a lower bound on its error at horizon t.
    gap = np.abs(Mg[:, 1] - Mr[:, 1])
    floor = pd.DataFrame(dict(t=tg, m2_gaussian=Mg[:, 1], m2_rademacher=Mr[:, 1],
                              gap=gap, memoryless_error_lower_bound=gap / 2))

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(tg, Mg[:, 1], label="Gaussian IC: $m_2$")
    ax[0].plot(tr, Mr[:, 1], label="Rademacher IC: $m_2$")
    ax[0].set_xlabel("t"); ax[0].set_ylabel("$m_2(t)$")
    ax[0].set_title("Same $(m_1,m_2)=(0,1)$ at $t=0$, different futures")
    ax[0].legend(frameon=False)
    ax[1].plot(tg, gap / 2)
    ax[1].set_xlabel("t"); ax[1].set_ylabel("|gap| / 2")
    ax[1].set_title("Lower bound on any memoryless $K{=}2$ forecast error")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp02_witness_cubic.png", dpi=200)
    plt.close(fig)
    return tab, floor


def forced_ou_pss(spec, t):
    """Exact periodic-steady-state mean and variance of forced OU
    (theta = 1): mu(t) = A (sin wt - w cos wt) / (1 + w^2), v = sigma^2/2."""
    w = spec.omega
    A = spec.famp
    mu = A * (np.sin(w * t) - w * np.cos(w * t)) / (1 + w ** 2)
    v = spec.sigma ** 2 / 2.0
    return mu, v


def witness_temporal_ambiguity():
    spec = SYSTEMS["ForcedOU"]
    w = spec.omega
    period = spec.period
    delta = spec.delta

    # --- exact demonstration: two phases, same moments, opposite derivatives
    tt = np.linspace(0, period, 20001)
    mu, v = forced_ou_pss(spec, tt)
    target_mu = 0.0
    cross = np.where(np.diff(np.sign(mu - target_mu)) != 0)[0][:2]
    t_pair = []
    for c in cross:
        a, b = tt[c], tt[c + 1]
        for _ in range(60):                       # bisection
            m_ = 0.5 * (a + b)
            if np.sign(forced_ou_pss(spec, np.array([m_]))[0][0] - target_mu) \
               == np.sign(forced_ou_pss(spec, np.array([a]))[0][0] - target_mu):
                a = m_
            else:
                b = m_
        t_pair.append(0.5 * (a + b))
    rows = []
    K_demo = 8
    for t_ in t_pair:
        mu_, v_ = forced_ou_pss(spec, np.array([t_]))
        m_vec = gaussian_raw_moments(float(mu_[0]), v, K_demo)
        dmu = spec.famp * np.sin(w * t_) - float(mu_[0])       # dm1/dt
        rows.append(dict(t=t_, dm1_dt=dmu,
                         **{f"m{k}": m_vec[k - 1] for k in range(1, K_demo + 1)}))
    pair = pd.DataFrame(rows)
    same_state = np.allclose(pair[[f"m{k}" for k in range(1, K_demo + 1)]].iloc[0],
                             pair[[f"m{k}" for k in range(1, K_demo + 1)]].iloc[1],
                             atol=1e-12)
    opposite = pair["dm1_dt"].iloc[0] * pair["dm1_dt"].iloc[1] < 0
    print(f"  phase pair t={pair['t'].round(4).tolist()}: identical K=8 moment "
          f"vector: {same_state}; opposite dm1/dt: {opposite} "
          f"({pair['dm1_dt'].round(4).tolist()})")

    # --- analytic memoryless floor for m1 one-step prediction, flat in K
    # Origins uniform over the cycle: mu(t) pairs (t_up, t_down) share the
    # SAME moment vector of every order; the best memoryless predictor is the
    # branch average, so the error floor is half the branch gap, RMS'd.
    tgrid = np.linspace(0, period, 4000, endpoint=False)
    mu_g, _ = forced_ou_pss(spec, tgrid)
    mu_next, _ = forced_ou_pss(spec, tgrid + delta)
    order = np.argsort(mu_g)
    floor_terms = []
    # pair each time with its opposite-branch partner at (nearly) equal mu
    dmu = np.gradient(mu_g, tgrid)
    for i, t_ in enumerate(tgrid):
        # partner: reflect around the extremum times; solve mu(t') = mu(t) on
        # the other branch via the sorted array of the opposite-slope subset
        opp = np.where(np.sign(dmu) != np.sign(dmu[i]))[0]
        if len(opp) == 0:
            continue
        j = opp[np.argmin(np.abs(mu_g[opp] - mu_g[i]))]
        floor_terms.append(0.5 * abs(mu_next[i] - mu_next[j]))
    floor_rms = float(np.sqrt(np.mean(np.square(floor_terms))))
    floor_mae = float(np.mean(floor_terms))

    # --- empirical: memoryless ridge vs 2-lag VAR on PSS data
    sim = simulate_moments(SYSTEMS["ForcedOU"], gaussian_law(1.0, 1.0), T=50.0,
                           n_paths=100_000, rng=rng(777))
    M, times = sim["M"], sim["times"]
    pss_start = int(20.0 / delta)                  # discard transient
    Mp = M[pss_start:]
    n = len(Mp)
    fit_end = int(0.7 * n)
    emp_rows = []
    for K in (2, 4, 6, 8):
        fold = single_series_fold(Mp, K, "rooted", fit_end, fit_end + 1, n - 1,
                                  horizons=(1,), delta=delta)
        models = dict(
            Persistence=Persistence(),
            Memoryless=RidgeOperator(1e-6).fit(fold.train_X),
            VAR2=RidgeVAR(2, 1e-6).fit(fold.train_X),
        )
        runs = run_models(fold, models)
        pt, macro, _ = score_runs(fold, runs)
        m1_err = pt[(pt.order == 1) & (pt.horizon == 1)].set_index("model")["mae_raw"]
        emp_rows.append(dict(K=K, mae_m1_memoryless=float(m1_err["Memoryless"]),
                             mae_m1_var2=float(m1_err["VAR2"]),
                             mae_m1_persistence=float(m1_err["Persistence"]),
                             analytic_floor_mae=floor_mae,
                             analytic_floor_rms=floor_rms))
    emp = pd.DataFrame(emp_rows)
    return pair, emp, floor_mae


def main():
    ensure_dirs()
    tab, floor = witness_state_ambiguity()
    save_csv(tab, "exp02_cubic_witness_derivatives")
    save_csv(floor.iloc[::10], "exp02_cubic_witness_gap")
    print(tab.round(4).to_string(index=False))

    pair, emp, floor_mae = witness_temporal_ambiguity()
    save_csv(pair, "exp02_forcedou_phase_pair")
    save_csv(emp, "exp02_forcedou_memoryless_floor")
    print(f"\n  analytic memoryless MAE floor for m1 at h=1: {floor_mae:.5f}")
    print(emp.round(5).to_string(index=False))


if __name__ == "__main__":
    with timed("exp02_witnesses"):
        main()
