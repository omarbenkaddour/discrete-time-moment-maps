"""Moment representations and transforms.

Conventions
-----------
A "raw moment state" is a matrix ``M`` of shape (n, K) whose column k-1 holds
m_k = E[X^k] (k = 1..K).  m_0 = 1 is implicit everywhere.

Representations (all bijective with raw moments on the empirical domain):

raw          x = (m_1, ..., m_K)
rooted       x = (q_1, ..., q_K),  q_k = sgn(m_k)|m_k|^{1/k}      (paper default)
central      x = (m_1, mu_2, ..., mu_K)  central moments about the mean
standardized x = (m_1, q2, g_3, ..., g_K),  q2 = sgn(mu_2)|mu_2|^{1/2},
             g_k = mu_k / |q2|^k  (dimensionless shape coordinates)

The signed root/power maps are bijections on R^K; invalid forecasts (negative
even moments etc.) survive decoding and are caught by the realizability
checks, never silently repaired.
"""
from __future__ import annotations

import numpy as np
from math import comb

_TINY = 1e-100


# ---------------------------------------------------------------- signed root
def signed_root(x, k):
    x = np.asarray(x, dtype="float64")
    return np.sign(x) * np.abs(x) ** (1.0 / k)


def signed_pow(x, k):
    x = np.asarray(x, dtype="float64")
    return np.sign(x) * np.abs(x) ** k


def m_to_q(M):
    M = np.atleast_2d(np.asarray(M, dtype="float64"))
    return np.column_stack([signed_root(M[:, k - 1], k) for k in range(1, M.shape[1] + 1)])


def q_to_m(Q):
    Q = np.atleast_2d(np.asarray(Q, dtype="float64"))
    return np.column_stack([signed_pow(Q[:, k - 1], k) for k in range(1, Q.shape[1] + 1)])


# ------------------------------------------------------------ central moments
def _binom_matrix(K):
    B = np.zeros((K + 1, K + 1))
    for n in range(K + 1):
        for j in range(n + 1):
            B[n, j] = comb(n, j)
    return B


def raw_to_central(M):
    """mu_n = sum_j C(n,j) m_j (-m_1)^{n-j};  returns (n, K): [m_1, mu_2..mu_K]."""
    M = np.atleast_2d(np.asarray(M, dtype="float64"))
    n, K = M.shape
    full = np.concatenate([np.ones((n, 1)), M], axis=1)          # m_0..m_K
    m1 = M[:, 0]
    out = np.empty_like(M)
    out[:, 0] = m1
    for order in range(2, K + 1):
        acc = np.zeros(n)
        for j in range(order + 1):
            acc += comb(order, j) * full[:, j] * (-m1) ** (order - j)
        out[:, order - 1] = acc
    return out


def central_to_raw(C):
    """Inverse of raw_to_central: m_n = sum_j C(n,j) mu_j m_1^{n-j}, mu_1 = 0."""
    C = np.atleast_2d(np.asarray(C, dtype="float64"))
    n, K = C.shape
    m1 = C[:, 0]
    mu = np.concatenate([np.ones((n, 1)), np.zeros((n, 1)), C[:, 1:]], axis=1)  # mu_0..mu_K
    out = np.empty_like(C)
    out[:, 0] = m1
    for order in range(2, K + 1):
        acc = np.zeros(n)
        for j in range(order + 1):
            acc += comb(order, j) * mu[:, j] * m1 ** (order - j)
        out[:, order - 1] = acc
    return out


# ------------------------------------------------------- standardized moments
def raw_to_standardized(M):
    """x = (m_1, q2, g_3..g_K) with q2 = sgn(mu_2)|mu_2|^{1/2}, g_k = mu_k/|q2|^k."""
    C = raw_to_central(M)
    n, K = C.shape
    out = np.empty_like(C)
    out[:, 0] = C[:, 0]
    if K >= 2:
        q2 = signed_root(C[:, 1], 2)
        out[:, 1] = q2
        s = np.maximum(np.abs(q2), _TINY)
        for k in range(3, K + 1):
            out[:, k - 1] = C[:, k - 1] / s ** k
    return out


def standardized_to_raw(S):
    S = np.atleast_2d(np.asarray(S, dtype="float64"))
    n, K = S.shape
    C = np.empty_like(S)
    C[:, 0] = S[:, 0]
    if K >= 2:
        q2 = S[:, 1]
        C[:, 1] = signed_pow(q2, 2)
        s = np.maximum(np.abs(q2), _TINY)
        for k in range(3, K + 1):
            C[:, k - 1] = S[:, k - 1] * s ** k
    return central_to_raw(C)


# --------------------------------------------------------------- L-moments
def sample_lmoments(x, n_mom=4):
    """Unbiased sample L-moments l_1..l_4 of a 1-D sample (Hosking 1990)."""
    x = np.sort(np.asarray(x, dtype="float64"))
    n = len(x)
    if n < n_mom:
        return np.full(n_mom, np.nan)
    i = np.arange(1, n + 1, dtype="float64")
    b = np.empty(4)
    b[0] = x.mean()
    w1 = (i - 1) / (n - 1)
    b[1] = np.mean(w1 * x)
    w2 = w1 * (i - 2) / (n - 2)
    b[2] = np.mean(w2 * x)
    w3 = w2 * (i - 3) / (n - 3)
    b[3] = np.mean(w3 * x)
    l = np.array([
        b[0],
        2 * b[1] - b[0],
        6 * b[2] - 6 * b[1] + b[0],
        20 * b[3] - 30 * b[2] + 12 * b[1] - b[0],
    ])
    return l[:n_mom]


# ----------------------------------------------------- representation registry
class Representation:
    """encode: raw -> model space; decode: model space -> raw."""

    def __init__(self, name, encode, decode):
        self.name, self.encode, self.decode = name, encode, decode


REPRESENTATIONS = {
    "raw": Representation("raw", lambda M: np.array(M, dtype="float64", copy=True),
                          lambda X: np.array(X, dtype="float64", copy=True)),
    "rooted": Representation("rooted", m_to_q, q_to_m),
    "central": Representation("central", raw_to_central, central_to_raw),
    "standardized": Representation("standardized", raw_to_standardized, standardized_to_raw),
}


def gaussian_raw_moments(mu, var, K):
    """Raw moments m_1..m_K of N(mu, var) via m_n = mu m_{n-1} + (n-1) var m_{n-2}."""
    m = np.empty(K + 1)
    m[0] = 1.0
    if K >= 1:
        m[1] = mu
    for n_ in range(2, K + 1):
        m[n_] = mu * m[n_ - 1] + (n_ - 1) * var * m[n_ - 2]
    return m[1:]


def mixture_raw_moments(weights, mus, sigmas, K):
    """Raw moments of a finite Gaussian mixture."""
    weights = np.asarray(weights, dtype="float64")
    out = np.zeros(K)
    for w, mu, sd in zip(weights, mus, sigmas):
        out += w * gaussian_raw_moments(float(mu), float(sd) ** 2, K)
    return out
