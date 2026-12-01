"""Simulation checks: false-positive rate under flat pricing and power under frequency-dependent pricing.

DGPs (all calibrated to the full-sample 138-factor panel; unconditional covariance = sample Sigma):
  flat_iid   : F_t ~ iid N(mu, Sigma), mu = Sigma b (flat SDF)
  flat_var   : top-10 PCs follow the VAR(1) estimated on the data, other PCs iid; mu = Sigma b (flat SDF)
  freq_var   : same dynamics as flat_var; SDF loadings b_j = b for bands d1-d3 and 2b for d4-d6, pi6
               (bands with periods >= 16 months priced twice as heavily); mu = sum_j C_j b_j
  freq_pers  : pipeline check with strong identifying variation: PCs 1-3 are AR(1) with rho = 0.9
               (rest as flat_var), same frequency-dependent pricing as freq_var.
b = Sigma^{-1} applied to the projection of the full-sample mean vector onto the top-10 PCs
(i.e. the unshrunk 10-PC MVE loading), so mu_flat = V10 V10' mu_data.
"""
import numpy as np
from .haar import haar_lag_weights


def calibrate(F, J=6, k_true=10, train=None):
    T, K = F.shape
    idx = np.arange(2 ** J - 1, T) if train is None else train
    Sigma = np.cov(F[idx].T)
    ev, evec = np.linalg.eigh(Sigma)
    o = np.argsort(ev)[::-1]; ev, evec = ev[o], evec[:, o]
    Vk = evec[:, :k_true]
    b = Vk @ ((Vk.T @ F[idx].mean(0)) / ev[:k_true])     # factor-space flat loading
    P = (F - F.mean(0)) @ evec[:, :10]
    Y, X = P[1:], P[:-1]
    A = np.linalg.lstsq(X, Y, rcond=None)[0].T          # P_t = A P_{t-1} + e
    return dict(b=b, Sigma=Sigma, ev=ev, evec=evec, A=A, mu_data=F.mean(0))


def _companion(cal, dgp):
    K = len(cal["ev"])
    A = np.zeros((K, K))                                # dynamics in PC coordinates
    if dgp in ("flat_var", "freq_var", "freq_pers"):
        A[:10, :10] = cal["A"]
    if dgp == "freq_pers":
        A[:3, :] = 0; A[:, :3] = 0
        A[0, 0] = A[1, 1] = A[2, 2] = 0.9
    return A


def population_means(cal, dgp, J=6):
    A_pc = _companion(cal, dgp)
    Lam = np.diag(cal["ev"])
    E = cal["evec"]
    b = cal["b"]
    if dgp.startswith("flat"):
        return cal["Sigma"] @ b
    w = haar_lag_weights(J)
    nl = w.shape[1]
    # Gamma_i = Cov(F_t, F_{t-i}) = E A^i Lam E'   (VAR(1) in PC coordinates, Cov(P_t,P_{t-i}) = A^i Lam)
    G = np.empty((nl,) + cal["Sigma"].shape)
    Ai = np.eye(len(Lam))
    for i in range(nl):
        G[i] = E @ (Ai @ Lam) @ E.T
        Ai = Ai @ A_pc
    C = np.tensordot(w, G, axes=(1, 0))
    mult = np.array([1, 1, 1, 2, 2, 2, 2.0])            # d1..d6, pi6
    return sum(mult[j] * C[j] @ b for j in range(J + 1))


def simulate(cal, dgp, T, rng, J=6, burn=500):
    K = len(cal["ev"])
    mu = population_means(cal, dgp, J)
    A = _companion(cal, dgp)
    Lam = np.diag(cal["ev"])
    Se = Lam - A @ Lam @ A.T                            # keeps unconditional Cov(P) = Lam
    Se = (Se + Se.T) / 2
    w_, v_ = np.linalg.eigh(Se)
    assert w_.min() > -1e-12, "innovation covariance not PSD"
    Ls = v_ * np.sqrt(np.clip(w_, 0, None))
    e = rng.standard_normal((T + burn, K)) @ Ls.T
    P = np.zeros((T + burn, K))
    if not np.any(A):
        P = e
    else:
        for t in range(1, T + burn):
            P[t] = A @ P[t - 1] + e[t]
    return mu + P[burn:] @ cal["evec"].T
