import numpy as np
import pytest
from src.haar import haar_decompose, haar_lag_weights
from src.models import lag_moments, spec_m1, spec_m2, spec_m3, Prepared, block_cov

rng = np.random.default_rng(0)


@pytest.mark.parametrize("J", [4, 5, 6, 7])
def test_reconstruction_identity(J):
    F = rng.standard_normal((400, 7)) * 0.05 + 0.01
    X = haar_decompose(F, J)
    rec = X.sum(0)
    v = slice(2 ** J - 1, None)
    assert np.max(np.abs(rec[v] - F[v])) < 1e-14
    assert np.all(np.isnan(X[:, : 2 ** J - 1]))


@pytest.mark.parametrize("J", [4, 6, 7])
def test_one_sided(J):
    F = rng.standard_normal((400, 3))
    X0 = haar_decompose(F, J)
    t0 = 300
    F2 = F.copy(); F2[t0:] += rng.standard_normal(F2[t0:].shape) * 10   # change the future only
    X2 = haar_decompose(F2, J)
    v = slice(2 ** J - 1, t0)
    assert np.array_equal(X0[:, v], X2[:, v])            # nothing before t0 moves
    assert not np.allclose(X0[:, t0], X2[:, t0])


@pytest.mark.parametrize("J", [4, 6])
def test_lag_weights_match_running_means(J):
    F = rng.standard_normal((300, 4))
    X = haar_decompose(F, J)
    w = haar_lag_weights(J)
    assert np.allclose(w.sum(0), np.eye(1, w.shape[1])[0])          # components sum to F_t
    for t in [2 ** J - 1, 150, 299]:
        lags = F[t - np.arange(2 ** J)]
        assert np.allclose(w @ lags, X[:, t], atol=1e-13)


def test_block_cov_equals_direct_covariance():
    J = 5
    F = rng.standard_normal((500, 4))
    X = haar_decompose(F, J)
    idx = np.arange(2 ** J - 1 + 10, 480)
    m = lag_moments(F, idx, 2 ** J - 1)
    C = block_cov(m.G, haar_lag_weights(J))
    for j in range(J + 1):
        Fi, Xi = F[idx], X[j][idx]
        direct = (Fi - Fi.mean(0)).T @ (Xi - Xi.mean(0)) / (len(idx) - 1)
        assert np.allclose(C[j], direct, atol=1e-13)
    assert np.allclose(C.sum(0), m.G[0], atol=1e-13)                 # sum_j C_j = Sigma


def _setup(K=6, T=600, J=4):
    F = rng.standard_normal((T, K)) * 0.04 + 0.005
    F[1:] += 0.2 * F[:-1]
    idx = np.arange(2 ** J - 1, T)
    m = lag_moments(F, idx, 2 ** J - 1)
    V = np.eye(K)
    W = np.linalg.inv(m.G[0])
    return F, m, V, W


def test_solver_matches_direct_closed_form():
    J = 4
    F, m, V, W = _setup(J=J)
    sp = spec_m2(J)
    p = Prepared(sp, m, V, W, m)
    hp = {"lam2": 3e-4, "lam1": 1e-3}
    th = p.theta(hp)
    C = block_cov(m.G, haar_lag_weights(J))
    D = np.hstack([m.G[0]] + [C[j] for j in range(J + 1)])
    K = F.shape[1]
    P = np.diag(np.r_[np.full(K, hp["lam2"]), np.full(K * (J + 1), hp["lam1"])])
    theta = np.linalg.solve(D.T @ W @ D + P, D.T @ W @ m.mu)
    assert np.allclose(np.r_[th["bar"].ravel(), th["delta"].ravel()], theta, rtol=1e-8, atol=1e-10)
    # in-sample fitted means from the Prepared object
    assert np.allclose(p.fitted_eval(hp), D @ theta, atol=1e-12)


def test_m2_converges_to_m1():
    J = 4
    F, m, V, W = _setup(J=J)
    p1 = Prepared(spec_m1(), m, V, W, m)
    p2 = Prepared(spec_m2(J), m, V, W, m)
    lam2 = 1e-3
    b1 = p1.lag_coefs({"lam2": lam2})[0]
    gaps = []
    for lam1 in [1e-2, 1e0, 1e2, 1e4, 1e6, 1e8]:
        c2 = p2.lag_coefs({"lam2": lam2, "lam1": lam1})
        gaps.append(np.abs(c2[0] - b1).max() + np.abs(c2[1:]).max())
    assert all(np.diff(gaps) < 0)
    assert gaps[-1] < 1e-8 * np.abs(b1).max()
    c_inf = p2.lag_coefs({"lam2": lam2, "lam1": np.inf})
    assert np.allclose(c_inf[0], b1) and np.allclose(c_inf[1:], 0)
    # fitted means identical in the limit
    assert np.allclose(p2.fitted_eval({"lam2": lam2, "lam1": np.inf}), p1.fitted_eval({"lam2": lam2}))


def test_m1_is_kns_formula():
    F, m, V, W = _setup()
    p1 = Prepared(spec_m1(), m, V, W, m)
    g = 2e-3
    b = np.linalg.solve(m.G[0] + g * np.eye(len(m.mu)), m.mu)
    assert np.allclose(p1.lag_coefs({"lam2": g})[0], b)


def test_m2_is_restriction_of_m3():
    """Any M2 SDF equals an M3(L=2^J-1) SDF with lag coefficients c_i = sum_j w_{j,i} b_j."""
    J = 4
    F, m, V, W = _setup(J=J)
    p2 = Prepared(spec_m2(J), m, V, W, m)
    hp = {"lam2": 1e-3, "lam1": 1e-3}
    c = p2.lag_coefs(hp)
    fitted_lag = sum(m.G[i] @ c[i] for i in range(c.shape[0]))
    assert np.allclose(fitted_lag, p2.fitted_eval(hp), atol=1e-12)
