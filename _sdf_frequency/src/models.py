"""SDF estimators: KNS (M1), frequency SDF (M2), unstructured lags (M3).

Every SDF is m_t = 1 - sum_b theta_b' (Z_{b,t} - E Z_b), where each block Z_b is a fixed linear
combination of current and lagged (model-space) returns:  Z_{b,t} = sum_i w[b,i] R_{t-i}.
Blocks are organised in penalty groups. The estimator solves

    min_theta (mu - sum_b D_b theta_b)' W (mu - sum_b D_b theta_b) + sum_g lam_g sum_{b in g} ||theta_b||^2

with D_b = Cov(R_t, Z_{b,t}) and W = Sigma^{-1}. The closed form (D'WD + P)^{-1} D'W mu is computed
through the push-through (Woodbury) identity so that every solve is n x n, n = model-space dimension.

M1:  one group {Z = R_t}                              (b = (Sigma + gamma I)^{-1} mu)
M2:  group "bar" {Z = R_t} (lam2)  +  group "delta" {d^(1), ..., d^(J), pi^(J)} (lam1)
     (b_j = bbar + delta_j; since sum_j d^(j) + pi^(J) = R_t, the bbar block is exactly bbar' R_t)
M3:  one group {R_t, R_{t-1}, ..., R_{t-L}} (ridge gamma)
"""
from dataclasses import dataclass, field
import numpy as np
from .haar import haar_lag_weights


# ----------------------------------------------------------------------------------------------
# Moments
# ----------------------------------------------------------------------------------------------
@dataclass
class Moments:
    mu: np.ndarray      # (K,)
    G: np.ndarray       # (Lmax+1, K, K): G[i] = Cov(F_t, F_{t-i}) over t in idx
    n: int


def lag_moments(F, idx, Lmax):
    """Sample mean of F_t and lagged cross-covariances Cov(F_t, F_{t-i}), i = 0..Lmax, over t in idx.
    Each lagged series is demeaned with its own idx-sample mean (so Cov is exactly bilinear)."""
    idx = np.asarray(idx)
    assert idx.min() >= Lmax, "index set reaches into burn-in"
    Fi = F[idx]
    mu = Fi.mean(0)
    Fc = Fi - mu
    K = F.shape[1]
    G = np.empty((Lmax + 1, K, K))
    n = len(idx)
    for i in range(Lmax + 1):
        L = F[idx - i]
        G[i] = Fc.T @ (L - L.mean(0)) / (n - 1)
    return Moments(mu, G, n)


# ----------------------------------------------------------------------------------------------
# Model specifications
# ----------------------------------------------------------------------------------------------
@dataclass
class Group:
    name: str
    w: np.ndarray        # (n_blocks, nlags) lag weights
    pen: str             # hyper-parameter key: "lam2" or "lam1"


@dataclass
class ModelSpec:
    name: str
    groups: list
    nlags: int           # number of lags used (max lag + 1)
    hyper: tuple = ("lam2",)


def e0(nlags):
    v = np.zeros((1, nlags)); v[0, 0] = 1.0
    return v


def spec_m1():
    return ModelSpec("M1", [Group("bar", e0(1), "lam2")], 1, ("lam2",))


def spec_m2(J, free=None, name=None):
    """Frequency SDF. `free` = list of block indices (0-based, 0..J; J is pi^(J)) whose delta is freed.
    Default: all blocks."""
    w = haar_lag_weights(J)
    nl = w.shape[1]
    if free is None:
        free = list(range(J + 1))
    return ModelSpec(name or f"M2(J={J})", [Group("bar", e0(nl), "lam2"), Group("delta", w[free], "lam1")],
                     nl, ("lam2", "lam1"))


def spec_m3(L):
    nl = L + 1
    return ModelSpec(f"M3(L={L})", [Group("lags", np.eye(nl), "lam2")], nl, ("lam2",))


# ----------------------------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------------------------
def block_cov(G, w):
    """sum_i w[b,i] G[i]  -> (n_blocks, K, K)."""
    return np.tensordot(w, G[: w.shape[1]], axes=(1, 0))


class Prepared:
    """Pre-computed pieces of one model on one (fit sample, eval sample) pair, for fast grid search."""

    def __init__(self, spec, mom_fit, V, W, mom_eval=None):
        self.spec = spec
        self.V = V
        self.Lc = np.linalg.cholesky(W)                      # W = Lc Lc'
        self.mu_m = V.T @ mom_fit.mu
        self.y = self.Lc.T @ self.mu_m
        n = V.shape[1]
        self.n = n
        self.S, self.Dm, self.Q = {}, {}, {}
        for g in spec.groups:
            D = block_cov(mom_fit.G, g.w)                     # (nb, K, K) factor space
            Dm = D if V.shape[0] == V.shape[1] and np.allclose(V, np.eye(V.shape[0])) else V.T @ D @ V
            self.Dm[g.name] = Dm                               # (nb, n, n) model space
            self.S[g.name] = np.tensordot(Dm, Dm, axes=([0, 2], [0, 2]))
            if mom_eval is not None:
                De = block_cov(mom_eval.G, g.w) @ V            # (nb, K, n) eval: all K factors
                self.Q[g.name] = np.tensordot(De, Dm, axes=([0, 2], [0, 2]))
        self.mu_eval = None if mom_eval is None else mom_eval.mu

    def _z(self, hp):
        A = np.eye(self.n)
        M = np.zeros((self.n, self.n))
        for g in self.spec.groups:
            lam = hp[g.pen]
            if np.isinf(lam):
                continue
            M += self.S[g.name] / lam
        A += self.Lc.T @ M @ self.Lc
        return np.linalg.solve(A, self.y)

    def fitted_eval(self, hp):
        Lz = self.Lc @ self._z(hp)
        out = np.zeros(self.Q[self.spec.groups[0].name].shape[0])
        for g in self.spec.groups:
            lam = hp[g.pen]
            if np.isinf(lam):
                continue
            out += self.Q[g.name] @ Lz / lam
        return out

    def r2_eval(self, hp):
        e = self.mu_eval - self.fitted_eval(hp)
        return 1.0 - e @ e / (self.mu_eval @ self.mu_eval)

    def theta(self, hp):
        """Coefficients per group: dict name -> (n_blocks, n)."""
        Lz = self.Lc @ self._z(hp)
        out = {}
        for g in self.spec.groups:
            lam = hp[g.pen]
            Dm = self.Dm[g.name]
            out[g.name] = np.zeros(Dm.shape[:2]) if np.isinf(lam) else np.einsum("bij,i->bj", Dm, Lz) / lam
        return out

    def lag_coefs(self, hp):
        """Implied lag coefficients in FACTOR space: c of shape (nlags, K); m_t = 1 - sum_i c_i'(F_{t-i} - mu)."""
        th = self.theta(hp)
        c = np.zeros((self.spec.nlags, self.n))
        for g in self.spec.groups:
            w = g.w
            c[: w.shape[1]] += w.T @ th[g.name]
        return c @ self.V.T

    def band_loadings(self, hp):
        """For M2: loadings b_j = bbar + delta_j per block (model space), shape (n_blocks, n)."""
        th = self.theta(hp)
        return th["bar"] + th["delta"] if "delta" in th else th["bar"]
