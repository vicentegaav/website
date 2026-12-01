"""OOS evaluation: SDF factor series, cross-sectional R^2, tradable strategies, momentum benchmarks,
stationary block bootstrap, Ledoit-Wolf (2008) HAC Sharpe-difference test."""
import numpy as np
from scipy import stats
from sklearn.covariance import LedoitWolf

ANN_VOL = 0.10 / np.sqrt(12)   # monthly target vol for ex-ante vol matching


def sdf_factor(F, c, mu_tr, idx):
    """f_t = sum_i c_i'(F_{t-i} - mu_tr), t in idx.  m_t = 1 - f_t."""
    idx = np.asarray(idx)
    return sum((F[idx - i] - mu_tr) @ c[i] for i in range(c.shape[0]))


def predetermined(F, c, mu_tr, idx):
    """a_{t-1} = 1 - sum_{i>=1} c_i'(F_{t-i} - mu_tr)."""
    idx = np.asarray(idx)
    if c.shape[0] == 1:
        return np.ones(len(idx))
    return 1.0 - sum((F[idx - i] - mu_tr) @ c[i] for i in range(1, c.shape[0]))


def xs_r2(Ft, f, W=None):
    """R^2 = 1 - e'We / mu'W mu, e = mu - Cov(F, f). W=None -> identity (OLS)."""
    mu = Ft.mean(0)
    cov = (Ft - mu).T @ (f - f.mean()) / (len(f) - 1)
    e = mu - cov
    if W is None:
        return 1 - e @ e / (mu @ mu)
    return 1 - e @ W @ e / (mu @ W @ mu)


def gls_weight(Ft):
    return np.linalg.inv(LedoitWolf().fit(Ft).covariance_)


def strategy_returns(F, c, mu_tr, idx, floor=None):
    """Static: r_t = c0'F_t. Conditional (floor given): r_t = c0'F_t / max(a_{t-1}, floor)."""
    r = F[np.asarray(idx)] @ c[0]
    if floor is None:
        return r
    a = predetermined(F, c, mu_tr, idx)
    return r / np.maximum(a, floor)


# ---- factor momentum --------------------------------------------------------------------------
def momentum_weights(F, idx, kind):
    """Weights at t (using F_{t-12..t-1} only). kind: 'tsfm' (Ehsani-Linnainmaa) or 'gk' (Gupta-Kelly)."""
    idx = np.asarray(idx)
    out = np.empty((len(idx), F.shape[1]))
    K = F.shape[1]
    for n, t in enumerate(idx):
        r12 = F[t - 12:t].sum(0)
        if kind == "tsfm":
            out[n] = np.sign(r12) / K
        else:
            vol = F[t - 36:t].std(0, ddof=1) * np.sqrt(12)
            out[n] = np.clip(r12 / vol, -2, 2) / K
    return out


def momentum_returns(F, idx, kind):
    idx = np.asarray(idx)
    return (momentum_weights(F, idx, kind) * F[idx]).sum(1)


def scale_to_target(r_test, r_train):
    """Constant ex-ante scaling: training-sample vol -> 10% annualised."""
    return r_test * ANN_VOL / np.std(r_train, ddof=1)


def sharpe(r):
    return np.sqrt(12) * r.mean() / r.std(ddof=1)


# ---- inference -------------------------------------------------------------------------------
def stationary_bootstrap_idx(T, mean_block, B, rng):
    p = 1.0 / mean_block
    out = np.empty((B, T), dtype=int)
    for b in range(B):
        i = rng.integers(T)
        for t in range(T):
            out[b, t] = i
            i = rng.integers(T) if rng.random() < p else (i + 1) % T
    return out


def boot_r2_diff(Ft, fa, fb, boot_idx):
    d = np.array([xs_r2(Ft[ix], fa[ix]) - xs_r2(Ft[ix], fb[ix]) for ix in boot_idx])
    return d


def boot_sharpe_diff(ra, rb, boot_idx):
    return np.array([sharpe(ra[ix]) - sharpe(rb[ix]) for ix in boot_idx])


def boot_summary(point, d):
    """point estimate, bootstrap SE, 95% percentile CI, one-sided p (H1: diff > 0) via centred bootstrap."""
    se = d.std(ddof=1)
    p = np.mean(d - d.mean() >= point)          # P*(centred stat >= observed) under H0: diff = 0
    lo, hi = np.percentile(d, [2.5, 97.5])
    return dict(diff=point, se=se, lo=lo, hi=hi, p_one_sided=p)


def lw2008_test(ra, rb):
    """Ledoit & Wolf (2008) HAC delta-method test of SR_a = SR_b (two-sided p). Bartlett kernel."""
    T = len(ra)
    m_a, m_b = ra.mean(), rb.mean()
    g_a, g_b = (ra ** 2).mean(), (rb ** 2).mean()
    diff = m_a / np.sqrt(g_a - m_a ** 2) - m_b / np.sqrt(g_b - m_b ** 2)
    grad = np.array([g_a / (g_a - m_a ** 2) ** 1.5, -g_b / (g_b - m_b ** 2) ** 1.5,
                     -0.5 * m_a / (g_a - m_a ** 2) ** 1.5, 0.5 * m_b / (g_b - m_b ** 2) ** 1.5])
    Y = np.column_stack([ra - m_a, rb - m_b, ra ** 2 - g_a, rb ** 2 - g_b])
    L = int(np.floor(4 * (T / 100) ** (2 / 9)))
    Psi = Y.T @ Y / T
    for l in range(1, L + 1):
        G = Y[l:].T @ Y[:-l] / T
        Psi += (1 - l / (L + 1)) * (G + G.T)
    se = np.sqrt(grad @ Psi @ grad / T)
    z = diff / se
    return dict(diff_monthly=diff, diff_ann=diff * np.sqrt(12), z=z, p_two_sided=2 * (1 - stats.norm.cdf(abs(z))))
