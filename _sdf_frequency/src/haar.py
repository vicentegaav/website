"""One-sided Haar frequency decomposition.

pi^(0)_t = F_t,  pi^(j)_t = 2^-j sum_{i=0}^{2^j-1} F_{t-i},   d^(j)_t = pi^(j-1)_t - pi^(j)_t
F_t = sum_{j=1}^J d^(j)_t + pi^(J)_t.
Each component is a fixed linear combination of F_t, ..., F_{t-2^J+1} (strictly one-sided).
"""
import numpy as np


def running_mean(F, window):
    """One-sided running mean over the past `window` observations (incl. t). NaN for t < window-1."""
    F = np.asarray(F, dtype=float)
    out = np.full_like(F, np.nan)
    cs = np.cumsum(np.vstack([np.zeros((1,) + F.shape[1:]), F]), axis=0)
    out[window - 1:] = (cs[window:] - cs[:-window]) / window
    return out


def haar_decompose(F, J):
    """Return array of shape (J+1, T, K): [d^(1), ..., d^(J), pi^(J)]. First 2^J-1 rows are NaN (burn-in)."""
    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        F = F[:, None]
    pis = [F] + [running_mean(F, 2 ** j) for j in range(1, J + 1)]
    comps = [pis[j - 1] - pis[j] for j in range(1, J + 1)] + [pis[J]]
    out = np.stack(comps)
    out[:, : 2 ** J - 1] = np.nan
    return out


def haar_lag_weights(J):
    """Matrix w of shape (J+1, 2^J): component_b,t = sum_i w[b, i] F_{t-i}."""
    n = 2 ** J
    w = np.zeros((J + 1, n))
    def pi_w(j):
        v = np.zeros(n)
        v[: 2 ** j] = 2.0 ** -j
        return v
    for j in range(1, J + 1):
        w[j - 1] = pi_w(j - 1) - pi_w(j)
    w[J] = pi_w(J)
    return w


def band_labels(J):
    return [f"d{j} ({2**j}-{2**(j+1)}m)" for j in range(1, J + 1)] + [f"pi{J} (>{2**(J+1)}m)"]
