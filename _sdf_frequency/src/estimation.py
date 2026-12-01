"""Training-sample estimation: PCs, weighting matrix, time-blocked CV, final fit. No look-ahead:
everything here uses only the training index set."""
import numpy as np
from sklearn.covariance import LedoitWolf
from .models import lag_moments, Prepared

LAM2_GRID = 10.0 ** np.arange(-8, 4.01, 0.25)                    # x scale s
LAM1_GRID = np.append(10.0 ** np.arange(-8, 6.01, 0.5), np.inf)    # x scale s; inf = flat (M1)


def pcs(G0, k):
    ev, evec = np.linalg.eigh(G0)
    order = np.argsort(ev)[::-1][:k]
    return evec[:, order], ev[order]


def weight_matrix(F, idx, mom, V, space):
    if space == "pc":
        return np.linalg.inv(V.T @ mom.G[0] @ V)
    lw = LedoitWolf().fit(F[idx]).covariance_
    return np.linalg.inv(lw)


def contiguous_folds(idx, nfolds):
    return np.array_split(np.asarray(idx), nfolds)


def grid_points(spec, s):
    if spec.hyper == ("lam2",):
        return [{"lam2": s * g} for g in LAM2_GRID], (len(LAM2_GRID),)
    pts = [{"lam2": s * g2, "lam1": s * g1} for g2 in LAM2_GRID for g1 in LAM1_GRID]
    return pts, (len(LAM2_GRID), len(LAM1_GRID))


def fit_models(F, train, specs, k, nfolds=5, Lmax=None):
    """CV + final fit for each spec on the training index set.

    k: int (number of PCs) or "full" (factor space, Ledoit-Wolf weighting).
    Returns dict spec.name -> dict(hp, cv (surface), prepared, c (lag coefs, factor space), scale s)."""
    train = np.asarray(train)
    if Lmax is None:
        Lmax = max(sp.nlags for sp in specs) - 1
    m_tr = lag_moments(F, train, Lmax)
    K = F.shape[1]
    if k == "full":
        V, space = np.eye(K), "full"
    else:
        V, _ = pcs(m_tr.G[0], k)
        space = "pc"
    n = V.shape[1]
    s = np.trace(V.T @ m_tr.G[0] @ V) / n

    # time-blocked CV
    folds = contiguous_folds(train, nfolds)
    surfaces = {sp.name: [] for sp in specs}
    for f_idx in folds:
        fit_idx = np.setdiff1d(train, f_idx)
        m_fit = lag_moments(F, fit_idx, Lmax)
        m_val = lag_moments(F, f_idx, Lmax)
        W = weight_matrix(F, fit_idx, m_fit, V, space)
        for sp in specs:
            prep = Prepared(sp, m_fit, V, W, m_val)
            pts, shape = grid_points(sp, s)
            surfaces[sp.name].append(np.array([prep.r2_eval(hp) for hp in pts]).reshape(shape))
    W_tr = weight_matrix(F, train, m_tr, V, space)
    out = {}
    for sp in specs:
        surf = np.mean(surfaces[sp.name], axis=0)
        pts, shape = grid_points(sp, s)
        best = int(np.nanargmax(surf.ravel()))
        hp = pts[best]
        prep = Prepared(sp, m_tr, V, W_tr)
        out[sp.name] = dict(hp=hp, cv=surf, cv_best=float(surf.ravel()[best]), prep=prep,
                            c=prep.lag_coefs(hp), s=s, V=V, mu_tr=m_tr.mu, spec=sp)
    return out
