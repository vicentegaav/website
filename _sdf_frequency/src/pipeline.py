"""End-to-end pipeline for one split (train -> test) and the two evaluation designs."""
import numpy as np
from .models import spec_m1, spec_m2, spec_m3
from .estimation import fit_models
from .evaluation import sdf_factor, strategy_returns, momentum_returns, scale_to_target

FLOORS = [0.1, 0.25, 0.5]


def default_specs(J):
    return [spec_m1(), spec_m2(J), spec_m3(2 ** J - 1), spec_m3(12)]


def run_split(F, train, test, k, specs, keep_cv=False):
    fits = fit_models(F, train, specs, k)
    out = {}
    for name, fr in fits.items():
        c, mu = fr["c"], fr["mu_tr"]
        rec = dict(hp=fr["hp"], cv_best=fr["cv_best"], f=sdf_factor(F, c, mu, test),
                   c=c if c.shape[0] <= 128 else None)
        st_tr = strategy_returns(F, c, mu, train)
        rec["static"] = scale_to_target(strategy_returns(F, c, mu, test), st_tr)
        for fl in FLOORS:
            rec[f"cond_{fl}"] = scale_to_target(strategy_returns(F, c, mu, test, fl),
                                                strategy_returns(F, c, mu, train, fl))
        if keep_cv:
            rec["cv"] = fr["cv"]; rec["s"] = fr["s"]
        if name.startswith("M2("):
            rec["band_b"] = fr["prep"].band_loadings(fr["hp"]) @ fr["V"].T   # (blocks, K) factor space
        out[name] = rec
    return out


def momentum_split(F, train, test):
    return {kind: scale_to_target(momentum_returns(F, test, kind), momentum_returns(F, train, kind))
            for kind in ("tsfm", "gk")}


def design_a_splits(T, J):
    valid = np.arange(2 ** J - 1, T)
    h = len(valid) // 2
    first, second = valid[:h], valid[h:]
    return {"A_fwd": (first, second), "A_rev": (second, first)}


def design_b_years(dates, J, first_year=1995):
    T = len(dates)
    valid = np.arange(2 ** J - 1, T)
    years = sorted(set(dates.year[dates.year >= first_year]))
    out = []
    for y in years:
        train = valid[dates.year[valid] < y]
        test = valid[dates.year[valid] == y]
        out.append((y, train, test))
    return out
