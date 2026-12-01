"""Simulation: false-positive rate (flat DGPs) and power (frequency DGPs). Design A forward split,
J = 6, k = 10 PCs, full CV pipeline, M1 / M2 / M3(L=63). Saves results/sim.pkl."""
import sys, pickle, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_panel
from src.simulate import calibrate, simulate
from src.models import spec_m1, spec_m2, spec_m3
from src.estimation import fit_models
from src.evaluation import sdf_factor, xs_r2, sharpe
from src.pipeline import design_a_splits

NSIM = 200
DGPS = ["flat_iid", "flat_var", "freq_var", "freq_pers"]
J, K_PC = 6, 10
P, _ = load_panel()
F = P.values
T = len(F)
TR, TE = design_a_splits(T, J)["A_fwd"]
CAL = calibrate(F, J)


def one(args):
    d, i = args
    rng = np.random.default_rng(10_000 * DGPS.index(d) + i)
    Fs = simulate(CAL, d, T, rng, J)
    fits = fit_models(Fs, TR, [spec_m1(), spec_m2(J), spec_m3(2 ** J - 1)], K_PC)
    rec = {}
    for name, fr in fits.items():
        f = sdf_factor(Fs, fr["c"], fr["mu_tr"], TE)
        mu = Fs[TE].mean(0); cov = (Fs[TE] - mu).T @ (f - f.mean()) / (len(f) - 1)
        rec[name] = dict(r2=xs_r2(Fs[TE], f), cos2=(cov @ mu) ** 2 / (cov @ cov * (mu @ mu)), hp=fr["hp"],
                         cv=fr["cv_best"], sr_static=sharpe(Fs[TE] @ fr["c"][0]))
    return (d, i), rec


if __name__ == "__main__":
    t0 = time.time()
    with Pool(4) as pool:
        out = dict(pool.imap_unordered(one, [(d, i) for d in DGPS for i in range(NSIM)], chunksize=4))
    print(f"done in {time.time()-t0:.0f}s")
    b = CAL["b"]
    info = dict(true_SR_flat=float(np.sqrt(12 * b @ CAL["Sigma"] @ b)),
                var_eig=np.abs(np.linalg.eigvals(CAL["A"])).tolist())
    with open("results/sim.pkl", "wb") as fh:
        pickle.dump(dict(out=out, info=info), fh)
