"""Build all tables and figures from results/main.pkl (and results/sim.pkl if present)."""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import load_panel
from src.evaluation import (xs_r2, gls_weight, sharpe, stationary_bootstrap_idx, boot_r2_diff,
                            boot_sharpe_diff, boot_summary, lw2008_test)
from src.pipeline import momentum_split, design_a_splits, design_b_years, FLOORS
from src.estimation import LAM1_GRID, LAM2_GRID

R = Path("results"); FIG = Path("figures")
P, dropped = load_panel(); F, DATES = P.values, P.index
D = pickle.load(open(R / "main.pkl", "rb"))["out"]
KS = [5, 10, 20, 50, "full"]
PCK = [5, 10, 20, 50]
JS = [6, 4, 5, 7]
NB, SEED = 1000, 12345


def models(J):
    return ["M1", f"M2(J={J})", f"M3(L={2**J-1})", "M3(L=12)"]


def lab(m):
    return "M3_12" if m == "M3(L=12)" else m.split("(")[0]


def assemble(J, design, k):
    """Return test idx and dict model -> dict(f, static, cond_x, hp list, cv list)."""
    if design != "B":
        if k == "CV":
            return assemble_cvk(J, design)
        rec = D[(J, design, k, None)]
        res = rec["res"]
        return rec["test"], {m: dict(f=res[m]["f"], static=res[m]["static"],
                                     **{f"cond_{fl}": res[m][f"cond_{fl}"] for fl in FLOORS},
                                     hp=[res[m]["hp"]], cv=[res[m]["cv_best"]]) for m in res}
    years = sorted({key[3] for key in D if key[0] == J and key[1] == "B"})
    out, test = {}, []
    for y in years:
        if k == "CV":
            idx_y, res_y = assemble_cvk(J, "B", y)
        else:
            rec = D[(J, "B", k, y)]
            idx_y, res = rec["test"], rec["res"]
            res_y = {m: dict(f=res[m]["f"], static=res[m]["static"],
                             **{f"cond_{fl}": res[m][f"cond_{fl}"] for fl in FLOORS},
                             hp=[res[m]["hp"]], cv=[res[m]["cv_best"]]) for m in res}
        test.append(idx_y)
        for m, v in res_y.items():
            o = out.setdefault(m, {key: [] for key in v})
            for key in v:
                o[key].append(v[key])
    for m in out:
        for key in out[m]:
            out[m][key] = np.concatenate(out[m][key]) if key not in ("hp", "cv") else sum(out[m][key], [])
    return np.concatenate(test), out


def assemble_cvk(J, design, year=None):
    """k chosen per model by CV (max cv_best over k in {5,10,20,50}) on the training sample."""
    out = {}
    for m in models(J):
        best = max(PCK, key=lambda k: D[(J, design, k, year)]["res"][m]["cv_best"])
        r = D[(J, design, best, year)]["res"][m]
        out[m] = dict(f=r["f"], static=r["static"], **{f"cond_{fl}": r[f"cond_{fl}"] for fl in FLOORS},
                      hp=[dict(r["hp"], k_sel=best)], cv=[r["cv_best"]])
    return D[(J, design, PCK[0], year)]["test"], out


def momentum(J, design):
    if design != "B":
        tr, te = design_a_splits(len(F), J)[design]
        return momentum_split(F, tr, te)
    out = {"tsfm": [], "gk": []}
    for (y, tr, te) in design_b_years(DATES, J):
        r = momentum_split(F, tr, te)
        for kk in out:
            out[kk].append(r[kk])
    return {kk: np.concatenate(v) for kk, v in out.items()}


def cos2(Ft, f):
    mu = Ft.mean(0); cov = (Ft - mu).T @ (f - f.mean()) / (len(f) - 1)
    return (cov @ mu) ** 2 / ((cov @ cov) * (mu @ mu))


# ---------------------------------------------------------------------------------------------
rows, srows, hprows = [], [], []
cache = {}
for J in JS:
    for design in ["A_fwd", "A_rev", "B"]:
        mom = momentum(J, design)
        for k in KS + ["CV"]:
            te, res = assemble(J, design, k)
            cache[(J, design, k)] = (te, res, mom)
            Ft = F[te]; Wg = gls_weight(Ft)
            for m, v in res.items():
                rows.append(dict(J=J, design=design, k=k, model=lab(m), R2=xs_r2(Ft, v["f"]),
                                 R2_GLS=xs_r2(Ft, v["f"], Wg), cos2=cos2(Ft, v["f"])))
                s = dict(J=J, design=design, k=k, model=lab(m), static=sharpe(v["static"]))
                for fl in FLOORS:
                    s[f"cond_{fl}"] = sharpe(v[f"cond_{fl}"])
                srows.append(s)
                for h, cvb in zip(v["hp"], v["cv"]):
                    hprows.append(dict(J=J, design=design, k=k, model=lab(m), cv=cvb, **h))
            for kk in mom:
                srows.append(dict(J=J, design=design, k=k, model=kk.upper(), static=sharpe(mom[kk])))
r2 = pd.DataFrame(rows); sr = pd.DataFrame(srows); hp = pd.DataFrame(hprows)
r2.to_csv(R / "r2_all.csv", index=False); sr.to_csv(R / "sharpe_all.csv", index=False); hp.to_csv(R / "hyper_all.csv", index=False)

# CV-preference for finite lambda1 (main J = 6)
h6 = hp[(hp.model == "M2")].copy()
h6["finite_lam1"] = np.isfinite(h6["lam1"])
cvpref = h6.groupby(["J", "design", "k"]).finite_lam1.mean().unstack("k")
cvpref.to_csv(R / "cv_finite_lam1_share.csv")
# CV gain of M2 over M1 (in training CV R^2)
cvg = hp.pivot_table(index=["J", "design", "k"], columns="model", values="cv", aggfunc="mean")
cvg["M2-M1"] = cvg["M2"] - cvg["M1"]; cvg["M2-M3"] = cvg["M2"] - cvg["M3"]; cvg["M2-M3_12"] = cvg["M2"] - cvg["M3_12"]
cvg.to_csv(R / "cv_gain.csv")

# ---------------------------------------------------------------------------------------------
# Bootstrap inference, main spec J = 6, all k
rng = np.random.default_rng(SEED)
brows = []
J = 6
for design in ["A_fwd", "A_rev", "B"]:
    for k in KS + ["CV"]:
        te, res, mom = cache[(J, design, k)]
        Ft = F[te]; T = len(te)
        m1, m2, m3, m3s = models(J)
        for bl in (12, 24):
            bidx = stationary_bootstrap_idx(T, bl, NB, rng)
            for other in (m1, m3, m3s):
                d = boot_r2_diff(Ft, res[m2]["f"], res[other]["f"], bidx)
                pt = xs_r2(Ft, res[m2]["f"]) - xs_r2(Ft, res[other]["f"])
                brows.append(dict(design=design, k=k, block=bl, test=f"R2: M2 - {other.split('(')[0]}{'(12)' if other == m3s else ''}",
                                  **boot_summary(pt, d)))
            pairs = [("SR: M2 static - M1 static", res[m2]["static"], res[m1]["static"]),
                     ("SR: M2 cond(0.25) - M1 static", res[m2]["cond_0.25"], res[m1]["static"]),
                     ("SR: M2 static - M3 static", res[m2]["static"], res[m3]["static"]),
                     ("SR: M2 cond(0.25) - TSFM", res[m2]["cond_0.25"], mom["tsfm"]),
                     ("SR: M2 cond(0.25) - GKFM", res[m2]["cond_0.25"], mom["gk"])]
            for name, a, b in pairs:
                d = boot_sharpe_diff(a, b, bidx) * np.sqrt(1)   # already annualised in sharpe()
                row = dict(design=design, k=k, block=bl, test=name, **boot_summary(sharpe(a) - sharpe(b), d))
                if bl == 12:
                    row.update({f"LW_{kk}": vv for kk, vv in lw2008_test(a, b).items() if kk in ("z", "p_two_sided")})
                brows.append(row)
boot = pd.DataFrame(brows); boot.to_csv(R / "bootstrap_J6.csv", index=False)

# ---------------------------------------------------------------------------------------------
# Figures: CV surfaces (J = 6), relative to the lam1 = inf column optimum
for design in ["A_fwd", "A_rev", "B"]:
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.2), constrained_layout=True)
    for ax, k in zip(axes, KS):
        if design == "B":
            surfs = [D[key]["res"]["M2(J=6)"]["cv"] for key in D if key[:3] == (6, "B", k)]
            surf = np.mean(surfs, 0)
            ttl = f"k={k} (avg over {len(surfs)} annual re-estimations)"
        else:
            surf = D[(6, design, k, None)]["res"]["M2(J=6)"]["cv"]; ttl = f"k={k}"
        rel = surf - surf[:, -1].max()
        vmax = max(np.nanmax(np.abs(rel[np.isfinite(rel)])), 1e-6)
        im = ax.imshow(np.clip(rel, -0.2, 0.2), aspect="auto", origin="lower", cmap="RdBu", vmin=-0.2, vmax=0.2)
        ax.set_xticks(range(0, len(LAM1_GRID), 4)); ax.set_xticklabels([("inf" if np.isinf(g) else f"{np.log10(g):.0f}") for g in LAM1_GRID[::4]])
        ax.set_yticks(range(0, len(LAM2_GRID), 4)); ax.set_yticklabels([f"{np.log10(g):.0f}" for g in LAM2_GRID[::4]])
        ax.set_xlabel("log10(lambda1 / s)   (rightmost = inf = M1)"); ax.set_ylabel("log10(lambda2 / s)")
        bi = np.unravel_index(np.nanargmax(surf), surf.shape); ax.plot(bi[1], bi[0], "k*", ms=12)
        bj = np.nanargmax(surf[:, -1]); ax.plot(len(LAM1_GRID) - 1, bj, "ko", mfc="none", ms=10)
        ax.set_title(ttl, fontsize=10)
    fig.colorbar(im, ax=axes, label="CV R2 minus best M1 CV R2 (clipped at +/-0.2)")
    fig.suptitle(f"M2 (J=6) cross-validation surface, design {design}. star = CV optimum, circle = best M1")
    fig.savefig(FIG / f"cv_surface_{design}.png", dpi=110); plt.close(fig)

# R2 by k figure (J = 6)
fig, axes = plt.subplots(2, 3, figsize=(16, 7.5), constrained_layout=True)
for col, design in enumerate(["A_fwd", "A_rev", "B"]):
    for row, met in enumerate(["R2", "cos2"]):
        ax = axes[row, col]
        for m in models(6):
            vals = []
            for k in KS:
                te, res, _ = cache[(6, design, k)]
                vals.append(xs_r2(F[te], res[m]["f"]) if met == "R2" else cos2(F[te], res[m]["f"]))
            ax.plot(range(len(KS)), vals, marker="o", label=m)
        ax.set_xticks(range(len(KS))); ax.set_xticklabels([str(k) for k in KS]); ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{'OOS R2 (KNS)' if met == 'R2' else 'scale-free diagnostic cos^2'}, design {design}")
        ax.set_xlabel("k (PCs; full = 138 factors, LW)"); ax.legend(fontsize=8)
        if met == "R2":
            ax.set_ylim(max(ax.get_ylim()[0], -3), ax.get_ylim()[1])
fig.savefig(FIG / "oos_r2_by_k.png", dpi=110); plt.close(fig)
print("analysis done")
