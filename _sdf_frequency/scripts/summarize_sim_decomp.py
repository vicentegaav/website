"""Tables for the simulation (results/sim.pkl) and band decomposition (results/decomp.pkl)."""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_panel
from src.evaluation import xs_r2, sharpe

P, _ = load_panel(); F = P.values
S = pickle.load(open("results/sim.pkl", "rb"))
rows = []
for (d, i), r in S["out"].items():
    m1, m2, m3 = r["M1"], r["M2(J=6)"], r["M3(L=63)"]
    rows.append(dict(dgp=d, d21=m2["r2"] - m1["r2"], d23=m2["r2"] - m3["r2"], r1=m1["r2"], r2=m2["r2"], r3=m3["r2"],
                     fin=np.isfinite(m2["hp"]["lam1"]), cvg=m2["cv"] - m1["cv"], dsr=m2["sr_static"] - m1["sr_static"]))
df = pd.DataFrame(rows); g = df.groupby("dgp")
eps = 1e-9
tab = pd.DataFrame({
    "mean OOS R2 M1": g.r1.mean(), "mean OOS R2 M2": g.r2.mean(), "mean OOS R2 M3": g.r3.mean(),
    "P(R2 M2 > M1)": g.d21.apply(lambda x: (x > eps).mean()), "P(tie: CV picks lam1=inf)": g.fin.apply(lambda x: 1 - x.mean()),
    "P(R2 M2 < M1)": g.d21.apply(lambda x: (x < -eps).mean()), "mean R2 M2-M1": g.d21.mean(),
    "P(R2 M2 > M3)": g.d23.apply(lambda x: (x > 0).mean()), "mean CV-R2 gain M2-M1": g.cvg.mean(),
    "P(SR M2 > M1)": g.dsr.apply(lambda x: (x > eps).mean()), "SR diff 90%": g.dsr.quantile(0.9),
    "SR diff 95%": g.dsr.quantile(0.95), "N sims": g.size()}).T[["flat_iid", "flat_var", "freq_var", "freq_pers"]]
tab.to_csv("results/sim_table.csv")
print(tab.round(3).to_string()); print(S["info"])

O = pickle.load(open("results/decomp.pkl", "rb"))
names = ["M1", "M2(J=6)", "M2hi", "M2mid", "M2lo"]
rows = []
for d in ["A_fwd", "A_rev", "B"]:
    for k in [5, 10, 20, 50, "full"]:
        keys = sorted([key for key in O if key[0] == d and key[1] == k], key=lambda x: (x[2] or 0))
        te = np.concatenate([O[key]["test"] for key in keys])
        row = dict(design=d, k=k)
        for m in names:
            f = np.concatenate([O[key]["res"][m]["f"] for key in keys])
            st = np.concatenate([O[key]["res"][m]["static"] for key in keys])
            row["R2 " + m] = xs_r2(F[te], f); row["SR " + m] = sharpe(st)
        rows.append(row)
t = pd.DataFrame(rows).set_index(["design", "k"])
for m in names[1:]:
    t["dR2 " + m] = t["R2 " + m] - t["R2 M1"]; t["dSR " + m] = t["SR " + m] - t["SR M1"]
t.to_csv("results/decomp_table.csv")
print(t[[c for c in t if c.startswith("dR2")]].round(3)); print(t[[c for c in t if c.startswith("dSR")]].round(3))
