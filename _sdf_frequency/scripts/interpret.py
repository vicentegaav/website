"""Interpretation outputs for M2 (J = 6), Design B, k = 10 (where M2's Sharpe edge is largest):
band x JKP theme loadings heatmap, share of SDF variance by band, independent-cycle counts."""
import sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import load_panel, load_clusters
from src.haar import haar_decompose, band_labels
from src.pipeline import design_a_splits, design_b_years

J, K_SEL = 6, 10
P, _ = load_panel(); F, DATES = P.values, P.index
cl = load_clusters().reindex(P.columns)
D = pickle.load(open("results/main.pkl", "rb"))["out"]
keys = sorted([k for k in D if k[:3] == (J, "B", K_SEL)], key=lambda x: x[3])
X = haar_decompose(F, J)                      # (J+1, T, K)
valid = np.arange(2 ** J - 1, len(F))

Bs, shares, shares_m1 = [], [], []
for key in keys:
    b1 = D[key]["res"]["M1"]["c"][0]
    comp1 = np.stack([X[j][valid] @ b1 for j in range(J + 1)], 1); f1 = comp1.sum(1)
    shares_m1.append([np.cov(comp1[:, j], f1)[0, 1] / f1.var(ddof=1) for j in range(J + 1)])
    bb = D[key]["res"][f"M2(J={J})"]["band_b"]            # (J+1, K) factor space
    Bs.append(bb)
    comp = np.stack([X[j][valid] @ bb[j] for j in range(J + 1)], 1)   # per-band SDF pieces
    f = comp.sum(1)
    shares.append([np.cov(comp[:, j], f)[0, 1] / f.var(ddof=1) for j in range(J + 1)])
Bm = np.mean(Bs, 0)
share = pd.DataFrame({"M2": np.mean(shares, 0), "M1 (flat benchmark)": np.mean(shares_m1, 0),
                      "iid flat benchmark": [2.0 ** -j for j in range(1, J + 1)] + [2.0 ** -J]}, index=band_labels(J))
share.to_csv("results/band_variance_share.csv")

theme = pd.DataFrame(Bm.T, index=P.columns, columns=band_labels(J)).groupby(cl).sum()
theme.to_csv("results/band_theme_loadings.csv")
fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
v = np.abs(theme.values).max()
im = ax.imshow(theme.values, cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
ax.set_xticks(range(J + 1)); ax.set_xticklabels(theme.columns, rotation=40, ha="right")
ax.set_yticks(range(len(theme))); ax.set_yticklabels(theme.index)
fig.colorbar(im, label="sum of factor-level SDF loadings b_j within theme")
ax.set_title(f"M2 band loadings by JKP theme (Design B, k={K_SEL}, avg over {len(keys)} annual fits)")
fig.savefig("figures/heatmap_band_theme.png", dpi=110); plt.close(fig)

# independent cycles per band in each estimation / evaluation window
wins = {}
for d, (tr, te) in design_a_splits(len(F), J).items():
    wins[f"{d} train"] = len(tr); wins[f"{d} test"] = len(te)
yb = design_b_years(DATES, J)
wins["B first train (to 1994)"] = len(yb[0][1]); wins["B last train (to 2023)"] = len(yb[-1][1]); wins["B OOS 1995-2024"] = sum(len(t) for _, _, t in yb)
rows = []
for w, T in wins.items():
    r = {"window": w, "months": T}
    for j in range(1, J + 1):
        r[f"d{j} ({2**j}-{2**(j+1)}m)"] = f"{T/2**(j+1):.1f}-{T/2**j:.1f}"
    r[f"pi{J} (>{2**(J+1)}m)"] = f"<{T/2**(J+1):.1f}"
    rows.append(r)
pd.DataFrame(rows).to_csv("results/independent_cycles.csv", index=False)
print(share.round(3)); print(theme.round(2)); print(pd.DataFrame(rows).to_string())
