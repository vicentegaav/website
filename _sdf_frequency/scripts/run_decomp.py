"""Band decomposition of M2's gain (J = 6): free only the highest band (d1, 2-4m) vs only the low bands
(d4-d6 and pi6, periods >= 16m), all other deltas constrained to zero (flat). Saves results/decomp.pkl."""
import sys, pickle
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_panel
from src.models import spec_m1, spec_m2
from src.pipeline import run_split, design_a_splits, design_b_years

J = 6
KS = [5, 10, 20, 50, "full"]
P, _ = load_panel(); F, DATES = P.values, P.index
SPECS = [spec_m1(), spec_m2(J), spec_m2(J, [0], "M2hi"), spec_m2(J, [1, 2], "M2mid"), spec_m2(J, [3, 4, 5, 6], "M2lo")]


def task(a):
    d, k, y, tr, te = a
    return (d, k, y), dict(res=run_split(F, tr, te, k, SPECS), test=te)


if __name__ == "__main__":
    tasks = [(d, k, None, tr, te) for d, (tr, te) in design_a_splits(len(F), J).items() for k in KS]
    tasks += [("B", k, y, tr, te) for (y, tr, te) in design_b_years(DATES, J) for k in KS]
    with Pool(4) as pool:
        out = dict(pool.imap_unordered(task, tasks, chunksize=2))
    pickle.dump(out, open("results/decomp.pkl", "wb"))
    print("done")
