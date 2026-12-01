"""Run Designs A (fwd/rev) and B (expanding, annual re-estimation from 1995) for J in {6,4,5,7},
k in {5,10,20,50,full}. Saves results/main.pkl."""
import sys, pickle, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_panel
from src.pipeline import default_specs, run_split, design_a_splits, design_b_years

KS = [5, 10, 20, 50, "full"]
JS = [6, 4, 5, 7]
P, DROPPED = load_panel()
F, DATES = P.values, P.index


def task(args):
    J, design, k, year, train, test = args
    specs = default_specs(J)
    r = run_split(F, train, test, k, specs, keep_cv=(J == 6))
    return (J, design, k, year), dict(res=r, test=test, train_end=int(train[-1]))


def main():
    tasks = []
    for J in JS:
        for d, (tr, te) in design_a_splits(len(F), J).items():
            for k in KS:
                tasks.append((J, d, k, None, tr, te))
        for (y, tr, te) in design_b_years(DATES, J):
            for k in KS:
                tasks.append((J, "B", k, y, tr, te))
    t0 = time.time()
    with Pool(4) as pool:
        out = dict(pool.imap_unordered(task, tasks, chunksize=2))
    print(f"{len(tasks)} tasks in {time.time()-t0:.0f}s")
    Path("results").mkdir(exist_ok=True)
    with open("results/main.pkl", "wb") as fh:
        pickle.dump(dict(out=out, dates=DATES, names=list(P.columns), dropped=DROPPED), fh)


if __name__ == "__main__":
    main()
