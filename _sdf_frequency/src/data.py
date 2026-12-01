"""Load the JKP US monthly capped value-weighted factor panel and theme (cluster) labels."""
from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FACTOR_FILE = RAW / "[usa]_[all_factors]_[monthly]_[vw_cap].csv"
CLUSTER_FILE = RAW / "cluster_labels.csv"
SAMPLE_START = "1963-07-01"


def load_long():
    d = pd.read_csv(FACTOR_FILE, parse_dates=["date"])
    assert set(d["location"]) == {"usa"} and set(d["freq"]) == {"monthly"} and set(d["weighting"]) == {"vw_cap"}
    return d


def load_panel(start=SAMPLE_START):
    """Wide T x K panel of factor returns. Factors with any missing month after `start` are dropped.

    Returns (panel, dropped_names)."""
    d = load_long()
    w = d.pivot(index="date", columns="name", values="ret").sort_index()
    w = w.loc[start:]
    keep = w.columns[w.notna().all()]
    dropped = sorted(set(w.columns) - set(keep))
    return w[keep].astype(float), dropped


def load_clusters():
    c = pd.read_csv(CLUSTER_FILE)
    return c.set_index("characteristic")["cluster"]
