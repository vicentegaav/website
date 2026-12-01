"""Download JKP US monthly vw_cap factor returns (public S3 bucket behind jkpfactors.com) and the
factor -> theme cluster labels (bkelly-lab/ReplicationCrisis). Skips files that already exist."""
import io, zipfile, urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FACT = "https://jkpfactors.s3.amazonaws.com/public/%5Busa%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bvw_cap%5D.zip"
CLUS = "https://raw.githubusercontent.com/bkelly-lab/ReplicationCrisis/master/GlobalFactors/Cluster%20Labels.csv"

RAW.mkdir(parents=True, exist_ok=True)
if not (RAW / "[usa]_[all_factors]_[monthly]_[vw_cap].csv").exists():
    zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(FACT).read())).extractall(RAW)
if not (RAW / "cluster_labels.csv").exists():
    (RAW / "cluster_labels.csv").write_bytes(urllib.request.urlopen(CLUS).read())
print(sorted(p.name for p in RAW.iterdir()))
