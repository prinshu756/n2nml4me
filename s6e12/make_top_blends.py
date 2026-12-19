"""Rank blends of the top-scoring submitted files (denpugovkin/realvishesh/curvature family)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "top_blends"
OUT.mkdir(parents=True, exist_ok=True)
ids = pd.read_csv(ROOT / "data/test.csv", usecols=["id"]).id
paths = {
    "denp": ROOT / "public/denpugovkin_83915/output/submission.csv",
    "real": ROOT / "public/realvishesh_83914/output/submission.csv",
    "curv_same": ROOT / "public/curv_same_83913/output/submission.csv",
    "inranks": ROOT / "public/in_ranks_trust/output/submission.csv",
    "nina": ROOT / "public/nina_blend3/output/submission.csv",
    "curv": ROOT / "public/omralinov_ranking_curvature/output/submission.csv",
}
data = {k: pd.read_csv(p).set_index("id").reindex(ids).attrition.to_numpy(float) for k, p in paths.items()}
base_values = np.sort(data["denp"])


def z(x):
    return ndtri(rankdata(x) / (len(x) + 1))


Z = {k: z(v) for k, v in data.items()}
for name in Z:
    print(name, "dist to denp", 1 - spearmanr(data["denp"], data[name]).statistic)

combos = {
    "top3_equal": {"denp": 1/3, "real": 1/3, "curv": 1/3},
    "top6_equal": {k: 1/6 for k in paths},
    "denp_real": {"denp": 0.5, "real": 0.5},
    "weighted_521": {"denp": 0.5, "real": 0.25, "curv": 0.25},
    "denp_heavy": {"denp": 0.7, "real": 0.15, "curv": 0.15},
}
for name, weights in combos.items():
    zz = sum(w * Z[k] for k, w in weights.items())
    order = np.argsort(zz, kind="stable")
    pred = np.empty(len(zz), dtype=float)
    pred[order] = base_values
    target = OUT / f"{name}.csv"
    pd.DataFrame({"id": ids, "attrition": pred}).to_csv(target, index=False)
    print(target.name, "dist to denp", 1 - spearmanr(data["denp"], pred).statistic)
