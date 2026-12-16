"""Rank-space blends of the best anchor and the diverse public holdout model."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/public_blends"
OUT.mkdir(parents=True, exist_ok=True)
test_ids = pd.read_csv(ROOT / "data/test.csv", usecols=["id"]).id
base = pd.read_csv(ROOT / "public/part4_v83907/output/submission.csv").set_index("id").reindex(test_ids).attrition.to_numpy(float)
challenger = pd.read_csv(ROOT / "public/holdout_blend/output/submission.csv").set_index("id").reindex(test_ids).attrition.to_numpy(float)
assert np.array_equal(np.sort(base), np.sort(base))
assert len(base) == len(challenger) == len(test_ids)

zb = ndtri(rankdata(base) / (len(base) + 1))
zc = ndtri(rankdata(challenger) / (len(challenger) + 1))
values = np.sort(base)
for w in [-0.15, -0.075, 0.05, 0.15, 0.3, 0.5]:
    z = (1 - w) * zb + w * zc
    order = np.argsort(z, kind="stable")
    pred = np.empty(len(z), dtype=float)
    pred[order] = values
    assert np.array_equal(np.sort(pred), values)
    name = f"part4_holdout_w{w:+.3f}.csv"
    pd.DataFrame({"id": test_ids, "attrition": pred}).to_csv(OUT / name, index=False)
    from scipy.stats import spearmanr
    print(name, "rank distance to anchor", 1 - spearmanr(base, pred).statistic)
