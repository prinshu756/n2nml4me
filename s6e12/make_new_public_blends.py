"""Rank-space blends of the updated 0.83908 anchor with other public 0.83907 stacks."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "public_blends"
OUT.mkdir(parents=True, exist_ok=True)
base = pd.read_csv(ROOT / "public/part4_v83908/output/submission.csv")
ids = base.id.to_numpy()
values = base.attrition.to_numpy(float)
z_base = ndtri(rankdata(values) / (len(values) + 1))
challengers = {
    "same": ROOT / "public/same_pipeline_contrasts/output/submission.csv",
    "who": ROOT / "public/who_carries_stack/output/submission.csv",
    "old": ROOT / "public/part4_v83907/output/submission.csv",
}
for name, path in challengers.items():
    other = pd.read_csv(path)
    assert np.array_equal(other.id.to_numpy(), ids)
    other_values = other.attrition.to_numpy(float)
    print(name, "rank distance", 1 - spearmanr(values, other_values).statistic)
    z_other = ndtri(rankdata(other_values) / (len(other_values) + 1))
    for weight in [-0.25, 0.25, 0.5]:
        z = (1 - weight) * z_base + weight * z_other
        order = np.argsort(z, kind="stable")
        pred = np.empty(len(z), dtype=float)
        pred[order] = np.sort(values)
        target = OUT / f"new_{name}_w{weight:+.2f}.csv"
        pd.DataFrame({"id": ids, "attrition": pred}).to_csv(target, index=False)
        print(target.name)
