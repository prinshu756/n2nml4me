"""Rank blends of the 0.83911 curvature artifact with the anchor/super-bank candidates."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "public_blends"
OUT.mkdir(parents=True, exist_ok=True)
ids = pd.read_csv(ROOT / "data/test.csv", usecols=["id"]).id
paths = {
    "curv": ROOT / "public/omralinov_ranking_curvature/output/submission.csv",
    "dariush": ROOT / "artifacts/dariush_super_stack/dariush_blend_w0.500.csv",
    "anchor": ROOT / "public/part4_v83908/output/submission.csv",
    "same": ROOT / "public/same_pipeline_contrasts/output/submission.csv",
}
data = {k: pd.read_csv(p).set_index("id").reindex(ids).attrition.to_numpy(float) for k, p in paths.items()}
base = data["curv"]
values = np.sort(base)
z_base = ndtri(rankdata(base) / (len(base) + 1))
for name, values_other in data.items():
    if name == "curv":
        continue
    print(name, "rank distance", 1 - spearmanr(base, values_other).statistic)
    z_other = ndtri(rankdata(values_other) / (len(values_other) + 1))
    for w in [0.15, 0.3, 0.5]:
        z = (1 - w) * z_base + w * z_other
        order = np.argsort(z, kind="stable")
        pred = np.empty(len(z), dtype=float)
        pred[order] = values
        target = OUT / f"curv_{name}_w{w:.2f}.csv"
        pd.DataFrame({"id": ids, "attrition": pred}).to_csv(target, index=False)
        print(target.name)
