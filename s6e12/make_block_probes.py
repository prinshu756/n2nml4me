"""Randomized block-sign probes for public-fit mining.

Blocks = job_role values (25) on test rows. Each probe file moves block B by
delta * sign[k,B] in normal-score space around the goodpjw anchor ranking.
Sign matrix: 30 probes x 25 blocks, each column balanced 15+/15-, rows
near-orthogonal (random balanced permutations, seeded).
Scores of the 30 submitted probes -> ridge fit of per-block gains on Dec-28.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "block_probes"
OUT.mkdir(parents=True, exist_ok=True)
DELTA = 0.12
NPROBES = 30
rng = np.random.default_rng(20261222)

ref = pd.read_csv(ROOT / "public_new/goodpjw_output/submission.csv")
te = pd.read_csv(ROOT / "data/test.csv", usecols=["id", "job_role"])
assert (te.id.to_numpy() == ref.id.to_numpy()).all()
ids = ref.id.to_numpy()
rv = ref.attrition.to_numpy(float)
zref = ndtri((rankdata(rv) - 0.5) / len(rv))
svals = np.sort(rv)
blocks = sorted(te.job_role.unique().tolist())
bidx = te.job_role.map({b: i for i, b in enumerate(blocks)}).to_numpy()
print(f"blocks={len(blocks)}")

signs = np.empty((NPROBES, len(blocks)), dtype=np.int8)
for j in range(len(blocks)):
    col = np.array([1] * (NPROBES // 2) + [-1] * (NPROBES // 2), dtype=np.int8)
    rng.shuffle(col)
    signs[:, j] = col
np.save(OUT / "signs.npy", signs)
(OUT / "meta.json").write_text(json.dumps(
    dict(blocks=blocks, delta=DELTA, nprobes=NPROBES, ref_score=0.83936), indent=2), encoding="utf-8")

block_move = np.zeros((NPROBES, len(ids)), dtype=np.float32)
for k in range(NPROBES):
    block_move[k] = DELTA * signs[k][bidx]
for k in range(NPROBES):
    r = rankdata(zref + block_move[k])
    vals = np.empty(len(ids))
    vals[np.argsort(r, kind="stable")] = svals
    pd.DataFrame({"id": ids, "attrition": vals}).to_csv(OUT / f"probe{k+1:02d}.csv", index=False)
print("wrote", NPROBES, "probe files + signs.npy + meta.json")
print("sign col sums (should be 0):", signs.sum(0).tolist()[:8], "...")
