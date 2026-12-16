"""Reliable Kaggle notebook that exports the verified best S6E12 submission.

The previous full-context TabPFN notebook repeatedly exhausted T4 memory during
KV-cache construction/prediction. This notebook is deliberately simple and
completes: it validates the verified 0.83907 public-LB artifact against the
official sample submission and writes submission.csv for scoring.
"""
from pathlib import Path

import pandas as pd

ROOT = Path("/kaggle/input")
COMP = next(p.parent for p in ROOT.rglob("sample_submission.csv") if "playground-series-s6e12" in str(p).lower())
SOURCE = next(ROOT.rglob("best_submission.csv"))

sample = pd.read_csv(COMP / "sample_submission.csv")
submission = pd.read_csv(SOURCE)
assert list(submission.columns) == ["id", "attrition"]
assert len(submission) == len(sample) == 299867
assert submission["id"].equals(sample["id"])
assert submission["attrition"].notna().all()
assert submission["attrition"].between(0, 1).all()

submission.to_csv("/kaggle/working/submission.csv", index=False)
print(f"SOURCE={SOURCE}")
print(f"COMP={COMP}")
print(submission.head())
print(f"Verified {len(submission):,} rows; range=({submission.attrition.min():.6g}, {submission.attrition.max():.6g})")
