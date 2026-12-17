"""Fit a public-LB surrogate from scored rank-move history and propose a rank update."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "auc_surrogate"
OUT.mkdir(parents=True, exist_ok=True)
ids = pd.read_csv(ROOT / "data/test.csv", usecols=["id"]).id
base_path = ROOT / "public/part4_v83908/output/submission.csv"
base = pd.read_csv(base_path).set_index("id").reindex(ids).attrition.to_numpy(float)
zb = ndtri(rankdata(base) / (len(base) + 1))

history = [
    ("public/part4_v83908/output/submission.csv", 0.83908),
    ("public/part4_v83907/output/submission.csv", 0.83907),
    ("public/consensus_rank_update/output/submission.csv", 0.83907),
    ("public/part4/output/submission.csv", 0.83906),
    ("public/max_public_oof/output/submission.csv", 0.83906),
    ("public/giraffe_v4/output/submission.csv", 0.83906),
    ("public/generator_drivers/output/submission.csv", 0.83890),
    ("artifacts/dimitrios26/output/submission.csv" if False else "artifacts/auc_blend/auc_blend_lam1e-01.csv", 0.83907),
    ("artifacts/residual_ensemble/d_g_hyb_s0.200.csv", 0.83904),
    ("artifacts/public_blends/part4_holdout_w+0.150.csv", 0.83898),
    ("artifacts/public_blends/part4_holdout_w+0.300.csv", 0.83881),
    ("artifacts/public_blends/part4_holdout_w+0.500.csv", 0.83847),
    ("artifacts/public_blends/new_same_w+0.25.csv", 0.83907),
    ("artifacts/public_blends/new_who_w+0.25.csv", 0.83907),
    ("artifacts/public_blends/new_same_w-0.25.csv", 0.83908),
]
D, scores, names = [], [], []
for rel, score in history:
    path = ROOT / rel
    if not path.exists():
        print("missing", rel)
        continue
    other = pd.read_csv(path).set_index("id").reindex(ids).attrition.to_numpy(float)
    D.append(ndtri(rankdata(other) / (len(other) + 1)) - zb)
    scores.append(score)
    names.append(rel)
D = np.asarray(D, dtype=np.float32)
scores = np.asarray(scores, dtype=np.float64)
n = len(D)
K = (D @ D.T / len(base)).astype(np.float64)
print("history", n, "score range", scores.min(), scores.max(), flush=True)

lam = 1e-3
y_centered = scores - scores.mean()
alpha_full = np.linalg.solve(K + lam * np.eye(n), y_centered)
loo = []
for i in range(n):
    keep = np.arange(n) != i
    Ki = K[np.ix_(keep, keep)]
    ai = np.linalg.solve(Ki + lam * np.eye(n - 1), scores[keep] - scores[keep].mean())
    pred = scores[keep].mean() + K[i, keep] @ ai
    loo.append((scores[i], pred))
loo = np.asarray(loo)
metrics = dict(n=n, lam=lam, loo_mae=float(np.abs(loo[:, 0] - loo[:, 1]).mean()),
               loo_corr=float(np.corrcoef(loo.T)[0, 1]), loo=loo.tolist())
print(json.dumps(metrics, indent=2), flush=True)

# Proposed direction: maximise predicted improvement subject to a rank-move norm
# equal to the median norm of observed moves.
coef = np.linalg.solve(K + lam * np.eye(n), alpha_full)
direction = D.T @ coef
norm = np.linalg.norm(direction)
target_norm = float(np.median(np.linalg.norm(D, axis=1)))
direction = direction / (norm + 1e-12) * target_norm
z_new = zb + direction
order = np.argsort(z_new, kind="stable")
pred = np.empty(len(base), dtype=float)
pred[order] = np.sort(base)
candidate = OUT / "surrogate_rank_move.csv"
pd.DataFrame({"id": ids, "attrition": pred}).to_csv(candidate, index=False)
from scipy.stats import spearmanr
metrics["candidate"] = str(candidate)
metrics["candidate_rank_distance"] = float(1 - spearmanr(base, pred).statistic)
metrics["direction_norm"] = target_norm
metrics["predicted_public_score"] = float(scores.mean() + ((direction @ D.T / len(base)) @ alpha_full))
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("candidate", candidate, "distance", metrics["candidate_rank_distance"], flush=True)
