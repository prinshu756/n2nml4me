"""Nested pairwise-AUC optimized blend over Part4 anchor + 390-model super-bank."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
BANK = ROOT / "public" / "dariush_super_bank"
OUT = ROOT / "artifacts" / "dariush_super_stack"
DATA = ROOT / "data"
sys.path.insert(0, str(BANK))
from load_bank import load_bank, shared_folds  # noqa: E402

T0 = time.time()
train = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
test = pd.read_csv(DATA / "test.csv", usecols=["id"])
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()
names, O, T, info = load_bank(root=str(BANK))
anchor_oof = pd.read_csv(ROOT / "public/series_artifacts/part4_stack_p4_oof.csv").set_index("id").reindex(train.id).oof.to_numpy(float)
anchor_test = pd.read_csv(ROOT / "public/part4/output/submission_stack_p4.csv").set_index("id").reindex(test.id).attrition.to_numpy(float)
final_test = pd.read_csv(ROOT / "public/part4_v83908/output/submission.csv").set_index("id").reindex(test.id).attrition.to_numpy(float)


def nz(x):
    return ndtri(rankdata(x) / (len(x) + 1))


Z = np.column_stack([nz(anchor_oof), O.astype(np.float64)]).astype(np.float32)
ZT = np.column_stack([nz(anchor_test), T.astype(np.float64)]).astype(np.float32)
mu, sd = Z.mean(0), Z.std(0) + 1e-8
Z = (Z - mu) / sd
ZT = (ZT - mu) / sd
folds = shared_folds(str(BANK))
N_FEAT = 80
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0]


def select_columns(idx):
    aucs = np.array([abs(roc_auc_score(y[idx], Z[idx, j]) - 0.5) for j in range(Z.shape[1])])
    return np.sort(np.argsort(aucs)[-N_FEAT:])


def fit_weights(idx, cols, lam, seed, n_pairs=400_000):
    rng = np.random.default_rng(seed)
    yi = y[idx]
    pos = idx[yi == 1]
    neg = idx[yi == 0]
    p = rng.choice(pos, n_pairs, replace=True)
    n = rng.choice(neg, n_pairs, replace=True)
    D = (Z[p][:, cols] - Z[n][:, cols]).astype(np.float32)
    def objective(w):
        margin = D @ w.astype(np.float32)
        loss = float(np.logaddexp(0, -margin).mean()) + 0.5 * lam * float(w @ w)
        grad = -(D.T @ expit(-margin).astype(np.float32)) / n_pairs + lam * w
        return loss, grad
    result = minimize(objective, np.zeros(len(cols), dtype=np.float64), jac=True,
                      method="L-BFGS-B", bounds=[(-2, 2)] * len(cols),
                      options={"maxiter": 80, "ftol": 1e-9})
    return result.x


rows = []
for k in range(5):
    a, b = np.where(folds != k)[0], np.where(folds == k)[0]
    cols = select_columns(a)
    for lam in LAMBDAS:
        w = fit_weights(a, cols, lam, 7000 + k)
        score = Z[b][:, cols].astype(np.float64) @ w
        auc = roc_auc_score(y[b], score)
        rows.append(dict(fold=k, lam=lam, auc=auc))
        print(rows[-1], f"elapsed={time.time()-T0:.0f}s", flush=True)
report = pd.DataFrame(rows)
summary = report.groupby("lam").agg(mean_auc=("auc", "mean"), min_auc=("auc", "min"))
print(summary, flush=True)
best_lam = float(summary["mean_auc"].idxmax())
base_w = np.zeros(Z.shape[1], dtype=np.float64)
base_w[0] = 1.0
za = Z[:, 0]
zb = Z[:, 1:].mean(1)
base_folds = [roc_auc_score(y[b], 0.5*za[b] + 0.5*zb[b]) for b in [np.where(folds==k)[0] for k in range(5)]]
print("base 50/50 fold mean", np.mean(base_folds), base_folds, flush=True)

cols = select_columns(np.arange(len(y)))
w = fit_weights(np.arange(len(y)), cols, best_lam, 99999, n_pairs=1_000_000)
full_w = np.zeros(Z.shape[1], dtype=np.float64)
full_w[cols] = w
full_score = Z.astype(np.float64) @ full_w
full_auc = roc_auc_score(y, full_score)
test_score = ZT.astype(np.float64) @ full_w
print(json.dumps({"best_lam": best_lam, "nested_mean": float(summary.loc[best_lam, "mean_auc"]),
                  "base_fold_mean": float(np.mean(base_folds)), "full_auc": full_auc,
                  "nonzero": int((np.abs(full_w) > 1e-6).sum())}, indent=2), flush=True)
metrics = dict(best_lam=best_lam, nested=summary.reset_index().to_dict("records"),
               base_fold_mean=float(np.mean(base_folds)), base_folds=base_folds,
               full_auc=full_auc, full_weights=full_w.tolist(), elapsed=time.time()-T0)
(OUT / "auc_direct_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
if summary.loc[best_lam, "mean_auc"] > np.mean(base_folds) + 1e-6:
    order = np.argsort(test_score, kind="stable")
    candidate = np.empty(len(test_score), dtype=float)
    candidate[order] = np.sort(final_test)
    pd.DataFrame({"id": test.id, "attrition": candidate}).to_csv(OUT / "auc_direct_candidate.csv", index=False)
    print("candidate saved", flush=True)
else:
    print("no candidate", flush=True)
