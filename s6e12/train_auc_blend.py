"""Nested direct-AUC linear residual blending over public OOF members."""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
train = pd.read_csv(ROOT / "data/train.csv", usecols=["id", "attrition"])
test_ids = pd.read_csv(ROOT / "data/test.csv", usecols=["id"]).id
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()
anchor = pd.read_csv(ROOT / "public/series_artifacts/part4_stack_p4_oof.csv").set_index("id").reindex(train.id).oof.to_numpy(float)
anchor_test = pd.read_csv(ROOT / "public/part4/output/submission_stack_p4.csv").set_index("id").reindex(test_ids).attrition.to_numpy(float)
final_test = pd.read_csv(ROOT / "public/part4_v83907/output/submission.csv").set_index("id").reindex(test_ids).attrition.to_numpy(float)


def nz(x):
    return ndtri((rankdata(x, method="average") - 0.5) / len(x))


def remap(values, reference):
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values), dtype=float)
    out[order] = np.sort(reference)
    return out


za, zat, zfinal = nz(anchor), nz(anchor_test), nz(final_test)
d_oof = pd.read_parquet(ROOT / "public/dimitrios26/output/oof_predictions.parquet").set_index("id").reindex(train.id)
d_test = pd.read_parquet(ROOT / "public/dimitrios26/output/test_predictions.parquet").set_index("id").reindex(test_ids)
O, T = {}, {}
for m in ["m038_r1b_hybrid_rev_ema", "m037_r1b_fast_d192_ema", "m028_r1b_causal_perm4", "m031_r1b_gru", "m034_r1b_lstm", "m018_r1b_causal", "m016_xgb_b4_bin4096_npt5", "m022_lgbm_b4_d2_bin4096"]:
    O[m] = nz(d_oof[m].to_numpy(float)) - za
    T[m] = nz(d_test[m].to_numpy(float)) - zat
gir = ROOT / "public/giraffe_bank"
for m in ["giraffe_hybgen1m_fieldllr", "giraffe_hybgen1m_mean", "giraffe_hybgen1m_drv_desc", "giraffe_clean_reslgb43", "giraffe_clean_glm94", "giraffe_v4_pure_nonneg", "giraffe_adacausal10_fieldllr"]:
    O[m] = nz(np.load(gir / f"{m}_oof.npy").astype(float)) - za
    T[m] = nz(np.load(gir / f"{m}_test.npy").astype(float)) - zat
names = list(O)
X = np.column_stack([O[m] for m in names]).astype(np.float64)
Xt = np.column_stack([T[m] for m in names]).astype(np.float64)
scale = X.std(axis=0) + 1e-8
X /= scale
Xt /= scale
print("members", names, flush=True)


def fit_pairs(indices, n_pairs, lam, seed):
    rng = np.random.default_rng(seed)
    yi = y[indices]
    pos = indices[yi == 1]
    neg = indices[yi == 0]
    p = rng.choice(pos, n_pairs, replace=True)
    n = rng.choice(neg, n_pairs, replace=True)
    base = za[p] - za[n]
    D = X[p] - X[n]
    calls = [0]
    def objective(w):
        margin = base + D @ w
        loss = np.logaddexp(0, -margin).mean() + 0.5 * lam * np.dot(w, w)
        sig = expit(-margin)
        grad = -(D.T @ sig) / n_pairs + lam * w
        calls[0] += 1
        return loss, grad
    result = minimize(objective, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                      bounds=[(0, 2)] * X.shape[1], options={"maxiter": 150, "ftol": 1e-10, "gtol": 1e-7})
    return result.x, result.fun, calls[0]


lambdas = [1e-4, 1e-3, 1e-2, 1e-1]
seeds = [42, 7, 2026]
rows = []
start = time.time()
for seed in seeds:
    for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
        for lam in lambdas:
            w, loss, calls = fit_pairs(a, 300_000, lam, 100000 * seed + fold)
            auc = roc_auc_score(y[b], za[b] + X[b] @ w)
            base_auc = roc_auc_score(y[b], za[b])
            rows.append(dict(seed=seed, fold=fold, lam=lam, auc=auc, base_auc=base_auc, delta=auc-base_auc, loss=loss, calls=calls, nonzero=int((w>1e-6).sum())))
            print(rows[-1], f"elapsed={time.time()-start:.0f}s", flush=True)
report = pd.DataFrame(rows)
report.to_csv(ROOT / "artifacts/auc_blend_nested.csv", index=False)
summary = report.groupby("lam").agg(mean_auc=("auc", "mean"), mean_delta=("delta", "mean"), min_delta=("delta", "min"), positive=("delta", lambda x: int((x>0).sum()))).reset_index()
print("SUMMARY", summary.to_string(index=False), flush=True)

out = ROOT / "artifacts/auc_blend"
out.mkdir(parents=True, exist_ok=True)
manifest = []
for lam in lambdas:
    w, loss, calls = fit_pairs(np.arange(len(y)), 1_000_000, lam, 98765)
    auc = roc_auc_score(y, za + X @ w)
    pred = remap(zfinal + Xt @ w, final_test)
    filename = f"auc_blend_lam{lam:.0e}.csv"
    pd.DataFrame({"id": test_ids, "attrition": pred}).to_csv(out / filename, index=False)
    weights = {m: float(v) for m, v in zip(names, w)}
    item = dict(file=filename, lam=lam, full_oof_auc=auc, full_oof_delta=auc-roc_auc_score(y, za), loss=loss, calls=calls, weights=weights)
    manifest.append(item)
    print("FULL", json.dumps(item), flush=True)
(out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
summary.to_csv(out / "nested_summary.csv", index=False)
