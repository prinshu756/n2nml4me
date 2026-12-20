"""Tuned ensemble meta-model over saved OOF banks. Saves weights + candidates.

Meta learners tuned with RandomizedSearchCV (shared 5-fold split):
- LogisticRegression (C search)
- LightGBM (num_leaves/lr/reg_lambda/min_child search)
- Dirichlet random weight search over rank-space blends
Best-by-CV candidate is saved with full weights in weights.json.
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from scipy.stats import loguniform, randint

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "ensemble_tuned"
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data"
T0 = time.time()

train = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
test = pd.read_csv(DATA / "test.csv", usecols=["id"])
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()


def z(x):
    return ndtri(rankdata(x) / (len(x) + 1))


def load_oof_test(oof_src, test_src, oof_col=None, test_col=None):
    if oof_col:
        o = pd.read_parquet(oof_src).set_index("id").reindex(train.id)[oof_col].to_numpy(float)
        t = pd.read_parquet(test_src).set_index("id").reindex(test.id)[test_col].to_numpy(float)
    elif str(oof_src).endswith(".csv"):
        o = pd.read_csv(oof_src).set_index("id").reindex(train.id).oof.to_numpy(float)
        t = pd.read_csv(test_src).set_index("id").reindex(test.id).attrition.to_numpy(float)
    else:
        o = np.load(oof_src)
        t = np.load(test_src)
    return z(o).astype(np.float32), z(t).astype(np.float32)


sources = {
    "anchor": (ROOT / "public/series_artifacts/part4_stack_p4_oof.csv", ROOT / "public/part4/output/submission_stack_p4.csv", None, None),
    "bank390": (OUT.parent / "dariush_super_stack/oof.npy", OUT.parent / "dariush_super_stack/test.npy", None, None),
    "denp_v33": (ROOT / "public/denpugovkin_83915/output/oof.parquet", ROOT / "public/denpugovkin_83915/output/test_predictions.parquet", "Part4_v33", "Part4_v33"),
    "hybrid": (ROOT / "artifacts/hybrid_gentf_v1/oof.npy", ROOT / "artifacts/hybrid_gentf_v1/test.npy", None, None),
    "xgb10": (ROOT / "kaggle_xgb_cpu/output_v3/xgb_te10/oof.npy", ROOT / "kaggle_xgb_cpu/output_v3/xgb_te10/test.npy", None, None),
    "struct": (ROOT / "artifacts/struct_lgb_v1/oof.npy", ROOT / "artifacts/struct_lgb_v1/test_mean.npy", None, None),
}
names = list(sources)
Zcols, Tcols = [], []
for n in names:
    zo, zt = load_oof_test(*sources[n])
    Zcols.append(zo)
    Tcols.append(zt)
    print(n, "AUC", roc_auc_score(y, zo), flush=True)
Z = np.column_stack(Zcols)
ZT = np.column_stack(Tcols)
mu, sd = Z.mean(0), Z.std(0) + 1e-8
Zs = ((Z - mu) / sd).astype(np.float32)
ZTs = ((ZT - mu) / sd).astype(np.float32)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
base_blend_oof = 0.5 * Z[:, 0] + 0.5 * Z[:, 1]
base_auc = roc_auc_score(y, base_blend_oof)
print(f"base anchor+bank blend AUC {base_auc:.8f}", flush=True)

results = {}

# 1) Logistic regression meta with random search over C
lr_search = RandomizedSearchCV(
    LogisticRegression(max_iter=2000, solver="lbfgs"),
    param_distributions={"C": loguniform(1e-3, 1e2)},
    n_iter=24, scoring="roc_auc", cv=cv, random_state=7, n_jobs=8, refit=True,
)
lr_search.fit(Zs, y)
lr_cv = float(lr_search.best_score_)
results["logreg"] = dict(cv_auc=lr_cv, best_params={k: float(v) for k, v in lr_search.best_params_.items()})
print("logreg best", results["logreg"], flush=True)

# 2) LightGBM meta with random search
lgb_search = RandomizedSearchCV(
    lgb.LGBMClassifier(objective="binary", n_estimators=300, verbosity=-1, n_jobs=8, random_state=7),
    param_distributions={
        "num_leaves": randint(3, 32),
        "learning_rate": loguniform(0.005, 0.1),
        "reg_lambda": loguniform(0.1, 100),
        "min_child_samples": randint(100, 1500),
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.5, 0.7, 1.0],
    },
    n_iter=12, scoring="roc_auc", cv=cv, random_state=11, n_jobs=4, refit=True,
)
lgb_search.fit(Zs, y)
lgb_cv = float(lgb_search.best_score_)
results["lightgbm"] = dict(cv_auc=lgb_cv, best_params={k: (float(v) if isinstance(v, float) else int(v)) for k, v in lgb_search.best_params_.items()})
print("lightgbm best", results["lightgbm"], flush=True)

# 3) Dirichlet random weight search (rank-space simplex, shared-fold CV mean AUC)
rng = np.random.default_rng(123)
folds_idx = [b for _, b in cv.split(Z, y)]
best_w, best_score = None, -1.0
for _ in range(3000):
    w = rng.dirichlet(np.ones(Z.shape[1]) * 0.7)
    score = Z @ w
    fold_aucs = [roc_auc_score(y[b], score[b]) for b in folds_idx]
    mean_auc = float(np.mean(fold_aucs))
    if mean_auc > best_score:
        best_score, best_w = mean_auc, w
results["dirichlet"] = dict(cv_auc=float(best_score), weights={n: float(w) for n, w in zip(names, best_w)})
print("dirichlet best", results["dirichlet"], flush=True)

# Pick overall best by CV
best_kind = max(results, key=lambda k: results[k]["cv_auc"])
print("overall best", best_kind, results[best_kind]["cv_auc"], "vs base", base_auc, flush=True)

# Save weights for every meta model (so no score is lost)
weights_doc = dict(
    features=names, scaler_mean=mu.tolist(), scaler_std=sd.tolist(),
    base_blend_auc=float(base_auc), results=results, selected=best_kind,
    logreg_coef=dict(zip(names, lr_search.best_estimator_.coef_[0].tolist())),
    logreg_intercept=float(lr_search.best_estimator_.intercept_[0]),
    dirichlet_weights={n: float(w) for n, w in zip(names, best_w)},
)
(OUT / "weights.json").write_text(json.dumps(weights_doc, indent=2), encoding="utf-8")
lgb_search.best_estimator_.booster_.save_model(str(OUT / "lightgbm_meta.txt"))
print("weights saved", flush=True)

# Candidate test files for each meta model (rank-remapped onto denpugovkin values)
final_test = pd.read_csv(ROOT / "public/denpugovkin_83915/output/submission.csv").set_index("id").reindex(test.id).attrition.to_numpy(float)
vals = np.sort(final_test)


def remap(score):
    order = np.argsort(score, kind="stable")
    out = np.empty(len(score), dtype=float)
    out[order] = vals
    return out


candidates = {
    "c_logreg": lr_search.best_estimator_.decision_function(ZTs),
    "c_lgbm": lgb_search.best_estimator_.predict_proba(ZTs)[:, 1],
    "c_dirichlet": ZT @ best_w,
}
for cname, score in candidates.items():
    cv_auc = {"c_logreg": lr_cv, "c_lgbm": lgb_cv, "c_dirichlet": float(best_score)}[cname]
    if cv_auc > base_auc + 1e-6:
        pd.DataFrame({"id": test.id, "attrition": remap(score)}).to_csv(OUT / f"{cname}.csv", index=False)
        print("candidate", cname, cv_auc, flush=True)
    else:
        print("skip candidate (no CV gain)", cname, cv_auc, flush=True)
print(f"DONE elapsed={time.time()-T0:.0f}s", flush=True)
