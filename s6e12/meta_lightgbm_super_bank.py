"""Nested-CV nonlinear LightGBM meta-model over the 390-model OOF super-bank."""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "dariush_super_stack"
BANK = ROOT / "public" / "dariush_super_bank"
DATA = ROOT / "data"
sys.path.insert(0, str(BANK))
from load_bank import shared_folds  # noqa: E402

T0 = time.time()
train = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
test = pd.read_csv(DATA / "test.csv", usecols=["id"])
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()
folds = shared_folds(str(BANK))
bank_oof = np.load(OUT / "oof.npy")
bank_test = np.load(OUT / "test.npy")
anchor_oof = pd.read_csv(ROOT / "public/series_artifacts/part4_stack_p4_oof.csv").set_index("id").reindex(train.id).oof.to_numpy(float)
anchor_test = pd.read_csv(ROOT / "public/part4/output/submission_stack_p4.csv").set_index("id").reindex(test.id).attrition.to_numpy(float)
final_test = pd.read_csv(ROOT / "public/part4_v83908/output/submission.csv").set_index("id").reindex(test.id).attrition.to_numpy(float)


def z(x):
    return ndtri(rankdata(x) / (len(x) + 1))


X = np.column_stack([bank_oof, z(anchor_oof)]).astype(np.float32)
Xt = np.column_stack([bank_test, z(anchor_test)]).astype(np.float32)
mu, sd = X.mean(0), X.std(0) + 1e-8
X = (X - mu) / sd
Xt = (Xt - mu) / sd
params = dict(objective="binary", learning_rate=0.02, num_leaves=7, min_child_samples=800,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
              n_estimators=4000, verbosity=-1, n_jobs=8, random_state=2026)
oof = np.zeros(len(y))
pred = np.zeros(len(test))
iters = []
fold_auc = []
for k in range(5):
    t0 = time.time()
    a, b = np.where(folds != k)[0], np.where(folds == k)[0]
    ia, ib = train_test_split(a, test_size=0.2, random_state=100 + k, stratify=y[a])
    model = lgb.LGBMClassifier(**params)
    model.fit(X[ia], y[ia], eval_set=[(X[ib], y[ib])], eval_metric="auc",
              callbacks=[lgb.early_stopping(120, verbose=False)])
    oof[b] = model.predict_proba(X[b])[:, 1]
    pred += model.predict_proba(Xt)[:, 1] / 5
    iters.append(int(model.best_iteration_))
    fold_auc.append(roc_auc_score(y[b], oof[b]))
    print(f"fold={k} auc={fold_auc[-1]:.8f} iter={iters[-1]} elapsed={time.time()-t0:.0f}s total={time.time()-T0:.0f}s", flush=True)

auc = roc_auc_score(y, oof)
base = roc_auc_score(y, 0.5*z(anchor_oof) + 0.5*z(bank_oof))
blends = {str(w): roc_auc_score(y, (1-w)*z(anchor_oof) + w*z(oof)) for w in [0, .1, .2, .3, .5, .75, 1.0]}
print(json.dumps({"meta_auc": auc, "base_blend_auc": base, "folds": fold_auc, "iters": iters, "blends": blends}, indent=2), flush=True)
np.save(OUT / "meta_lgb_oof.npy", oof)
np.save(OUT / "meta_lgb_test.npy", pred)
best_w = max(blends, key=blends.get)
best_w = float(best_w)
metrics = dict(meta_auc=auc, base_auc=base, fold_auc=fold_auc, iters=iters, blends=blends, best_w=best_w, elapsed=time.time()-T0)
(OUT / "meta_lgb_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
if blends[str(best_w)] > base + 1e-6:
    order = np.argsort(oof if False else pred, kind="stable")
    candidate = np.empty(len(pred), dtype=float)
    candidate[order] = np.sort(final_test)
    pd.DataFrame({"id": test.id, "attrition": candidate}).to_csv(OUT / "meta_lgb_candidate.csv", index=False)
    # Also write a final-anchor residual candidate for the blend weight.
    z_final, z_at, z_ml = z(final_test), z(anchor_test), z(pred)
    zz = z_final + best_w * (z_ml - z_at)
    order = np.argsort(zz, kind="stable")
    residual = np.empty(len(zz), dtype=float)
    residual[order] = np.sort(final_test)
    pd.DataFrame({"id": test.id, "attrition": residual}).to_csv(OUT / f"meta_lgb_blend_w{best_w:.2f}.csv", index=False)
    print("candidate saved", flush=True)
else:
    print("no candidate", flush=True)
