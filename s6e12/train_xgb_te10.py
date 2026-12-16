"""10-fold XGBoost depth-2 GA2M with fold-safe value/pair target encodings."""
from __future__ import annotations
import json
import time
from pathlib import Path

import gc
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.stats import rankdata

from train_struct_lgb import DATA, add_unsupervised_features, build_keys, add_target_encodings

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "xgb_te10"
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()
train, test = add_unsupervised_features(train, test)
for df in (train, test):
    for c in ["gender", "marital_status", "education_level", "department", "job_role", "work_mode"]:
        df[c] = df[c].astype("category")
    df["uses_ai_tools_at_work"] = df["uses_ai_tools_at_work"].astype(int)
key_specs = build_keys(train, test)
features = [c for c in test.columns if c != "id"]
print(f"features={len(features)} te={len(key_specs)}", flush=True)
folds = list(StratifiedKFold(10, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
params = dict(
    objective="binary:logistic", learning_rate=0.05, max_depth=2, max_bin=4096,
    num_parallel_tree=2, min_child_weight=5, subsample=0.8, colsample_bytree=0.5,
    reg_lambda=1.0, n_estimators=2600, tree_method="hist", device="cuda",
    enable_categorical=True, max_cat_to_onehot=64, random_state=737, n_jobs=8,
    early_stopping_rounds=200, eval_metric="auc",
)
oof = np.zeros(len(train), dtype=np.float64)
pred = np.zeros(len(test), dtype=np.float64)
iters = []
fold_auc = []
for fold, (a, b) in enumerate(folds):
    oof_file = OUT / f"oof_fold{fold}.npy"
    test_file = OUT / f"test_fold{fold}.npy"
    meta_file = OUT / f"meta_fold{fold}.json"
    if oof_file.exists() and test_file.exists() and meta_file.exists():
        meta = json.loads(meta_file.read_text())
        oof[b] = np.load(oof_file)
        pred += np.load(test_file) / len(folds)
        iters.append(meta["iterations"])
        fold_auc.append(meta["auc"])
        print(f"fold={fold} resumed auc={meta['auc']:.8f}", flush=True)
        continue
    t0 = time.time()
    Xa, Xb, Xt = train.iloc[a][features].copy(), train.iloc[b][features].copy(), test[features].copy()
    Xa, Xb, Xt = add_target_encodings(Xa, y[a], Xb, Xt, key_specs, key_specs, a, b, fold)
    model = xgb.XGBClassifier(**params)
    model.fit(Xa, y[a], eval_set=[(Xb, y[b])], verbose=False)
    fold_oof = model.predict_proba(Xb)[:, 1]
    fold_test = model.predict_proba(Xt)[:, 1]
    oof[b] = fold_oof
    pred += fold_test / len(folds)
    iters.append(int(model.best_iteration) + 1)
    auc = roc_auc_score(y[b], fold_oof)
    fold_auc.append(auc)
    np.save(oof_file, fold_oof)
    np.save(test_file, fold_test)
    meta_file.write_text(json.dumps({"fold": fold, "auc": auc, "iterations": iters[-1]}))
    np.save(OUT / "oof_partial.npy", oof)
    np.save(OUT / "test_partial.npy", pred * len(folds) / (fold + 1))
    print(f"fold={fold} auc={auc:.8f} trees={iters[-1]} elapsed={time.time()-t0:.0f}s total={time.time()-T0:.0f}s", flush=True)
    del Xa, Xb, Xt, model, fold_oof, fold_test
    gc.collect()
auc = roc_auc_score(y, oof)
np.save(OUT / "oof.npy", oof)
np.save(OUT / "test.npy", pred)
sub = pd.read_csv(DATA / "sample_submission.csv")
sub["attrition"] = pred
sub.to_csv(OUT / "submission.csv", index=False)
anchor = pd.read_csv(ROOT / "public/series_artifacts/part4_stack_p4_oof.csv").set_index("id").reindex(train.id).oof.to_numpy()
blends = {}
za = rankdata(anchor) / (len(anchor) + 1)
zx = rankdata(oof) / (len(oof) + 1)
for w in [0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3]:
    blends[str(w)] = roc_auc_score(y, (1-w)*za + w*zx)
metrics = dict(oof_auc=auc, fold_auc=fold_auc, best_iterations=iters,
               anchor_auc=roc_auc_score(y, anchor), blends=blends, elapsed=time.time()-T0)
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2), flush=True)
