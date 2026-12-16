"""Kaggle GPU probe: TabPFN-3.5, 420k context, generator/staircase features."""
import os
import subprocess
import sys
import time
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tabpfn==9.1.0"])

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tabpfn import TabPFNClassifier
from tabpfn.checkpoint import Checkpoint

# The Prior Labs checkpoint is safetensors; force that trusted loader explicitly.
Checkpoint.load = lambda self: self._load_safetensors()

START = time.time()
ROOT = next(p for p in [Path("/kaggle/input/competitions/playground-series-s6e12"), Path("/kaggle/input/playground-series-s6e12")] if p.exists())
OUT = Path("/kaggle/working/tabpfn35_context280k")
OUT.mkdir(parents=True, exist_ok=True)
FOLDS = [int(x) for x in os.environ.get("S6E12_FOLDS", "0").split(",")]
CONTEXT = int(os.environ.get("S6E12_CONTEXT", "280000"))
BATCH = int(os.environ.get("S6E12_BATCH", "4096"))
print({"folds": FOLDS, "context": CONTEXT, "batch": BATCH, "torch": torch.__version__, "tabpfn": __import__("tabpfn").__version__}, flush=True)

train = pd.read_csv(ROOT / "train.csv")
test = pd.read_csv(ROOT / "test.csv")
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()
raw_features = [c for c in test.columns if c != "id"]
both = pd.concat([train[raw_features], test[raw_features]], ignore_index=True)

# Target-free generator residuals from the publicly documented structural equations.
onsite = both.work_mode.eq("Onsite").astype(float)
remote = both.work_mode.eq("Remote").astype(float)
burnout_hat = (3.4 + 0.190 * both.overtime_hours_per_week - 0.254 * both.manager_support_score
               + 0.0138 * both.commute_minutes + 0.078 * both.perceived_ai_job_risk
               + 0.21 * onsite - 0.15 * remote)
wlb_hat = (8.4 - 0.129 * both.overtime_hours_per_week - 0.230 * both.burnout_score
           - 0.0106 * both.commute_minutes)
both["burnout_struct_resid"] = both.burnout_score - burnout_hat
both["wlb_struct_resid"] = both.work_life_balance_score - wlb_hat
both["net_wellbeing"] = (both.engagement_score + both.manager_support_score
                         + both.work_life_balance_score - both.burnout_score)
both["overtime_x_burnout"] = both.overtime_hours_per_week * both.burnout_score

raw_cats = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode", "uses_ai_tools_at_work"]
score_cats = ["manager_support_score", "burnout_score", "engagement_score", "work_life_balance_score"]
cat_names = list(raw_cats)
for c in raw_cats:
    both[c] = both[c].astype("category").cat.codes
for c in score_cats:
    for suffix, values in [("floor", np.floor(both[c] + 1e-9)), ("exact", np.round(both[c] * 10))]:
        name = f"{c}_{suffix}_cat"
        both[name] = pd.Series(values).astype("category").cat.codes
        cat_names.append(name)
for c in ["job_level", "stock_option_level", "performance_rating", "num_prior_companies"]:
    both[c] = both[c].astype("category").cat.codes
    cat_names.append(c)
cat_idx = [both.columns.get_loc(c) for c in cat_names]
X = both.to_numpy(np.float32)
Xtr, Xte = X[:len(train)], X[len(train):]
print(f"X train={Xtr.shape} test={Xte.shape} categorical={len(cat_idx)}", flush=True)

fold_assign = np.full(len(train), -1, dtype=np.int8)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
    fold_assign[va] = k
ckpt = hf_hub_download("Prior-Labs/tabpfn_3_5", "tabpfn-v3.5-20260909.safetensors")
print("checkpoint", ckpt, flush=True)

for fold in FOLDS:
    t0 = time.time()
    outer_train = np.where(fold_assign != fold)[0]
    va = np.where(fold_assign == fold)[0]
    rng = np.random.default_rng(4200 + fold)
    fit_idx = np.sort(rng.choice(outer_train, min(CONTEXT, len(outer_train)), replace=False))
    clf = TabPFNClassifier(
        model_path=ckpt, n_estimators=1, random_state=4200 + fold, device="cuda",
        ignore_pretraining_limits=True, fit_mode="fit_with_cache", kv_cache_precision="int8",
        inference_precision="autocast", categorical_features_indices=cat_idx, memory_saving_mode=True,
    )
    clf.fit(Xtr[fit_idx], y[fit_idx])
    def predict(Q):
        return np.concatenate([clf.predict_proba(Q[i:i + BATCH])[:, 1] for i in range(0, len(Q), BATCH)])
    p_va = predict(Xtr[va])
    p_te = predict(Xte)
    np.savez(OUT / f"fold{fold}.npz", va=va, p_va=p_va, p_te=p_te, fit_idx=fit_idx)
    auc = roc_auc_score(y[va], p_va)
    print(f"fold={fold} AUC={auc:.8f} seconds={time.time()-t0:.0f} total={time.time()-START:.0f} peakGB={torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)
    del clf
    torch.cuda.empty_cache()

if all((OUT / f"fold{k}.npz").exists() for k in range(5)):
    oof = np.zeros(len(train), dtype=np.float32)
    pred = np.zeros(len(test), dtype=np.float32)
    for k in range(5):
        z = np.load(OUT / f"fold{k}.npz")
        oof[z["va"]] = z["p_va"]
        pred += z["p_te"] / 5
    np.save(OUT / "oof.npy", oof)
    np.save(OUT / "test.npy", pred)
    pd.DataFrame({"id": test.id, "attrition": pred}).to_csv(OUT / "submission.csv", index=False)
    print("OOF AUC", roc_auc_score(y, oof), flush=True)
print("DONE", flush=True)
