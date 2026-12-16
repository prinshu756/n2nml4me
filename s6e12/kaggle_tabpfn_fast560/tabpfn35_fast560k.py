"""Kaggle GPU probe: TabPFN-3.5, raw 27 columns only, 500k context."""
import os
import subprocess
import sys
import time
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tabpfn==9.1.0"])
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from tabpfn import TabPFNClassifier
from tabpfn.checkpoint import Checkpoint

Checkpoint.load = lambda self: self._load_safetensors()
START = time.time()
ROOT = next(p for p in [Path("/kaggle/input/competitions/playground-series-s6e12"), Path("/kaggle/input/playground-series-s6e12")] if p.exists())
OUT = Path("/kaggle/working/tabpfn35_fast560k")
OUT.mkdir(parents=True, exist_ok=True)
FOLDS = [int(x) for x in os.environ.get("S6E12_FOLDS", "0").split(",")]
CONTEXT = int(os.environ.get("S6E12_CONTEXT", "560000"))
BATCH = int(os.environ.get("S6E12_BATCH", "1024"))
print({"folds": FOLDS, "context": CONTEXT, "batch": BATCH, "torch": torch.__version__,
       "tabpfn": __import__("tabpfn").__version__}, flush=True)

train = pd.read_csv(ROOT / "train.csv")
test = pd.read_csv(ROOT / "test.csv")
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()
features = [c for c in test.columns if c != "id"]
both = pd.concat([train[features], test[features]], ignore_index=True)
cats = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode", "uses_ai_tools_at_work"]
for c in cats:
    both[c] = both[c].astype("category").cat.codes
cat_idx = [both.columns.get_loc(c) for c in cats]
X = both.to_numpy(np.float32)
Xtr, Xte = X[:len(train)], X[len(train):]
print(f"X train={Xtr.shape} test={Xte.shape} categorical={cat_idx}", flush=True)

folds = np.full(len(train), -1, dtype=np.int8)
for k, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y)):
    folds[va] = k
ckpt = hf_hub_download("Prior-Labs/tabpfn_3_5", "tabpfn-v3.5-fast-20260909.safetensors")
def run_one(fit_idx, va, n_estimators, attempt):
    clf = TabPFNClassifier(
        model_path=ckpt, n_estimators=n_estimators, random_state=5000 + fold, device="cuda",
        ignore_pretraining_limits=True, fit_mode="low_memory",
        inference_precision="autocast", categorical_features_indices=cat_idx, memory_saving_mode=True,
    )
    clf.fit(Xtr[fit_idx], y[fit_idx])
    def predict(Q):
        return np.concatenate([clf.predict_proba(Q[i:i + BATCH])[:, 1] for i in range(0, len(Q), BATCH)])
    result = predict(Xtr[va]), predict(Xte)
    del clf
    torch.cuda.empty_cache()
    return result


for fold in FOLDS:
    t0 = time.time()
    fit_pool = np.where(folds != fold)[0]
    rng = np.random.default_rng(5000 + fold)
    fit_idx = np.sort(rng.choice(fit_pool, min(CONTEXT, len(fit_pool)), replace=False))
    va = np.where(folds == fold)[0]
    try:
        torch.cuda.reset_peak_memory_stats()
        p_va, p_te = run_one(fit_idx, va, 2, "fast560-lowmem")
        attempt = f"lowmem560-{len(fit_idx)}"
    except torch.cuda.OutOfMemoryError:
        print(f"fold={fold} low-memory 560k OOM; falling back to 420k, 1 estimator", flush=True)
        torch.cuda.empty_cache()
        fit_idx = np.sort(rng.choice(fit_pool, min(420000, len(fit_pool)), replace=False))
        p_va, p_te = run_one(fit_idx, va, 1, "fallback420-lowmem")
        attempt = "lowmem420-fallback"
    np.savez(OUT / f"fold{fold}.npz", va=va, p_va=p_va, p_te=p_te, fit_idx=fit_idx)
    print(f"fold={fold} attempt={attempt} AUC={roc_auc_score(y[va], p_va):.8f} seconds={time.time()-t0:.0f} "
          f"total={time.time()-START:.0f} peakGB={torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)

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
