"""CPU full-context TabPFN-3.5-Fast fold-0 validation with resumable batched prediction."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import subprocess
import sys
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "tabpfn==9.1.0"])
from tabpfn import TabPFNClassifier
from tabpfn.checkpoint import Checkpoint

Checkpoint.load = lambda self: self._load_safetensors()

START = time.time()
ROOT = next(p for p in [Path("/kaggle/input/competitions/playground-series-s6e12"), Path("/kaggle/input/playground-series-s6e12")] if p.exists())
OUT = Path("/kaggle/working/tabpfn_cpu_full560")
OUT.mkdir(parents=True, exist_ok=True)
FOLD = int(os.environ.get("S6E12_FOLD", "0"))
BATCH = int(os.environ.get("S6E12_BATCH", "64"))
PREDICT_TEST = os.environ.get("S6E12_PREDICT_TEST", "0") == "1"
print({"fold": FOLD, "batch": BATCH, "predict_test": PREDICT_TEST}, flush=True)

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
_, val = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))[FOLD]
fit_idx = np.where(~np.isin(np.arange(len(y)), val))[0]
print(f"fit={len(fit_idx):,} val={len(val):,} features={X.shape[1]}", flush=True)

ckpt = hf_hub_download("Prior-Labs/tabpfn_3_5", "tabpfn-v3.5-fast-20260909.safetensors")
clf = TabPFNClassifier(
    model_path=ckpt, n_estimators=1, random_state=2026 + FOLD, device="cpu",
    ignore_pretraining_limits=True, fit_mode="fit_preprocessors",
    inference_precision="auto", categorical_features_indices=cat_idx,
    memory_saving_mode=False,
)
t0 = time.time()
clf.fit(Xtr[fit_idx], y[fit_idx])
print(f"fit seconds={time.time()-t0:.0f}", flush=True)


def batched_predict(Q, prefix):
    out_path = OUT / f"{prefix}.npy"
    prog_path = OUT / f"{prefix}_progress.json"
    preds = np.load(out_path) if out_path.exists() else np.full(len(Q), np.nan, dtype=np.float64)
    start = 0
    if prog_path.exists():
        start = json.loads(prog_path.read_text())["done"]
    for i in range(start, len(Q), BATCH):
        chunk = Q[i:i + BATCH]
        preds[i:i + len(chunk)] = clf.predict_proba(chunk)[:, 1]
        if (i // BATCH) % 20 == 0 or i + BATCH >= len(Q):
            np.save(out_path, preds)
            prog_path.write_text(json.dumps({"done": i + len(chunk)}))
            print(f"{prefix}: {i+len(chunk):,}/{len(Q):,} elapsed={time.time()-START:.0f}s", flush=True)
    np.save(out_path, preds)
    prog_path.write_text(json.dumps({"done": len(Q)}))
    return preds


p_va = batched_predict(Xtr[val], f"fold{FOLD}_val")
metrics = {"fold": FOLD, "val_auc": roc_auc_score(y[val], p_va), "elapsed": time.time() - START}
np.save(OUT / f"fold{FOLD}_oof.npy", p_va)
print(json.dumps(metrics), flush=True)

if PREDICT_TEST:
    p_te = batched_predict(Xte, f"fold{FOLD}_test")
    np.save(OUT / f"fold{FOLD}_test.npy", p_te)
    pd.DataFrame({"id": test.id, "attrition": p_te}).to_csv(OUT / "submission.csv", index=False)
    print(f"test saved mean={p_te.mean():.6f} elapsed={time.time()-START:.0f}s", flush=True)
print("DONE", flush=True)
