"""Evaluate the CPU full-context TabPFN fold-0 output against the Part4 anchor."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "kaggle_tabpfn_cpu" / "output_v2" / "tabpfn_cpu_full560"
PRED_FILE = OUT / "fold0_oof.npy"

train = pd.read_csv(ROOT / "data/train.csv", usecols=["id", "attrition"])
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()
anchor = pd.read_csv(ROOT / "public/series_artifacts/part4_stack_p4_oof.csv").set_index("id").reindex(train.id).oof.to_numpy()
_, val = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))[0]
pred = np.load(PRED_FILE)
assert len(val) == len(pred)
auc = roc_auc_score(y[val], pred)
base = roc_auc_score(y[val], anchor[val])
print(json.dumps({"val_rows": len(val), "tabpfn_auc": auc, "anchor_auc": base, "delta": auc - base}, indent=2))

blends = {}
for kind, norm in [
    ("rank", lambda x: rankdata(x) / (len(x) + 1)),
    ("logit", lambda x: ndtri(np.clip(rankdata(x) / (len(x) + 1), 1e-6, 1 - 1e-6))),
    ("prob", lambda x: np.asarray(x, dtype=float)),
]:
    a, b = norm(anchor[val]), norm(pred)
    for w in [0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]:
        blends[f"{kind}_{w}"] = roc_auc_score(y[val], (1 - w) * a + w * b)
best = max(blends, key=blends.get)
print(json.dumps({"best_blend": best, "best_auc": blends[best], "all_blends": blends}, indent=2))
print("DECISION", "GO" if blends[best] > base + 1e-6 else "NO_GO")
