"""Audit 10-fold ('other_folds') bank members as residuals on the 50/50 blend."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
BANK = ROOT / "public" / "dariush_super_bank"
DATA = ROOT / "data"
OUT = ROOT / "artifacts" / "dariush_super_stack"
sys.path.insert(0, str(BANK))
from load_bank import load_bank, shared_folds  # noqa: E402

T0 = time.time()
train = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
test = pd.read_csv(DATA / "test.csv", usecols=["id"])
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()
folds = shared_folds(str(BANK))
names, O, T, info = load_bank(root=str(BANK), group="other_folds", stack_only=False)
print(f"other_folds members={len(names)} elapsed={time.time()-T0:.0f}s", flush=True)


def z(x):
    return ndtri(rankdata(x) / (len(x) + 1))


anchor_oof = pd.read_csv(ROOT / "public/series_artifacts/part4_stack_p4_oof.csv").set_index("id").reindex(train.id).oof.to_numpy(float)
bank_oof = np.load(OUT / "oof.npy")
base = 0.5 * z(anchor_oof) + 0.5 * z(bank_oof)
base_auc = roc_auc_score(y, base)
base_folds = np.array([roc_auc_score(y[folds == k], base[folds == k]) for k in range(5)])
print(f"base {base_auc:.8f} folds={base_folds}", flush=True)

rows = []
for j, name in enumerate(names):
    zm = z(O[:, j])
    auc = roc_auc_score(y, zm)
    for w in [0.05, 0.1, 0.2]:
        cand = (1 - w) * base + w * zm
        pooled = roc_auc_score(y, cand)
        fold_aucs = np.array([roc_auc_score(y[folds == k], cand[folds == k]) for k in range(5)])
        rows.append(dict(member=name, idx=j, w=w, member_auc=float(auc), pooled=float(pooled),
                         delta=float(pooled - base_auc), folds_better=int((fold_aucs > base_folds).sum()),
                         fold_deltas=(fold_aucs - base_folds).tolist()))
report = pd.DataFrame(rows).sort_values("pooled", ascending=False)
report.to_csv(OUT / "other_folds_audit.csv", index=False)
print(report.head(15)[["member", "w", "member_auc", "pooled", "delta", "folds_better"]].to_string(index=False), flush=True)

best = report.iloc[0]
print(json.dumps({"best_pooled": float(best.pooled), "base": float(base_auc), "delta": float(best.delta)}, indent=2), flush=True)
if float(best.delta) > 1e-6 and int(best.folds_better) >= 4:
    j = int(best.idx)
    w = float(best.w)
    zm_t = z(T[:, j])
    final_test = pd.read_csv(ROOT / "public/part4_v83908/output/submission.csv").set_index("id").reindex(test.id).attrition.to_numpy(float)
    z_final = z(final_test)
    bank_test = np.load(OUT / "test.npy")
    base_t = 0.5 * z_final + 0.5 * z(bank_test)
    cand_z = (1 - w) * base_t + w * zm_t
    order = np.argsort(cand_z, kind="stable")
    pred = np.empty(len(cand_z), dtype=float)
    pred[order] = np.sort(final_test)
    path = OUT / f"otherfolds_{best.member}_w{w:.2f}.csv"
    pd.DataFrame({"id": test.id, "attrition": pred}).to_csv(path, index=False)
    print("candidate", path, flush=True)
else:
    print("no candidate passes audit", flush=True)
