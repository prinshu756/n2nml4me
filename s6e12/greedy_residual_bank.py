"""Nested greedy residual additions on top of anchor+bankstack blend."""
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
OUT = ROOT / "artifacts" / "dariush_super_stack"
DATA = ROOT / "data"
sys.path.insert(0, str(BANK))
from load_bank import load_bank, shared_folds  # noqa: E402

T0 = time.time()
train = pd.read_csv(DATA / "train.csv", usecols=["id", "attrition"])
test = pd.read_csv(DATA / "test.csv", usecols=["id"])
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()
folds = shared_folds(str(BANK))
names, O, T, info = load_bank(root=str(BANK))
print(f"loaded {O.shape} {T.shape} elapsed={time.time()-T0:.0f}s", flush=True)


def zcols(M):
    out = np.empty(M.shape, dtype=np.float32)
    for j in range(M.shape[1]):
        out[:, j] = ndtri(rankdata(M[:, j]) / (len(M) + 1)).astype(np.float32)
    return out


Z = zcols(O)
del O
ZT = zcols(T)
del T
print(f"rank-normalized elapsed={time.time()-T0:.0f}s", flush=True)

anchor_oof = pd.read_csv(ROOT / "public/series_artifacts/part4_stack_p4_oof.csv").set_index("id").reindex(train.id).oof.to_numpy(float)
anchor_test = pd.read_csv(ROOT / "public/part4/output/submission_stack_p4.csv").set_index("id").reindex(test.id).attrition.to_numpy(float)
final_test = pd.read_csv(ROOT / "public/part4_v83908/output/submission.csv").set_index("id").reindex(test.id).attrition.to_numpy(float)
bank_oof = np.load(OUT / "oof.npy")
bank_test = np.load(OUT / "test.npy")
za = ndtri(rankdata(anchor_oof) / (len(anchor_oof) + 1)).astype(np.float32)
zb = ndtri(rankdata(bank_oof) / (len(bank_oof) + 1)).astype(np.float32)
base = 0.5 * za + 0.5 * zb
base_auc = roc_auc_score(y, base)
print(f"base blend AUC {base_auc:.8f}", flush=True)

rng = np.random.default_rng(7)
W = 0.05
STEPS = 8
nested = np.zeros(len(y))
fold_info = []
for k in range(5):
    a_idx = np.where(folds != k)[0]
    b_idx = np.where(folds == k)[0]
    sub = rng.choice(a_idx, 100_000, replace=False)
    sub_auc = np.array([roc_auc_score(y[sub], Z[sub, j]) for j in range(Z.shape[1])])
    pool = np.argsort(sub_auc)[-60:]
    cur_sub = base[sub].copy()
    cur_best = roc_auc_score(y[sub], cur_sub)
    chosen = []
    for _ in range(STEPS):
        best_j, best_auc = None, cur_best
        for j in pool:
            cand = (1 - W) * cur_sub + W * Z[sub, j]
            auc = roc_auc_score(y[sub], cand)
            if auc > best_auc + 2e-6:
                best_auc, best_j = auc, j
        if best_j is None:
            break
        cur_sub = (1 - W) * cur_sub + W * Z[sub, best_j]
        chosen.append((int(best_j), float(best_auc)))
        cur_best = best_auc
    cur = base.copy()
    # Rebuild full-train cur applying same steps sequentially is needed only for test fold rows;
    # apply steps to all rows (outer-train rows are not used for evaluation).
    for j, _ in chosen:
        cur = (1 - W) * cur + W * Z[:, j]
    nested[b_idx] = cur[b_idx]
    fold_auc = roc_auc_score(y[b_idx], cur[b_idx])
    base_fold = roc_auc_score(y[b_idx], base[b_idx])
    fold_info.append(dict(fold=k, chosen=[names[j] for j, _ in chosen], outer_auc=float(fold_auc), base_auc=float(base_fold)))
    print(f"fold={k} chosen={[names[j] for j,_ in chosen]} outer={fold_auc:.8f} base={base_fold:.8f} elapsed={time.time()-T0:.0f}s", flush=True)

nested_auc = roc_auc_score(y, nested)
print(json.dumps({"base": base_auc, "nested_greedy": nested_auc}, indent=2), flush=True)
metrics = dict(base_auc=float(base_auc), nested_auc=float(nested_auc), folds=fold_info, elapsed=time.time()-T0)
(OUT / "greedy_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

if nested_auc > base_auc + 1e-6:
    sub = rng.choice(np.arange(len(y)), 120_000, replace=False)
    sub_auc = np.array([roc_auc_score(y[sub], Z[sub, j]) for j in range(Z.shape[1])])
    pool = np.argsort(sub_auc)[-60:]
    cur_sub = base[sub].copy()
    cur_best = roc_auc_score(y[sub], cur_sub)
    chosen = []
    for _ in range(STEPS):
        best_j, best_auc = None, cur_best
        for j in pool:
            cand = (1 - W) * cur_sub + W * Z[sub, j]
            auc = roc_auc_score(y[sub], cand)
            if auc > best_auc + 2e-6:
                best_auc, best_j = auc, j
        if best_j is None:
            break
        cur_sub = (1 - W) * cur_sub + W * Z[sub, best_j]
        chosen.append(int(best_j))
        cur_best = best_auc
    z_final = ndtri(rankdata(final_test) / (len(final_test) + 1))
    z_bank_t = ndtri(rankdata(bank_test) / (len(bank_test) + 1))
    cur = 0.5 * z_final + 0.5 * z_bank_t
    for j in chosen:
        cur = (1 - W) * cur + W * ZT[:, j]
    order = np.argsort(cur, kind="stable")
    pred = np.empty(len(cur), dtype=float)
    pred[order] = np.sort(final_test)
    path = OUT / "greedy_candidate.csv"
    pd.DataFrame({"id": test.id, "attrition": pred}).to_csv(path, index=False)
    metrics["full_chosen"] = [names[j] for j in chosen]
    metrics["candidate"] = str(path)
    (OUT / "greedy_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("candidate", path, [names[j] for j in chosen], flush=True)
else:
    print("no candidate: nested greedy does not beat base", flush=True)
