"""Nested-CV refinement of Part4 anchor + 390-model super-bank + transformer residuals."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "dariush_super_stack"
train = pd.read_csv(ROOT / "data/train.csv", usecols=["id", "attrition"])
test_ids = pd.read_csv(ROOT / "data/test.csv", usecols=["id"]).id
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()

anchor_oof = pd.read_csv(ROOT / "public/series_artifacts/part4_stack_p4_oof.csv").set_index("id").reindex(train.id).oof.to_numpy(float)
anchor_test = pd.read_csv(ROOT / "public/part4/output/submission_stack_p4.csv").set_index("id").reindex(test_ids).attrition.to_numpy(float)
final_test = pd.read_csv(ROOT / "public/part4_v83908/output/submission.csv").set_index("id").reindex(test_ids).attrition.to_numpy(float)
bank_oof = np.load(OUT / "oof.npy")
bank_test = np.load(OUT / "test.npy")


def nz(x):
    return ndtri(rankdata(x) / (len(x) + 1))


def remap(values, reference):
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values), dtype=float)
    out[order] = np.sort(reference)
    return out


za, zb = nz(anchor_oof), nz(bank_oof)
zat, zbt = nz(anchor_test), nz(bank_test)
base_blend = 0.5 * za + 0.5 * zb
base_auc = roc_auc_score(y, base_blend)
features = {"anchor": za, "bank": zb}
test_features = {"anchor": zat, "bank": zbt}
# Public generative LLR residuals that previously added consistent signal.
sources = {
    "m038": (ROOT / "public/dimitrios26/output/oof_predictions.parquet", ROOT / "public/dimitrios26/output/test_predictions.parquet", "m038_r1b_hybrid_rev_ema"),
    "hybgen": (ROOT / "public/giraffe_bank/giraffe_hybgen1m_fieldllr_oof.npy", ROOT / "public/giraffe_bank/giraffe_hybgen1m_fieldllr_test.npy", None),
    "reslgb": (ROOT / "public/giraffe_bank/giraffe_clean_reslgb43_oof.npy", ROOT / "public/giraffe_bank/giraffe_clean_reslgb43_test.npy", None),
}
for name, (po, pt, col) in sources.items():
    o = pd.read_parquet(po).set_index("id").reindex(train.id)[col].to_numpy(float) if col else np.load(po).astype(float)
    t = pd.read_parquet(pt).set_index("id").reindex(test_ids)[col].to_numpy(float) if col else np.load(pt).astype(float)
    features[name] = nz(o) - za
    test_features[name] = nz(t) - zat

names = list(features)
X = np.column_stack([features[n] for n in names])
Xt = np.column_stack([test_features[n] for n in names])
scale = X.std(axis=0) + 1e-8
X = X / scale
Xt = Xt / scale
print("features", names, "base", base_auc, flush=True)

results = []
for seed in [42, 7, 2026]:
    for fold, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
        for C in [0.001, 0.01, 0.1, 1.0]:
            model = LogisticRegression(C=C, max_iter=1000, solver="lbfgs")
            model.fit(X[a], y[a])
            score = roc_auc_score(y[b], model.decision_function(X[b]))
            results.append(dict(seed=seed, fold=fold, C=C, auc=score, delta=score-base_auc))
report = pd.DataFrame(results)
summary = report.groupby("C").agg(mean=("auc", "mean"), delta=("delta", "mean"), positive=("delta", lambda s: int((s > 0).sum())))
print(summary, flush=True)
best_C = float(summary["mean"].idxmax())
model = LogisticRegression(C=best_C, max_iter=1000, solver="lbfgs").fit(X, y)
full_auc = roc_auc_score(y, model.decision_function(X))
print("best C", best_C, "full AUC", full_auc, "delta", full_auc - base_auc, "weights", dict(zip(names, model.coef_[0])), flush=True)
metrics = dict(base_auc=base_auc, best_C=best_C, full_auc=full_auc, full_delta=full_auc-base_auc,
               nested=summary.reset_index().to_dict("records"), weights=dict(zip(names, model.coef_[0].tolist())))
(OUT / "refined_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
if full_auc > base_auc + 1e-6 and float(summary.loc[best_C, "delta"]) > 0:
    z_final = nz(final_test)
    z = z_final + Xt @ model.coef_[0]
    candidate = remap(z, final_test)
    pd.DataFrame({"id": test_ids, "attrition": candidate}).to_csv(OUT / "dariush_refined.csv", index=False)
    print("candidate saved", flush=True)
else:
    print("no candidate", flush=True)
