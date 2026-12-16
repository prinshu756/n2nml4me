"""Evaluate public OOF members as residual additions to the Part4 stack."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
train = pd.read_csv(ROOT / "data/train.csv", usecols=["id", "attrition"])
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()
anchor_df = pd.read_csv(ROOT / "public/series_artifacts/part4_stack_p4_oof.csv").set_index("id").reindex(train.id)
anchor = anchor_df.oof.to_numpy(float)
bank = pd.read_parquet(ROOT / "public/dimitrios26/output/oof_predictions.parquet").set_index("id").reindex(train.id)
test_bank = pd.read_parquet(ROOT / "public/dimitrios26/output/test_predictions.parquet").set_index("id")
test_ids = pd.read_csv(ROOT / "data/test.csv", usecols=["id"]).id
test_bank = test_bank.reindex(test_ids)
members = [c for c in bank.columns if c.startswith("m")]


def nz(x):
    return ndtri((rankdata(x, method="average") - 0.5) / len(x))


def remap(values, reference):
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values), dtype=float)
    out[order] = np.sort(reference)
    return out


za = nz(anchor)
zat = nz(pd.read_csv(ROOT / "public/part4/output/submission_stack_p4.csv").set_index("id").reindex(test_ids).attrition.to_numpy())
final_test = pd.read_csv(ROOT / "public/part4/output/submission.csv").set_index("id").reindex(test_ids).attrition.to_numpy()
zfinal = nz(final_test)
base_auc = roc_auc_score(y, anchor)
weights = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3]
folds = {seed: list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)) for seed in [42, 7, 2026]}
rows = []
cache = {}
for m in members:
    o = bank[m].to_numpy(float)
    zo = nz(o)
    cache[m] = zo
    standalone = roc_auc_score(y, o)
    result = {"member": m, "auc": standalone, "anchor_corr": np.corrcoef(za, zo)[0, 1]}
    for w in weights:
        blend = za + w * (zo - za)
        result[f"global_{w}"] = roc_auc_score(y, blend) - base_auc
        for seed, fs in folds.items():
            result[f"s{seed}_{w}"] = np.mean([
                roc_auc_score(y[b], blend[b]) - roc_auc_score(y[b], anchor[b]) for _, b in fs
            ])
    rows.append(result)
report = pd.DataFrame(rows)
report["best_w"] = np.asarray(weights)[np.argmax(report[[f"global_{w}" for w in weights]].to_numpy(), axis=1)]
report["best_global"] = report[[f"global_{w}" for w in weights]].max(axis=1)
report["mean_seed_at_best"] = [r[f"s{seed}_{r.best_w}"] for _, r in report.iterrows() for seed in []] if False else 0.0
for _, r in report.iterrows():
    report.loc[_, "mean_seed_at_best"] = np.mean([r[f"s{seed}_{r.best_w}"] for seed in folds])
report = report.sort_values("best_global", ascending=False)
report.to_csv(ROOT / "artifacts/dimitrios_residual_audit.csv", index=False)
print("base anchor AUC", base_auc)
print(report[["member", "auc", "anchor_corr", "best_w", "best_global", "mean_seed_at_best"]].to_string(index=False, float_format=lambda x: f"{x:.8f}"))

out = ROOT / "artifacts/residual_candidates"
out.mkdir(parents=True, exist_ok=True)
manifest = []
for _, r in report.head(8).iterrows():
    m, w = r.member, float(r.best_w)
    if r.best_global <= 0 or r.mean_seed_at_best <= 0:
        continue
    zt = nz(test_bank[m].to_numpy(float))
    candidate = zfinal + w * (zt - zat)
    pred = remap(candidate, final_test)
    name = f"{m}_w{w:.3f}"
    pd.DataFrame({"id": test_ids, "attrition": pred}).to_csv(out / f"{name}.csv", index=False)
    manifest.append({"file": f"{name}.csv", "member": m, "weight": w, "global_delta": r.best_global, "mean_seed_delta": r.mean_seed_at_best})
(out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("candidates", json.dumps(manifest, indent=2))
