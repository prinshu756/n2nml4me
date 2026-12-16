"""Build and validate a small residual ensemble from public transformer OOF banks."""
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
test_ids = pd.read_csv(ROOT / "data/test.csv", usecols=["id"]).id
y = train.attrition.eq("Yes").astype(np.int8).to_numpy()
anchor = pd.read_csv(ROOT / "public/series_artifacts/part4_stack_p4_oof.csv").set_index("id").reindex(train.id).oof.to_numpy(float)
anchor_test = pd.read_csv(ROOT / "public/part4/output/submission_stack_p4.csv").set_index("id").reindex(test_ids).attrition.to_numpy(float)
final_test = pd.read_csv(ROOT / "public/part4/output/submission.csv").set_index("id").reindex(test_ids).attrition.to_numpy(float)


def nz(x):
    return ndtri((rankdata(x, method="average") - 0.5) / len(x))


def remap(values, reference):
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values), dtype=float)
    out[order] = np.sort(reference)
    return out


za, zat, zfinal = nz(anchor), nz(anchor_test), nz(final_test)
d_oof = pd.read_parquet(ROOT / "public/dimitrios26/output/oof_predictions.parquet").set_index("id").reindex(train.id)
d_test = pd.read_parquet(ROOT / "public/dimitrios26/output/test_predictions.parquet").set_index("id").reindex(test_ids)
O, T = {}, {}
for m in ["m038_r1b_hybrid_rev_ema", "m037_r1b_fast_d192_ema", "m028_r1b_causal_perm4", "m031_r1b_gru", "m034_r1b_lstm", "m018_r1b_causal", "m035_r1b_causal_perm7", "m019_r1b_causal_rev"]:
    O[m] = nz(d_oof[m].to_numpy(float))
    T[m] = nz(d_test[m].to_numpy(float))
gir = ROOT / "public/giraffe_bank"
for p in sorted(gir.glob("*_oof.npy")):
    m = p.stem.removesuffix("_oof")
    tp = gir / f"{m}_test.npy"
    if tp.exists():
        O[m] = nz(np.load(p).astype(float))
        T[m] = nz(np.load(tp).astype(float))

weights = [0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2]
folds = {seed: list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)) for seed in [42, 7, 2026]}
base_auc = roc_auc_score(y, za)
base_fold_auc = {seed: [roc_auc_score(y[b], za[b]) for _, b in fs] for seed, fs in folds.items()}


def evaluate(z):
    global_delta = roc_auc_score(y, z) - base_auc
    seed_deltas = {}
    for seed, fs in folds.items():
        seed_deltas[seed] = float(np.mean([roc_auc_score(y[b], z[b]) - base_fold_auc[seed][i] for i, (_, b) in enumerate(fs)]))
    return global_delta, seed_deltas


rows = []
for m in O:
    for w in weights:
        z = za + w * (O[m] - za)
        g, sd = evaluate(z)
        rows.append(dict(member=m, weight=w, global_delta=g, **{f"s{s}": v for s, v in sd.items()}))
report = pd.DataFrame(rows)
report["mean_seed"] = report[[f"s{s}" for s in folds]].mean(axis=1)
report["min_seed"] = report[[f"s{s}" for s in folds]].min(axis=1)
report = report.sort_values("global_delta", ascending=False)
report.to_csv(ROOT / "artifacts/all_transformer_residual_audit.csv", index=False)
print("TOP INDIVIDUAL", flush=True)
print(report.head(30).to_string(index=False, float_format=lambda x: f"{x:.9f}"), flush=True)

best_single = {}
for m in O:
    r = report[report.member.eq(m)].sort_values("global_delta", ascending=False).iloc[0]
    best_single[m] = (float(r.weight), float(r.global_delta))
print("BEST BY MEMBER", json.dumps(best_single, indent=2), flush=True)

# Predefined diversity combinations, with coefficients applied to member-minus-anchor residuals.
combos = {
    "d_top2": {"m038_r1b_hybrid_rev_ema": .5, "m037_r1b_fast_d192_ema": .5},
    "d_top3": {"m038_r1b_hybrid_rev_ema": .4, "m037_r1b_fast_d192_ema": .4, "m028_r1b_causal_perm4": .2},
    "d_diverse3": {"m038_r1b_hybrid_rev_ema": .5, "m031_r1b_gru": .25, "m034_r1b_lstm": .25},
    "d_diverse5": {"m038_r1b_hybrid_rev_ema": .3, "m037_r1b_fast_d192_ema": .3, "m028_r1b_causal_perm4": .2, "m031_r1b_gru": .1, "m034_r1b_lstm": .1},
    "g_hyb2": {"giraffe_hybgen1m_fieldllr": .7, "giraffe_hybgen1m_mean": .3},
    "g_hyb_orders": {"giraffe_hybgen1m_fieldllr": .5, "giraffe_hybgen1m_drv_desc": .25, "giraffe_hybgen1m_rev_csv": .25},
    "g_v4": {"giraffe_v4_pure_nonneg": 1.0},
    "g_diverse": {"giraffe_hybgen1m_fieldllr": .4, "giraffe_recgen_fieldllr": .2, "giraffe_adacausal10_fieldllr": .2, "giraffe_halnet_v2": .2},
    "d_g_hyb": {"m038_r1b_hybrid_rev_ema": .3, "m037_r1b_fast_d192_ema": .3, "m028_r1b_causal_perm4": .1, "giraffe_hybgen1m_fieldllr": .3},
    "d_g_diverse": {"m038_r1b_hybrid_rev_ema": .25, "m037_r1b_fast_d192_ema": .25, "m034_r1b_lstm": .1, "giraffe_hybgen1m_fieldllr": .25, "giraffe_v4_pure_nonneg": .15},
}
combo_rows = []
candidate_z = {}
for name, parts in combos.items():
    delta_o = sum(v * (O[k] - za) for k, v in parts.items())
    delta_t = sum(v * (T[k] - zat) for k, v in parts.items())
    for scale in [0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3]:
        g, sd = evaluate(za + scale * delta_o)
        combo_rows.append(dict(combo=name, scale=scale, global_delta=g, **{f"s{s}": v for s, v in sd.items()}))
        candidate_z[(name, scale)] = zfinal + scale * delta_t
combo_report = pd.DataFrame(combo_rows)
combo_report["mean_seed"] = combo_report[[f"s{s}" for s in folds]].mean(axis=1)
combo_report["min_seed"] = combo_report[[f"s{s}" for s in folds]].min(axis=1)
combo_report = combo_report.sort_values("global_delta", ascending=False)
combo_report.to_csv(ROOT / "artifacts/transformer_combo_audit.csv", index=False)
print("TOP COMBINATIONS", flush=True)
print(combo_report.head(40).to_string(index=False, float_format=lambda x: f"{x:.9f}"), flush=True)

out = ROOT / "artifacts/residual_ensemble"
out.mkdir(parents=True, exist_ok=True)
manifest = []
for _, r in combo_report.head(12).iterrows():
    name, scale = r.combo, float(r.scale)
    if r.global_delta <= 0 or r.mean_seed <= 0:
        continue
    filename = f"{name}_s{scale:.3f}.csv"
    pred = remap(candidate_z[(name, scale)], final_test)
    pd.DataFrame({"id": test_ids, "attrition": pred}).to_csv(out / filename, index=False)
    manifest.append({"file": filename, "global_delta": r.global_delta, "mean_seed": r.mean_seed, "min_seed": r.min_seed, "parts": combos[name], "scale": scale})
(out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print("SAVED", json.dumps(manifest, indent=2), flush=True)
