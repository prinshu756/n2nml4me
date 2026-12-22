"""Mega nested stack over all locally available OOF members + Davut V10.

Compares pooled OOF / nested-CV AUC of: anchor, bank390, davut, simple rank
blends, and logistic mega-stacks (C by inner CV, meta folds seed 7).
Saves test predictions of the best nested stack.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "mega_stack"
OUT.mkdir(parents=True, exist_ok=True)


def ns(v):
    return ndtri((rankdata(v) - 0.5) / len(v)).astype(np.float64)


tr = pd.read_csv(ROOT / "data/train.csv", usecols=["id", "attrition"])
te = pd.read_csv(ROOT / "data/test.csv", usecols=["id"])
y = tr.attrition.eq("Yes").astype(np.int8).to_numpy()


def aligned_csv(path, ids, col=None):
    df = pd.read_csv(path).set_index("id").reindex(ids)
    c = col or ("attrition" if "attrition" in df.columns else "oof")
    return df[c].to_numpy(float)


members = {}
# aggregates
members["anchor"] = (
    aligned_csv(ROOT / "public/series_artifacts/part4_stack_p4_oof.csv", tr.id),
    aligned_csv(ROOT / "public/part4/output/submission_stack_p4.csv", te.id))
members["bank390"] = (np.load(ROOT / "artifacts/dariush_super_stack/oof.npy"),
                      np.load(ROOT / "artifacts/dariush_super_stack/test.npy"))
members["davut"] = (np.load(ROOT / "public_new/davut_output/oof.npy"),
                    aligned_csv(ROOT / "public_new/davut_output/submission.csv", te.id))
o = pd.read_parquet(ROOT / "public/denpugovkin_83915/output/oof.parquet").set_index("id").reindex(tr.id)
t = pd.read_parquet(ROOT / "public/denpugovkin_83915/output/test_predictions.parquet").set_index("id").reindex(te.id)
members["denp_v33"] = (o.Part4_v33.to_numpy(float), t.Part4_v33.to_numpy(float))
members["hybrid"] = (np.load(ROOT / "artifacts/hybrid_gentf_v1/oof.npy"),
                     np.load(ROOT / "artifacts/hybrid_gentf_v1/test.npy"))
members["xgb10"] = (np.load(ROOT / "kaggle_xgb_cpu/output_v3/xgb_te10/oof.npy"),
                    np.load(ROOT / "kaggle_xgb_cpu/output_v3/xgb_te10/test.npy"))
members["struct"] = (np.load(ROOT / "artifacts/struct_lgb_v1/oof.npy"),
                     np.load(ROOT / "artifacts/struct_lgb_v1/test_mean.npy"))
# series members
SA = ROOT / "public/series_artifacts"
for name in ["gtf_big_s21", "gtf_big_s22", "gtf_e20_s11", "gtf_e20_s12", "gtf_e20_s13",
             "gtf_e20_s14", "cat_te_d6", "glm_nb256", "gamb_l4", "toktf_v1", "toktf_v2",
             "realmlp_tok_te", "realmlp_tok", "lgb_te_l31", "xgb_te_d3", "lgb_base"]:
    op, tp = SA / f"{name}_oof.npy", SA / f"{name}_test.npy"
    if op.exists() and tp.exists():
        members[name] = (np.load(op), np.load(tp))

names = list(members)
print(f"members={len(names)}")
Z = np.column_stack([ns(members[n][0]) for n in names])
ZT = np.column_stack([ns(members[n][1]) for n in names])
for j, n in enumerate(names):
    print(f"  {n:14s} OOF {roc_auc_score(y, Z[:,j]):.6f}")

idx = {n: i for i, n in enumerate(names)}


def blend_auc(weights):
    s = sum(w * Z[:, idx[n]] for n, w in weights.items())
    return roc_auc_score(y, s)


print("anchor      %.6f" % blend_auc({"anchor": 1}))
print("bank390     %.6f" % blend_auc({"bank390": 1}))
print("davut       %.6f" % blend_auc({"davut": 1}))
print("anch+bank   %.6f" % blend_auc({"anchor": .5, "bank390": .5}))
print("anch+davut  %.6f" % blend_auc({"anchor": .5, "davut": .5}))
print("bank+davut  %.6f" % blend_auc({"bank390": .5, "davut": .5}))
print("anch+bank+dav %.6f" % blend_auc({"anchor": 1/3, "bank390": 1/3, "davut": 1/3}))
print("all-eq      %.6f" % blend_auc({n: 1 for n in names}))

meta_cv = list(StratifiedKFold(5, shuffle=True, random_state=7).split(Z, y))
inner_cv = list(StratifiedKFold(3, shuffle=True, random_state=11).split(Z, y))


def nested_stack(cols, label):
    X = Z[:, cols]
    oof = np.zeros(len(y))
    chosen_c = []
    for tri, vai in meta_cv:
        best_c, best_s = None, -1
        for C in [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]:
            ps = np.zeros(len(tri))
            # inner pick on tri via 3-fold
            inner_scores = []
            itr_glob = tri
            icv = list(StratifiedKFold(3, shuffle=True, random_state=11).split(X[itr_glob], y[itr_glob]))
            for itr, iva in icv:
                m = LogisticRegression(C=C, max_iter=2000)
                m.fit(X[itr_glob][itr], y[itr_glob][itr])
                inner_scores.append(roc_auc_score(y[itr_glob][iva], m.decision_function(X[itr_glob][iva])))
            ms = float(np.mean(inner_scores))
            if ms > best_s:
                best_s, best_c = ms, C
        m = LogisticRegression(C=best_c, max_iter=2000).fit(X[tri], y[tri])
        oof[vai] = m.decision_function(X[vai])
        chosen_c.append(best_c)
    auc = roc_auc_score(y, oof)
    fold_aucs = [roc_auc_score(y[v], oof[v]) for _, v in meta_cv]
    print(f"{label}: nested pooled {auc:.6f} folds={[round(f,6) for f in fold_aucs]} C={chosen_c}")
    return auc, oof, chosen_c


agg_cols = [idx[n] for n in ["anchor", "bank390", "davut", "denp_v33", "hybrid", "xgb10", "struct"]]
all_cols = list(range(len(names)))
davut_excl = [c for c in all_cols if names[c] != "davut"]
res = {}
res["agg7"] = nested_stack(agg_cols, "agg7 nested")
res["all"] = nested_stack(all_cols, "ALL nested")
res["all_nodavut"] = nested_stack(davut_excl, "ALL-no-davut nested")

# final fit of ALL with C=median chosen, save test preds
Cs = res["all"][2]
Cfin = float(np.median(Cs))
X = Z[:, all_cols]
m = LogisticRegression(C=Cfin, max_iter=2000).fit(X, y)
test_score = m.decision_function(ZT[:, all_cols])
np.save(OUT / "test_all.npy", test_score.astype(np.float32))
np.save(OUT / "oof_all_nested.npy", res["all"][1].astype(np.float32))
doc = dict(members=names, nested={k: float(v[0]) for k, v in res.items()}, C_final=Cfin,
           blends={k: float(v) for k, v in {
               "anch+bank": blend_auc({"anchor": .5, "bank390": .5}),
               "anch+davut": blend_auc({"anchor": .5, "davut": .5}),
               "anch+bank+dav": blend_auc({"anchor": 1/3, "bank390": 1/3, "davut": 1/3})}.items()})
(OUT / "metrics.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
print(json.dumps(doc, indent=2))
print("DONE")
