"""Nested-stack Dariush's 390-model OOF bank and test it against the Part4 anchor."""
import json
import os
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
OUT.mkdir(parents=True, exist_ok=True)
os.environ["S6E12_DATA"] = str(DATA)
sys.path.insert(0, str(BANK))
from load_bank import load_bank, nested_stack, target, read_competition  # noqa: E402

T0 = time.time()
names, O, T, info = load_bank(root=str(BANK))
y = target(read_competition()[0])
train = pd.read_csv(DATA / "train.csv", usecols=["id"])
test = pd.read_csv(DATA / "test.csv", usecols=["id"])
print(f"loaded bank {O.shape} {T.shape}; in_stack={len(names)}", flush=True)

result = nested_stack(O, y, T, verbose=True)
np.save(OUT / "oof.npy", np.asarray(result["oof"], dtype=np.float32))
np.save(OUT / "test.npy", np.asarray(result["test"], dtype=np.float32))
print("nested stack AUC", result["auc"], "folds", result["fold_aucs"], "C", result["C"], flush=True)

anchor_oof = pd.read_csv(ROOT / "public/series_artifacts/part4_stack_p4_oof.csv").set_index("id").reindex(train.id).oof.to_numpy(float)
anchor_stack_test = pd.read_csv(ROOT / "public/part4/output/submission_stack_p4.csv").set_index("id").reindex(test.id).attrition.to_numpy(float)
final_test = pd.read_csv(ROOT / "public/part4_v83908/output/submission.csv").set_index("id").reindex(test.id).attrition.to_numpy(float)
anchor_auc = roc_auc_score(y, anchor_oof)
new_oof = result["oof"]
z_anchor_oof = ndtri(rankdata(anchor_oof) / (len(anchor_oof) + 1))
z_new_oof = ndtri(rankdata(new_oof) / (len(new_oof) + 1))
blends = {str(w): roc_auc_score(y, (1-w)*z_anchor_oof + w*z_new_oof) for w in [0, .005, .01, .02, .03, .05, .075, .1, .15, .2, .3, .5, 1]}
print(json.dumps({"anchor_auc": anchor_auc, "new_auc": result["auc"], "blends": blends}, indent=2), flush=True)

best_w = max(blends, key=blends.get)
best_w = float(best_w)
if blends[str(best_w)] > anchor_auc + 1e-6:
    vals = np.sort(final_test)
    z_final = ndtri(rankdata(final_test) / (len(final_test) + 1))
    z_new_test = ndtri(rankdata(result["test"]) / (len(result["test"]) + 1))
    z_anchor_test = ndtri(rankdata(anchor_stack_test) / (len(anchor_stack_test) + 1))
    z = z_final + best_w * (z_new_test - z_anchor_test)
    order = np.argsort(z, kind="stable")
    pred = np.empty(len(z), dtype=float)
    pred[order] = vals
    candidate = OUT / f"dariush_blend_w{best_w:.3f}.csv"
    pd.DataFrame({"id": test.id, "attrition": pred}).to_csv(candidate, index=False)
    print("candidate", candidate, flush=True)
else:
    print("NO CANDIDATE: no OOF gain", flush=True)

metrics = {
    "bank_members": len(names), "anchor_oof_auc": anchor_auc, "new_oof_auc": result["auc"],
    "fold_aucs": result["fold_aucs"].tolist(), "chosen_C": result["C"],
    "blends": blends, "best_w": best_w, "elapsed": time.time() - T0,
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print("DONE", flush=True)
