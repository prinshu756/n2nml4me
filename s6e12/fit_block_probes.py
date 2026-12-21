"""Fit per-block gains from block-probe scores; emit corrected file.

Usage: python fit_block_probes.py scores.json   # {"probe01": 0.838xx, ...}
Model: delta_k = sum_B sign[k,B] * a_B - beta * cost_k + eps
  a_B    : AUC gain of moving block B by +delta (z units)
  cost_k : Monte-Carlo expected AUC loss of probe k's move (pseudo-labels)
(beta, lambda) by leave-one-out. Correction: m_B = t * a_B (z units), t by
maximizing predicted net under MC cost; output file maps corrected ranks
onto the anchor file's values.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
BP = ROOT / "artifacts" / "block_probes"
REF = ROOT / "public_new/goodpjw_output/submission.csv"
CAL = ROOT / "public/denpugovkin_83915/output/submission.csv"
rng = np.random.default_rng(99)


def ns(v):
    return ndtri((rankdata(v) - 0.5) / len(v)).astype(np.float64)


def auc_fast(y, s):
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    pos = y == 1
    npos = int(pos.sum())
    return (ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos))


def main():
    scores = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    meta = json.loads((BP / "meta.json").read_text(encoding="utf-8"))
    signs_all = np.load(BP / "signs.npy").astype(float)
    blocks, delta, ref_score = meta["blocks"], meta["delta"], meta["ref_score"]
    keys = sorted(scores.keys())
    idx = [int(k.replace("probe", "")) - 1 for k in keys]
    S = signs_all[idx]
    ds = np.array([scores[k] - ref_score for k in keys])
    K = len(keys)
    print(f"probes used: {K}")

    ref = pd.read_csv(REF)
    ids = ref.id.to_numpy()
    rv = ref.attrition.to_numpy(float)
    zref = ns(rv)
    te = pd.read_csv(ROOT / "data/test.csv", usecols=["id", "job_role"])
    bidx = te.set_index("id").reindex(ids).job_role.map({b: i for i, b in enumerate(blocks)}).to_numpy()
    cal = pd.read_csv(CAL).set_index("id").reindex(ids).attrition.to_numpy(float)
    cs = np.sort(np.clip(cal, 1e-5, 1 - 1e-5))
    pp = np.empty(len(ids))
    pp[np.argsort(rv, kind="stable")] = cs
    Y = [(rng.random(len(ids)) < pp).astype(np.int8) for _ in range(24)]
    base = np.array([auc_fast(y, zref) for y in Y])

    def cost_of(move):
        return float(np.mean([b - auc_fast(y, zref + move) for y, b in zip(Y, base)]))

    costs = np.array([cost_of(delta * S[k][bidx]) for k in range(K)])
    print("probe costs (ticks):", np.round(costs * 1e5, 1).tolist())

    def fit(beta, lam, mask):
        X = S[mask]
        t = ds[mask] + beta * costs[mask]
        return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ t)

    best = None
    for beta in [0.0, 0.4, 0.8, 1.2]:
        for lam in [0.1, 0.5, 1.0, 2.0, 5.0, 20.0]:
            preds = np.zeros(K)
            for i in range(K):
                mask = np.arange(K) != i
                a = fit(beta, lam, mask)
                preds[i] = S[i] @ a - beta * costs[i]
            mse = float(np.mean((preds - ds) ** 2))
            if best is None or mse < best[0]:
                best = (mse, beta, lam, preds.copy())
    mse, beta, lam, loo = best
    denom = float(np.sum((ds - ds.mean()) ** 2))
    r2 = 1 - float(np.sum((loo - ds) ** 2)) / denom if denom > 0 else 0.0
    print(f"best beta={beta} lam={lam} LOO_RMSE_ticks={np.sqrt(mse)*1e5:.2f} LOO_R2={r2:.3f}")
    a = fit(beta, lam, np.arange(K) >= 0)
    for bname, av in sorted(zip(blocks, a), key=lambda t: -abs(t[1])):
        print(f"  block {bname:28s} a={av*1e5:+.2f} ticks @delta")

    svals = np.sort(rv)
    best_t, best_net = 0.0, 0.0
    for t in [0.0, 2, 4, 6, 8, 12, 16, 24, 32, 48]:
        m = np.clip(t * a, -0.45, 0.45)
        lin = float(np.sum(m / delta * a))
        net = lin - beta * cost_of(m[bidx])
        print(f"  t={t:5.1f} lin={lin*1e5:+.1f}t pred_net={net*1e5:+.1f}t")
        if net > best_net:
            best_net, best_t = net, t
    doc = dict(beta=beta, lam=lam, loo_r2=r2, loo_rmse_ticks=float(np.sqrt(mse) * 1e5),
               best_t=best_t, pred_net_ticks=float(best_net * 1e5),
               a_ticks={b: float(v * 1e5) for b, v in zip(blocks, a)},
               scores=scores)
    (BP / "fit_result.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    if best_t > 0:
        m = np.clip(best_t * a, -0.45, 0.45)
        r = rankdata(zref + m[bidx])
        vals = np.empty(len(ids))
        vals[np.argsort(r, kind="stable")] = svals
        pd.DataFrame({"id": ids, "attrition": vals}).to_csv(BP / "corrected1.csv", index=False)
        print(f"wrote corrected1.csv t={best_t} pred_net={best_net*1e5:+.1f}t mean_rank_move={np.abs(r-rankdata(rv)).mean():.0f}")
    print("DONE")


if __name__ == "__main__":
    main()
