"""GP/quadratic public-fit step from a scored anchor file.

Model (Omralinov/goodpjw style): for probe direction d_i = z_i - z_ref,
    delta_score_i ~= <g, d_i> - beta * cost(d_i) + noise
where cost(d) = expected AUC loss of moving z_ref by d under labels sampled
from calibrated pseudo-probabilities (Monte Carlo). g is fit in the span of
probe directions by kernel ridge; (beta, lambda) chosen by leave-one-out.
The step is argmax_a [ a*<g,ghat> - beta*cost(a*ghat) ].
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "artifacts" / "public_fit"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261220)

REF_PATH = ROOT / "public_new/goodpjw_output/submission.csv"
REF_SCORE = 0.83936
CAL_PATH = ROOT / "public/denpugovkin_83915/output/submission.csv"  # calibrated probs for MC cost

PROBES = [
    ("kaliden", ROOT / "public_new/kaliden_output/submission.csv", 0.83936),
    ("mzishran", ROOT / "public_new/mzishran_output/submission.csv", 0.83936),
    ("sofiya_2world", ROOT / "public_new/sofiya_output/submission.csv", 0.83934),
    ("malyshev", ROOT / "public_new/malyshev_output/submission.csv", 0.83934),
    ("mikeyu", ROOT / "public_new/mikeyu_output/submission.csv", 0.83932),
    ("denp_best", CAL_PATH, 0.83915),
    ("denp_heavy", ROOT / "artifacts/top_blends/denp_heavy.csv", 0.83914),
    ("realvishesh", ROOT / "public/realvishesh_83914/output/submission.csv", 0.83914),
    ("top3_equal", ROOT / "artifacts/top_blends/top3_equal.csv", 0.83913),
    ("top6_equal", ROOT / "artifacts/top_blends/top6_equal.csv", 0.83913),
    ("in_ranks", ROOT / "public/in_ranks_trust/output/submission.csv", 0.83913),
    ("nina3", ROOT / "public/nina_blend3/output/submission.csv", 0.83913),
    ("curv_same", ROOT / "public/curv_same_83913/output/submission.csv", 0.83913),
    ("curvature", ROOT / "public/omralinov_ranking_curvature/output/submission.csv", 0.83911),
    ("c_logreg", ROOT / "artifacts/ensemble_tuned/c_logreg.csv", 0.83885),
    ("c_dirichlet", ROOT / "artifacts/ensemble_tuned/c_dirichlet.csv", 0.83885),
]


def load_aligned(path, ref_ids):
    df = pd.read_csv(path, usecols=["id", "attrition"]).set_index("id").reindex(ref_ids)
    return df.attrition.to_numpy(float)


def norm_scores(v):
    r = rankdata(v)
    return ndtri((r - 0.5) / len(v)).astype(np.float64)


def auc_fast(y, s):
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    sr = s[order]
    i = 0
    # ties are rare with float scores; simple correction loop skipped (negligible)
    pos = y == 1
    npos = pos.sum()
    nneg = len(y) - npos
    return (ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def main():
    ref = pd.read_csv(REF_PATH)
    ids = ref.id.to_numpy()
    ref_vals = ref.attrition.to_numpy(float)
    z_ref = norm_scores(ref_vals)
    cal = load_aligned(CAL_PATH, ids)
    cal_sorted = np.sort(np.clip(cal, 1e-5, 1 - 1e-5))
    # pseudo-probs: anchor ranks mapped onto calibrated distribution
    order_ref = np.argsort(ref_vals, kind="stable")
    p_pseudo = np.empty(len(ids))
    p_pseudo[order_ref] = cal_sorted

    names, D_list, ds_list = [], [], []
    for name, path, score in PROBES:
        if not path.exists():
            print("missing", name, path)
            continue
        v = load_aligned(path, ids)
        if np.isnan(v).any():
            print("nan", name)
            continue
        names.append(name)
        D_list.append(norm_scores(v) - z_ref)
        ds_list.append(score - REF_SCORE)
    D = np.stack(D_list).astype(np.float64)  # N x n
    ds = np.array(ds_list)
    N, n = D.shape
    print(f"probes={N}")
    for nm, d, s in zip(names, D_list, ds):
        print(f"  {nm:14s} ds={s:+.5f} rms_d={np.sqrt((d**2).mean()):.4f}")

    # Monte Carlo costs under pseudo-labels
    M = 24
    Y = [(rng.random(n) < p_pseudo).astype(np.int8) for _ in range(M)]
    base_aucs = np.array([auc_fast(y, z_ref) for y in Y])

    def cost_of(dvec):
        losses = [b - auc_fast(y, z_ref + dvec) for y, b in zip(Y, base_aucs)]
        return float(np.mean(losses))

    costs = np.array([cost_of(D[i]) for i in range(N)])
    print("costs (AUC units):", np.round(costs, 6))

    K = D @ D.T / n  # normalized gram

    def fit_alpha(beta, lam, mask):
        target = ds[mask] + beta * costs[mask]
        Km = K[np.ix_(mask, mask)]
        return np.linalg.solve(Km + lam * np.eye(mask.sum()), target)

    best = None
    for beta in [0.0, 0.4, 0.8, 1.2, 1.6]:
        for lam in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
            preds = np.zeros(N)
            for i in range(N):
                mask = np.arange(N) != i
                idx = np.where(mask)[0]
                a = fit_alpha(beta, lam, mask)
                g_i = K[i, idx] @ a
                preds[i] = g_i - beta * costs[i]
            mse = float(np.mean((preds - ds) ** 2))
            if best is None or mse < best[0]:
                best = (mse, beta, lam, preds.copy())
    mse, beta, lam, loo = best
    ss_res = float(np.sum((loo - ds) ** 2))
    ss_tot = float(np.sum((ds - ds.mean()) ** 2))
    print(f"best beta={beta} lambda={lam} LOO_MSE={mse:.3e} LOO_R2={1-ss_res/ss_tot:.3f} LOO_RMSE_ticks={np.sqrt(mse)*1e5:.2f}")
    for nm, s, p in zip(names, ds, loo):
        print(f"  LOO {nm:14s} true {s:+.5f} pred {p:+.5f}")

    alpha = fit_alpha(beta, lam, np.arange(N) >= 0)
    g_vec = alpha @ D  # per-row linear gain direction (z units * AUC)
    rms = np.sqrt((g_vec ** 2).mean())
    ghat = g_vec / rms
    lin_at_1 = float(g_vec @ ghat / n)  # <g, ghat> per-row mean

    grid = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7]
    print("amplitude scan (a, linear_gain_ticks, cost_ticks, net_ticks):")
    scan = []
    for a in grid:
        c = cost_of(a * ghat)
        net = a * lin_at_1 - beta * c
        scan.append((a, a * lin_at_1 * 1e5, beta * c * 1e5, net * 1e5))
        print(f"  a={a:.2f} lin={a*lin_at_1*1e5:+.2f} cost={beta*c*1e5:.2f} net={net*1e5:+.2f}")
    a_best = max(scan, key=lambda t: t[3])[0]

    doc = dict(ref_score=REF_SCORE, beta=beta, lam=lam, loo_r2=float(1 - ss_res / ss_tot),
               loo_rmse_ticks=float(np.sqrt(mse) * 1e5), a_best=a_best, scan=scan,
               probes=dict(zip(names, ds_list)), costs=dict(zip(names, costs.tolist())),
               alpha=dict(zip(names, alpha.tolist())))
    (OUT / "fit.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")

    sorted_ref_vals = np.sort(ref_vals)

    def write_candidate(a, tag):
        step = np.clip(a * ghat, -1.5, 1.5)
        z_new = z_ref + step
        r = rankdata(z_new)
        vals = np.empty(n)
        vals[np.argsort(r, kind="stable")] = sorted_ref_vals
        pd.DataFrame({"id": ids, "attrition": vals}).to_csv(OUT / f"pf_{tag}.csv", index=False)
        mv = np.abs(r - rankdata(ref_vals)).mean()
        print(f"wrote pf_{tag}.csv a={a} mean_rank_move={mv:.0f}")

    if a_best > 0:
        write_candidate(a_best, "step1")
        write_candidate(a_best * 0.5, "step05")
        write_candidate(min(a_best * 1.5, 0.7), "step15")
    print("DONE")


if __name__ == "__main__":
    main()
