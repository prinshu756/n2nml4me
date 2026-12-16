# S6E12 campaign status

Last verified: 2026-12-16 ~17:35 UTC

## Objective and leaderboard

- Metric: ROC-AUC; deadline: 2026-12-31 23:59 UTC; limit: 5 submissions/day.
- Current team: **Prinshu Dewangan**, public **rank 31 / 1,885**, best public score **0.83907**.
- Leader: URAD, **0.84164**. Second: NUDTDMNYN, 0.83958.
- Verified leaderboard snapshot: `leaderboard_latest/leaderboard.csv`.

## Scored submissions (newest first)

| UTC | Candidate | Public AUC | Decision |
|---|---|---:|---|
| Dec 16 00:59 | Direct-AUC residual blend, nested +0.000009 | 0.83907 | tied; not an improvement |
| Dec 16 00:59 | Updated Part4 public anchor | 0.83907 | current best |
| Dec 15 23:28 | Diverse transformer/HybGen residual s0.20, OOF +0.000031 | 0.83904 | reject: OOF gain did not transfer |
| Dec 15 22:44 | 3-way + 4% GIRAFFE HybGen 1M | 0.83906 | tied previous |
| Dec 15 22:34 | Residual-enhanced public OOF rank ensemble | 0.83906 | tied previous |
| Dec 15 22:34 | Part4 265 OOF + GenTF anchor | 0.83906 | previous best |
| Dec 15 22:12 | Public 284-member nested stack v8 | 0.83890 | reject |

## Model evidence

- Data: 699,689 train / 299,867 test, 27 predictors, no missing values, positive rate 17.79%.
- Part4 anchor OOF: **0.8377872089526549** (`public/series_artifacts/part4_stack_p4_oof.csv`).
- `struct_lgb_v1`: OOF **0.836182900**; every tested rank blend with Part4 was worse. Rejected.
- Hybrid GenTF fold 0: **0.836776092**; anchor fold 0 = 0.837745063. Best tiny 2% blend delta only +0.0000004, not meaningful.
- Hybrid full 5-fold OOF: **0.836850642**. Partial 0–3 blend delta peaked at +0.00000131; rejected.
- TabPFN-3.5 fold 0, 420k context with 39 features: **0.833873664** vs anchor fold AUC 0.837745063; every tested anchor blend (1%–100%) was worse. 280k context: **0.833324070**, also worse. Both rejected. Outputs: `kaggle_tabpfn/output_v3_complete/tabpfn35_context420k/fold0.npz` and `kaggle_tabpfn280/output_v1_complete/tabpfn35_context280k/fold0.npz`.
- Original-5k field-token surrogate LLR: competition-train AUC **0.724761718** and best anchor rank-blend gain only +0.00000335 at 0.5% weight. Rejected as a direct stack member.
- Dimitrios + GIRAFFE residual combination `d_g_hyb_s0.200`: OOF +0.00003127, consistent across meta seeds 42/7/2026, but public 0.83904. Rejected.
- Direct-AUC pairwise blend: nested mean +0.000009, public tied at 0.83907.

## Current experiments

1. **Raw TabPFN-3.5 500k probe** (`prinshudewangan/s6e12-tabpfn35-raw-500k`): failed with CUDA OOM; no predictions.
2. **Raw TabPFN-3.5 420k probe** (`prinshudewangan/s6e12-tabpfn35-raw-420k`, source `kaggle_tabpfn_raw420/tabpfn35_raw420k.py`): Kaggle T4 run launched ~17:30 UTC with raw 27 columns, native categoricals only, expanded-segment allocator, and the proven 420k context. This is the last TabPFN context probe unless fold 0 clearly beats the anchor fold.
3. **Next recommended step**: if raw-420k improves fold-0 AUC over 0.837745, extend it to five folds and test the validated residual blend; otherwise keep the 0.83907 anchor and move to a different model family.

## Reproduce / inspect

- Main data: `data/train.csv`, `data/test.csv`.
- Scripts: `train_struct_lgb.py`, `train_hybrid_gentf.py`, `analyze_oof_bank.py`, `build_residual_ensemble.py`, `train_auc_blend.py`.
- Cloud source: `kaggle_tabpfn/tabpfn35_context420k.py` and `kernel-metadata.json`.
- Experiment artifacts and audits: `artifacts/`.
- Public code/prediction provenance: `public/`.

## Submission discipline

Do not spend slots on models that only tie or lose OOF, or on small residual variants of `d_g_hyb` after its public failure. Preserve at least one robust final candidate with clean OOF evidence; public leaderboard selection is noisy and final ranking is private.
