# S6E12 campaign status

Last verified: 2026-12-17 ~03:30 UTC

## Objective and leaderboard

- Metric: ROC-AUC; deadline: 2026-12-31 23:59 UTC; limit: 5 submissions/day.
- Current team: **Prinshu Dewangan**, public **rank 31 / 1,885**, best public score **0.83907**.
- Leader: URAD, **0.84164**. Second: NUDTDMNYN, 0.83958.
- Verified leaderboard snapshot: `leaderboard_latest/leaderboard.csv`.

## Scored submissions (newest first)

| UTC | Candidate | Public AUC | Decision |
|---|---|---:|---|
| Dec 16 18:41 | Anchor + diverse holdout rank blend w=0.15 | 0.83898 | reject |
| Dec 16 18:41 | Anchor + diverse holdout rank blend w=0.30 | 0.83881 | reject |
| Dec 16 18:41 | Anchor + diverse holdout rank blend w=0.50 | 0.83847 | reject |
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
- TabPFN-3.5 fold 0, raw 27 features, 420k context: **0.834888170** vs anchor fold 0.837745063; best rank/logit/probability blend gain only +0.0000016–0.0000017 at 2–3%. Rejected; output `kaggle_tabpfn_raw420/output_v1_complete/tabpfn35_raw420k/fold0.npz`.
- Dimitrios + GIRAFFE residual combination `d_g_hyb_s0.200`: OOF +0.00003127, consistent across meta seeds 42/7/2026, but public 0.83904. Rejected.
- Direct-AUC pairwise blend: nested mean +0.000009, public tied at 0.83907.

## Current experiments

1. **TabPFN full-context route retired**: v1/v2 OOM during KV-cache construction; v3 `low_memory` fit succeeded but prediction OOMed even at batch 1024 (`TabPFNCUDAOutOfMemoryError`, 14.53/14.56 GB used). A single T4 cannot predict from a 560k tabular context. No API token for TabPFN server inference and dual-T4 provisioning was unavailable.
2. **Diverse holdout rank blends**: the public holdout model differed by Spearman 0.00554 from the anchor but its own CV was only ~0.8356. Anchor blends at w=0.15/0.30/0.50 scored 0.83898/0.83881/0.83847, all worse than 0.83907. Kaggle rejected a negative-contrast file with HTTP 400; no score.
3. **Reliable scoring notebook** (`prinshudewangan/s6e12-reliable-best-submission`): **COMPLETE**. Its output is schema-valid, 299,867 rows, IDs match `sample_submission.csv`, and it is byte-identical to the verified 0.83907 artifact (SHA-256 `921a28ade4b0be06a5c493d714684b49d2e7a55e5bb8c68cd891cb2351d598d3`). This replaces the repeatedly failing TabPFN notebook with a dependable scoring artifact.
4. **CPU full-context TabPFN** (`prinshudewangan/s6e12-tabpfn-cpu-full560`, source `kaggle_tabpfn_cpu/tabpfn_cpu_full560.py`): version 1 failed on an index-mask bug (`!=` against index array); fixed to `~np.isin`. Version 2 is RUNNING and uses CPU RAM instead of VRAM, TabPFN-3.5-Fast, full ~560k context, `fit_preprocessors`, batch 64, and resumable partial predictions. First run writes fold-0 validation predictions; only if they beat 0.837745 will a second run generate test predictions.
5. **XGBoost GA2M 10-fold** (`prinshudewangan/s6e12-xgb-cpu-10fold-ga2m`, generated from `train_xgb_te10.py` via `make_kaggle_xgb_script.py`): GPU attempts died after two folds; local CPU runs were killed by harness restarts. Kaggle notebook v1 failed before training because imported helper code tried to mkdir under read-only `/kaggle/src`; v2 failed because competition data was searched under `/kaggle/working` instead of `/kaggle/input`. Generator now fixes both; version 3 is RUNNING and writes per-fold OOF/test artifacts. Judged by full OOF plus marginal anchor blend before any submission.
6. **Next recommended step**: evaluate CPU full-context fold 0 and XGBoost 10-fold OOF; only a model that beats the 0.837787 anchor OOF and has a plausible public gain gets a submission. Otherwise preserve 0.83907.

## Reproduce / inspect

- Main data: `data/train.csv`, `data/test.csv`.
- Scripts: `train_struct_lgb.py`, `train_hybrid_gentf.py`, `analyze_oof_bank.py`, `build_residual_ensemble.py`, `train_auc_blend.py`.
- Cloud source: `kaggle_tabpfn/tabpfn35_context420k.py` and `kernel-metadata.json`.
- Experiment artifacts and audits: `artifacts/`.
- Public code/prediction provenance: `public/`.

## Submission discipline

Do not spend slots on models that only tie or lose OOF, or on small residual variants of `d_g_hyb` after its public failure. Preserve at least one robust final candidate with clean OOF evidence; public leaderboard selection is noisy and final ranking is private.
