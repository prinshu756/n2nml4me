# S6E12 campaign status

Last verified: 2026-12-20 ~19:30 UTC (tuned ensemble submitted; LoRA fold0 launched)

## Objective and leaderboard

- Metric: ROC-AUC; deadline: 2026-12-31 23:59 UTC; limit: 5 submissions/day.
- Current team: **Prinshu Dewangan**, public **rank 79 / 2,268**, best public score **0.83915**.
- Leader: Some Blend, **0.84187**. Second: proofbytrustmebro, 0.84184.
- Verified leaderboard snapshot: `leaderboard_dec19/leaderboard.csv`.

## Scored submissions (newest first)

| UTC | Candidate | Public AUC | Decision |
|---|---|---:|---|
| Dec 20 19:17 | denp_heavy top blend | 0.83914 | reject |
| Dec 20 19:17 | top6_equal / top3_equal blends | 0.83913 | reject |
| Dec 20 19:17 | tuned ensemble logreg + dirichlet metas | 0.83885 | reject: bank-heavy weights hurt public |
| Dec 19 21:57 | denpugovkin GenTF update | 0.83915 | current best |
| Dec 19 21:57 | realvishesh rank blend explained | 0.83914 | reject |
| Dec 19 21:57 | curvature+same-pipeline / in-ranks-trust / nina2025 blend | 0.83913 | reject |
| Dec 18 12:24 | Curvature + super-bank blend w0.05 | 0.83910 | reject |
| Dec 18 12:23 | Public ranking curvature (omralinov) | 0.83911 | current best |
| Dec 18 12:23 | Curvature + super-bank blend w0.15 | 0.83910 | reject |
| Dec 18 12:23 | Curvature + super-bank blend w0.30 | 0.83909 | reject |
| Dec 18 12:23 | 390-model super-bank 50/50 blend | 0.83903 | reject: OOF gain did not transfer |
| Dec 17 11:04 | Updated Part4 265-OOF GenTF anchor | 0.83908 | previous best |
| Dec 17 11:03 | Updated anchor + same-pipeline contrasts w=0.25 | 0.83907 | reject |
| Dec 17 11:03 | Updated anchor + who-carries stack w=0.25 | 0.83907 | reject |
| Dec 17 11:01 | Consensus-bounded rank update V11 | 0.83907 | reject |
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
4. **CPU full-context TabPFN** (`prinshudewangan/s6e12-tabpfn-cpu-full560`): fit completed in 3 s on CPU, but batched prediction from a 560k context was too slow and the kernel was CANCELLED with no prediction artifact. Route rejected.
5. **XGBoost GA2M 10-fold** (`prinshudewangan/s6e12-xgb-cpu-10fold-ga2m`): Kaggle CPU version 3 completed all 10 folds and wrote OOF/test/submission before a harmless final error trying to read a missing local anchor path. Full OOF **0.836265991** vs Part4 anchor 0.837787209; best rank-blend gain only +0.0000009 at w=0.02. Rejected.
6. **New stronger public artifacts found**: `omralinovtllama/s6e12-rank-stability` reports public **0.83913** and `omralinovtllama/s6e12-ranking-curvature` reports **0.83911**. The latter's `submission.csv` is downloaded and schema-valid; the former has no downloadable output, but can be submitted as a code competition submission from kernel version 3 (fallback versions 2/1). Today's quota was already exhausted, so these are queued for 2026-12-18 00:05 UTC.
7. **390-model super-bank stack** (`stack_dariush_bank.py`, dataset `dariushafshar/s6e12-oof-super-bank`): nested-CV stack OOF **0.837835527** vs anchor 0.837787209. A 50/50 rank blend reaches **0.837882913**, with **5/5 folds better**, mean delta +0.0001016, SE 0.0000113. Candidate `artifacts/dariush_super_stack/dariush_blend_w0.500.csv` is schema-valid. Queued for the quota reset. `refine_super_bank_blend.py` tested adding transformer residuals: nested mean gain −0.000002 and full gain +0.0000012, so the extra terms were rejected. `meta_lightgbm_super_bank.py` tested a nonlinear LightGBM meta over the bank: OOF 0.837757 and best anchor blend 0.837803, both below the linear 50/50 blend; rejected. `auc_direct_super_bank.py` tested pairwise-AUC-optimized weights: nested mean 0.837730, also below the robust blend's fold mean 0.837890; rejected. `auc_surrogate_history.py` fit a surrogate to 15 scored rank-move submissions: LOO correlation 0.779, MAE 0.000094, but its proposed rank move predicts only 0.839031, below the 0.83908 anchor; rejected.
8. **Manual attempts 21:43/23:03 UTC Dec17 (quota-blocked), then 12:22 UTC Dec18 reset queue executed manually**: code-submission for rank-stability v1 repeatedly returned gateway `Permission 'kernelSessions.get' was denied`, and direct Kaggle API `competition_submit_code` returned HTTP 403 Forbidden — another user's kernel cannot be code-submitted from this account, so the 0.83913 artifact could not be submitted. All four local files submitted successfully Dec18: curvature **0.83911** (new best), curv+superbank w0.15 0.83910, w0.30 0.83909, super-bank blend 0.83903; w0.05 was PENDING at last check. Rank slid to 86/2,131 as the field scored. `greedy_residual_bank.py` nested greedy additions: 0.837853 < base 0.837883, rejected. `audit_other_folds.py` (78 ten-fold members): best pooled gain only +0.000007 (4/5 folds), candidate saved but marginal. Dec18 quota is now exhausted (5 used); next reset 2026-12-19 00:01 UTC.
9. **New stronger public artifacts downloaded/validated Dec18** (all schema-OK, 299,867 rows): denpugovkin GenTF update **0.83915** (`public/denpugovkin_83915/output/submission.csv`, OOF v33 0.837800 vs anchor 0.837787), realvishesh rank blend **0.83914**, superduperspacezebra curvature+same-pipeline **0.83913**, omralinov In-Ranks-We-Trust **0.83913** (`public/in_ranks_trust/output/submission.csv` — direct file download works, unlike rank-stability), nina2025 blend **0.83913**. Manual queue executed 2026-12-19 21:57 UTC (no scheduling): all five scored exactly as authors reported — denpugovkin 0.83915 (best), realvishesh 0.83914, curv+same/in-ranks/nina 0.83913. Rank-stability v1 remains unsubmittable (gateway permission denied / direct API 403).
10. **Top-scorer blends prepared** (`make_top_blends.py` → `artifacts/top_blends/`): top3_equal, top6_equal, denp_real, weighted_521, denp_heavy — all schema-validated. Components are near-duplicates (rank distances 1e-5–6e-5), so expected public delta is tiny. Dec19 quota exhausted (5 used at 21:57 UTC); submit these five at the Dec20 00:01 UTC reset. Executed Dec20 19:17 UTC (manual, no scheduling): denp_heavy 0.83914, top3/top6 0.83913 — all below denpugovkin alone 0.83915.
11. **Tuned ensemble + LoRA path** (`train_ensemble_tuned.py`, `train_gentf_lora.py`): RandomizedSearchCV over 6 OOF banks — Dirichlet weights (bank390 0.57, anchor 0.23, denp_v33 0.19) CV 0.837894, logreg C=1.006 CV 0.837884, LightGBM meta 0.837818. Weights saved to `artifacts/ensemble_tuned/weights.json` (+ `lightgbm_meta.txt`). Both submitted candidates scored only 0.83885 public — rejected; weights retained so the score cannot be lost. LoRA GenTF (AdamW, random search over rank/lr/alpha/dropout, bf16 autocast, adapters saved) launched on fold 0 in background. Re-attempted denpugovkin file at user's request Dec18 12:44 and again 22:17 UTC: CLI submit returned HTTP 400 both times and direct API returned 403 `competitions.participate` denied; submissions list confirms 5 accepted Dec18 (12:23x4 + 12:24 w0.05=0.83910 COMPLETE). Kaggle quota resets 00:00 UTC.

## Reproduce / inspect

- Main data: `data/train.csv`, `data/test.csv`.
- Scripts: `train_struct_lgb.py`, `train_hybrid_gentf.py`, `analyze_oof_bank.py`, `build_residual_ensemble.py`, `train_auc_blend.py`.
- Cloud source: `kaggle_tabpfn/tabpfn35_context420k.py` and `kernel-metadata.json`.
- Experiment artifacts and audits: `artifacts/`.
- Public code/prediction provenance: `public/`.

## Submission discipline

Do not spend slots on models that only tie or lose OOF, or on small residual variants of `d_g_hyb` after its public failure. Preserve at least one robust final candidate with clean OOF evidence; public leaderboard selection is noisy and final ranking is private.
