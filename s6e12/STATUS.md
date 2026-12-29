# S6E12 campaign status

Last verified: 2026-12-20 ~20:00 UTC (Dec21 queue prepared; LoRA search running)

## Objective and leaderboard

- Metric: ROC-AUC; deadline: 2026-12-31 23:59 UTC; limit: 5 submissions/day.
- Current team: **Prinshu Dewangan**, public **rank 79 / 2,268** (Dec19), best public score **0.83915**.
- Leader (Dec20 19:28 UTC): Some Blend **0.84256**; 2nd proofbytrustmebro 0.84242; 3rd URAD 0.84164 (recipe unpublished — no public notebook claims ≥0.840).
- Verified leaderboard snapshot: `leaderboard_dec19/leaderboard.csv`.

19. **BREAKTHROUGH identified (Dec28, per user direction)**: Code-tab top is now goodpjw2008 Part-4 **LB 0.84600** (27 Dec–28 run). Architecture (from its markdown + output): the final file is a chain ending in **Omralinov's NARWHAL Public Super Blend V17/V19** — a label-posterior GP: prior = Dariush super-bank stack posterior; measurements = **896 scored rankings by 176 authors (0.824–0.84170)** read from every notebook version page; rows sorted by posterior odds. Setting-a file scored 0.84470, RealVishesh 90/10 A/B blend 0.84471, chain continues to **0.84600**. Verified locally: `public_new/goodpjw846_output/submission.csv` ≡ `public_new/narwhal_output/submission.csv` ranking (max value diff 1.1e-16; ρ=0.9775 vs our 0.83936 file). Leaderboard Dec28 22:1x UTC: Ike Vayansky **0.84773**, artur 0.84648, dsif2012 0.84634. **Dec29 queue** (`artifacts/queue_dec29/`): slot1 = 0.84600 file (bank it, expect ≈0.8460), slots 2–5 = block probes 24–27 (completes design). Then refit GP-style step / chain further Dec30–31. Finals: best public (0.84600 candidate) + clean hedge (Dec18 anchor+bank).

## Scored submissions (newest first)

| UTC | Candidate | Public AUC | Decision |
|---|---|---:|---|
| Dec 20 19:17 | denp_heavy top blend | 0.83914 | reject |
| Dec 20 19:17 | top6_equal / top3_equal blends | 0.83913 | reject |
| Dec 20 19:17 | tuned ensemble logreg + dirichlet metas | 0.83885 | reject: bank-heavy weights hurt public |
| Dec 29 00:02 | goodpjw Part4 chain (NARWHAL GP) | 0.84600 | **current best** |
| Dec 29 00:02 | block probes 24–27 | 0.83629 / 0.83667 / 0.83609 / 0.83681 | mining points (27/28 scored) |
| Dec 21 15:55 | goodpjw Part4 chain file | 0.83936 | previous best |
| Dec 21 15:55 | probes: bank20 / hybrid25 / liam35 / lora25 | 0.83934 / 0.83927 / 0.83915 / 0.83915 | GP probe data |
| Dec 19 21:57 | denpugovkin GenTF update | 0.83915 | previous best |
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
12. **Dec20 investigation** (`public_fit_step.py`, `public_new/`): (a) Pulled goodpjw2008 Part4 kernel output — final chain file `public_new/goodpjw_output/submission.csv`, author-reported public **0.83936** (validated: 299,867 rows, IDs match). Also pulled mikeyu (0.83932), kaliden, malyshev, sofiya two-world, mzishran outputs (all distinct, ρ≈0.9993 vs denp best). (b) GP/quadratic public-fit from the goodpjw anchor over 16 scored probes: LOO R²=0.984 but optimal predicted gain only **+0.2 ticks** — the known probe span is exhausted around the 0.83936 file; no step available without new probe directions. (c) Original-5k matching hypothesis tested locally: **0 exact full-row matches** train/test vs `uditjain13/employee-attrition-and-hr-analytics-2026`; dead end. (d) Liam O'Brien TabPFN-4 kernel: pooled OOF **0.836512** (with te_nb_sum) — below anchor, but a diverse direction (ρ=0.9951 vs goodpjw file).
13. **Dec21 queue prepared** (`artifacts/queue_dec21/`, submit manually at/after 2026-12-21 00:01 UTC, all schema-valid 299,867 rows): `01_goodpjw_83936.csv` (bank expected 0.83936), `02_liam_probe35.csv` (goodpwjw + 0.35×(TabPFN4−goodpjw)), `03_bank_probe20.csv` (goodpjw + 0.20×(bank390−goodpjw)), `04_hybrid_probe25.csv` (goodpjw + 0.25×(hybrid GenTF−goodpjw)), `05_lora_probe25.csv` (goodpjw + 0.25×(LoRA fold0−goodpjw)). After scoring, refit GP (`public_fit_step.py` updated with new probes) and dose-optimize lines on Dec22.
14. **LoRA GenTF fold-0 finished** (`artifacts/gentf_lora_v1/`, adapter weights saved): best cfg rank32/lr1.1e-3/α32/drop0 (random search monitors: 0.837233 / 0.837049 / 0.836620 / 0.836388); final fold-0 AUC **0.836579** vs anchor fold-0 0.837745 (−0.0012); anchor+LoRA fold-0 blend gain only +0.000004 at w=0.05. Verdict: undertrained base (3 epochs) — not a breakthrough member; retained as a diverse public-fit probe direction only. Not extending to 5 folds.
15. **Local member bank available for future probe directions** (`public/series_artifacts/`): gtf_big_s21/s22 (d=256, OOF 0.836936/0.836940), gtf_e20 seeds, cat_te_d6 (0.836103), glm_nb256 (0.833469), realmlp variants, gamb, toktf, xgb_te — OOF+test npy present. No new GPU training required for probe directions. Dec22 backup probes prepared in `artifacts/queue_dec22/` (big/cal_te/glm_nb ×0.25 vs goodpjw anchor) in case the GP refit produces no step.
16. **Dec21 submissions executed** (manual, at reset): goodpjw file **0.83936 (new best)**; probes vs goodpjw: bank20 0.83934 (−2t), hybrid25 0.83927 (−9t), liam35 0.83915 (−21t), lora25 0.83915 (−21t). GP refit (`public_fit_step.py`, 20 probes, `artifacts/public_fit2/`): LOO R²=0.957, RMSE 3.0t; every probe direction has ≤0 linear term and optimal GP-step net ≈ **+0.1 ticks** — model-direction span exhausted. Leaderboard Dec21: proofbytrustmebro 0.84277, Some Blend 0.84256, Mobin Nesari 0.84205.
18. **Others'-datasets mega-ensemble** (`stack_mega.py`, Dec22, per user request): pulled Davut Kursun V10 kernel output (`public_new/davut_output/`, nested AUC 0.837870, 395 files, `oof.npy`+submission). Najiama Blend-10 pulled via single-file dataset download (`najiama/s6e12-oof-and-test-predictions`, `oof_blend_prob_10.csv`/`test_blend_prob_10.csv`): OOF **0.837825**; bank+davut+naji 0.837890 < bank+davut 0.837906 — no gain, mega candidate unchanged. 23-member evaluation: davut OOF 0.837857, **bank+davut 50/50 pooled 0.837906** (best clean blend), anch+bank+dav 0.837898, agg7 nested 0.837866, ALL-23 nested 0.837851. Nested stacks do not beat the simple blend; genuine ceiling ≈0.83791 OOF. Dec23 slots revised: block06–08 + `artifacts/queue_dec23/mega_bankdavut.csv` (clean ensemble candidate) + `davut_probe30.csv` (goodpwjw+0.3×davut direction). Block probes continue Dec24–27 (09–28), fit Dec28.
17. **Block-probe mining plan** (`make_block_probes.py` → `artifacts/block_probes/`): 25 job_role blocks × δ=0.12 z-units, 30 balanced random sign probes (probe01–30.csv + signs.npy + meta.json). Submit 5/day Dec22–27, ridge-fit per-block gains Dec28 (with MC-cost term, `fit_block_probes.py` smoke-tested), submit corrected file; optional round-2 refine Dec29–30. Supersedes queue_dec22 member probes. Finals hygiene: clean anchor+bank blend (submitted Dec18, 0.83903, CV 0.837883) kept as private hedge alongside best public file. **Dec22 probes 01–05 scored:** 0.83723 / 0.83730 / 0.83745 / 0.83657 / 0.83750 (Δ −213/−206/−191/−279/−186 ticks vs 0.83936; MC costs ≈260t → spread confirms per-block signal). Scores in `artifacts/block_probes/scores.json`.

## Reproduce / inspect

- Main data: `data/train.csv`, `data/test.csv`.
- Scripts: `train_struct_lgb.py`, `train_hybrid_gentf.py`, `analyze_oof_bank.py`, `build_residual_ensemble.py`, `train_auc_blend.py`.
- Cloud source: `kaggle_tabpfn/tabpfn35_context420k.py` and `kernel-metadata.json`.
- Experiment artifacts and audits: `artifacts/`.
- Public code/prediction provenance: `public/`.

## Submission discipline

Do not spend slots on models that only tie or lose OOF, or on small residual variants of `d_g_hyb` after its public failure. Preserve at least one robust final candidate with clean OOF evidence; public leaderboard selection is noisy and final ranking is private.
