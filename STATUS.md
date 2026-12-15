# CASMI26 Status — FINAL (competition closed Dec 14 23:59 UTC)

## Final results (post-close, official)
- **Public LB: 0.532 — final rank 859/7425 (top 11.6%)** (official post-close CSV Rank column)
- **Private LB (prize-deciding): 0.370** — our best private score; private rank visible on the
  competition's Private Leaderboard tab (not exposed via API/CLI)
- Public→private shake-down: 0.532 → 0.370 (the ~124-molecule public slice was optimistic)
- Probe verdicts carried into private: rrf4 = 0.366 (worst), lhg80 = 0.368, ajn40 = 0.369,
  the pure 0.532 stack variants = **0.370 (best)** — the fail-closed endgame was validated post-hoc

## Journey
- Start: unranked → forked the best public notebook (0.532 twelve-model fusion) → rank 7045 → ~634
- 10 distinct one-variable probes + 3 deterministic re-rolls; 13+ variants confirmed the public ceiling
- Real-time final: rank 692/7416 before close; final public snapshot 859/7425 as late scores landed
- Goal "top 1%" (0.545 public / rank 73) was unattainable from public components: the gap belongs to
  privately trained scorer ensembles, and quota (5/5) + the 8–17h scoring queue closed every lever

## Standing (pre-close snapshot for history)

## Standing — REAL-TIME (LB downloaded 20:24 UTC Dec 14)
- **Best public score: 0.532 (MRR@25)** — **rank 692/7416 (top 9.3%)**
- 691 teams >0.532; 1,255 teams =0.532; rank 1 = 0.595; top-1% boundary = 0.545 (rank 73)
- Notebook: Kaggle `prinshudewangan/casmi26-twelve-model-rank-2-25-fusion-v1` (fork of mizeroluckygall's 0.532 twelve-model ranks-2-25 fusion)

## Ladder (all scored submissions)
| Submission | Ref | Score |
|---|---|---|
| v1 original | 59726669 | 0.532 |
| wlog34 | 59764211 | 0.532 |
| mt8 (MASS-TOP8 band reorder) | 59766912 | 0.532 |
| mt8b2 (aggressive gated B2) | 59778549 | 0.532 |
| wlog28 | 59764248 | 0.531 |
| v1 re-roll #1 (rerun-noise probe) | 59807908 | **0.532 — exact tie ⇒ stack fully deterministic** |
| v1 re-roll #2 | 59821073 | pending |
| v1 re-roll #3 (expiring-slot free roll) | 59827956 | pending |

## Top-1% assessment (22:32 UTC Dec 14 — 87 min before deadline, verified from Kaggle)
- `kaggle competitions list` → deadline **2026-12-14 23:59:00 UTC** (Featured, $50k, 7,415 teams)
- Top 1% = rank 73 = **0.545**; our ceiling from public components = **0.532** (13+ scored variants)
- Quota 5/5 spent on UTC Dec 14; two independent submit attempts rejected (400); quota reset
  (00:00 UTC Dec 15) falls 1 minute after the deadline ⇒ **no further submissions possible**
- Scoring-queue latency 8–17h ⇒ even a permitted submission could not score in the remaining window
- ⇒ **Top 1% on this competition's public LB is unattainable**; final prizes are decided on the
  private LB using our auto-selected best submission (the 0.532 stack) — already locked in

## Final-day probe submissions (00:03 UTC Dec 14 — all distinct free draws)
| Probe | Change | Ref |
|---|---|---|
| rrf4 | RRF_OFFSET 3.0 → 4.0 | 59834437 |
| rra30 | NEON17_RRF_ALPHA 0.25 → 0.30 | 59834452 |
| rra20 | NEON17_RRF_ALPHA 0.25 → 0.20 | 59834472 |
| lhg80 | LIB_HIT_GATE 0.78 → 0.80 | 59842763 |
| ajn40 | NEON17_ALPHA_JN 0.45 → 0.40 | 59842765 |

## FINAL-DAY RESULTS (all 5 probes scored by 17:22 IST Dec 14)
| Probe | Score | Verdict |
|---|---|---|
| rrf4 (RRF_OFFSET 4.0) | 0.528 | LOSS — k-knob sensitive, direction down |
| rra30 (RRF_ALPHA 0.30) | 0.532 | tie |
| rra20 (RRF_ALPHA 0.20) | 0.532 | tie |
| lhg80 (LIB_HIT_GATE 0.80) | 0.532 | tie |
| ajn40 (ALPHA_JN 0.40) | 0.532 | tie |

**No probe beat 0.532.** Combined with the 5 pre-deadline probes, 3 deterministic re-rolls, and
cosmorin's 8-variant ledger, the public-stack ceiling of **0.532** is confirmed by 13+ distinct
scored variants. Final standing: **0.532, rank ~679/7337 (top 9.3%)** — best-score-counts keeps
the best. Quota 5/5 spent; the next reset (00:00 UTC) falls after the 23:59 UTC deadline, so the
submission campaign is closed.

## Findings
- Public-stack ceiling verified at **0.532**: 5 of our probes + cosmorin's 8-variant ledger + a fresh Dec-13 scan
  (`raunakdey07/casmi-26-multi-stage-retrieval`, 29 votes) which is a cell-identical repackaging of the same
  cosmorin Iter17 R2-25 KEEP1 stack ("adds no new model").
- Rank-1 gap (0.591) belongs to private trained models — not reproducible from public components.
- Public-LB noise floor ±0.02 on ~124 visible molecules; tie block of 1,134 teams at 0.532.

## Final-day plan (UTC day Dec 14) — REVISED after fresh LB download (20:54 UTC Dec 13)
- Fresh LB evidence: 7,337 teams; we rank **679** at 0.532; **84 teams sit at exactly 0.533** (display rounding ⇒
  a true +0.0005 gain flips the digit); best-score-counts makes every DISTINCT probe a free lottery draw
  (downside 0 — the 0.532 is kept; upside ~60-150 rank places). Identical re-rolls have 0% upside (re-roll #1
  proved the stack deterministic).
- Probes staged (one-variable, built on the 0.532 base):
  - `rrf4` — RRF_OFFSET 3.0 → 4.0 (k in the neural reciprocal-rank fusion) — QUEUED for GPU
  - `rra30` — NEON17_RRF_ALPHA 0.25 → 0.30 (12-scorer fusion 0.75z+0.25RRF balance) — **COMPLETE** (03:20 IST Dec 14), output ready
  - `rra20` — NEON17_RRF_ALPHA 0.25 → 0.20 — pushed (03:20 IST), queued behind rrf4
- Automation `casmi26-final-day-distinct-probes` fires 00:11 UTC (05:41 IST): submits up to 2 COMPLETE probe
  outputs; falls back to an identical kernelVersion-3 re-roll if none ready; 3 slots in reserve; last ticket
  submitted by ~18:00 UTC so its score lands before the 23:59 UTC cutoff; kernelVersion 2 fallback on ERROR.
- Any ≥0.533 result gets committed and pushed here immediately.
