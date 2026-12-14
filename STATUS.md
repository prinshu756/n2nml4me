# CASMI26 Status — final day (Dec 14, deadline 23:59 UTC)

## Standing
- **Best public score: 0.532 (MRR@25)** — rank ~666/7333 (top 9.1%)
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

## Final-day probe submissions (00:03 UTC Dec 14 — all distinct free draws)
| Probe | Change | Ref |
|---|---|---|
| rrf4 | RRF_OFFSET 3.0 → 4.0 | 59834437 |
| rra30 | NEON17_RRF_ALPHA 0.25 → 0.30 | 59834452 |
| rra20 | NEON17_RRF_ALPHA 0.25 → 0.20 | 59834472 |
| lhg80 | LIB_HIT_GATE 0.78 → 0.80 | pending submission (kernel COMPLETE expected ~07:30 IST) |
| ajn40 | NEON17_ALPHA_JN 0.45 → 0.40 | pending submission (kernel COMPLETE expected ~07:30 IST) |

Automation `casmi26-new-probe-submissions` fires 08:45 IST: submits lhg80/ajn40 outputs (last 2 of the
5-slot day), resubmits on any ERROR (v2 fallback), pushes any ≥0.533 here immediately, and posts the
day's ladder update.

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
