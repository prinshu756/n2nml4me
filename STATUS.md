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

## Findings
- Public-stack ceiling verified at **0.532**: 5 of our probes + cosmorin's 8-variant ledger + a fresh Dec-13 scan
  (`raunakdey07/casmi-26-multi-stage-retrieval`, 29 votes) which is a cell-identical repackaging of the same
  cosmorin Iter17 R2-25 KEEP1 stack ("adds no new model").
- Rank-1 gap (0.591) belongs to private trained models — not reproducible from public components.
- Public-LB noise floor ±0.02 on ~124 visible molecules; tie block of 1,134 teams at 0.532.

## Final-day plan (UTC day Dec 14)
- 00:11 UTC: automation fires — 2 fresh kernelVersion-3 re-roll tickets (non-decreasing, best-score-counts);
  3 slots held in reserve for spaced rolls; last ticket timed so its score lands before 23:59 UTC cutoff.
- Fallback on any ERROR: kernelVersion 2 (the proven 0.532 run).
- Any ≥0.533 result gets committed and pushed here immediately.
