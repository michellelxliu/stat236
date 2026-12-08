# Mixed-SCORE (K = 2) on all 4,299 parents

Fit Mixed-SCORE K=2 on each parent's train co-occurrence (rank<=5). Pure = membership >=0.9; interior = 0.2..0.8. Distinct ends: exclusive held-out contexts (cutoff 2), excess TV>=0.25, perm p<=0.05. No shuffled-interior control in this full run (unlike the 7-parent pilot). Pure neurons: up to 5 per end. Parent bootstrap B=2000.

**Distinct ends:** 334 / 4299 parents.
**Parents with at least one interior pass:** 147 / 334.

| unit | passes / n | rate [95% CI] |
|---|---|---|
| interior | 1064/12463 | 8.5% [6.7, 10.4] |
| pure ends (≤5/side) | 13/2293 | 0.6% [0.2, 1.1] |
| popularity | 27/12463 | 0.2% [0.0, 0.5] |

Interior − pure: **+8.0** points [+6.0, +10.2].
Interior − popularity: **+8.3** points [+6.5, +10.2].

## By parent size (distinct-ends parents only)

| size | parents | interior | pure | popularity |
|---|---|---|---|---|
| 8-16 | 40 | 5/204 (2.5%) | 1/209 (0.5%) | 0/204 (0.0%) |
| 17-32 | 87 | 47/1151 (4.1%) | 0/518 (0.0%) | 0/1151 (0.0%) |
| 33-64 | 108 | 148/3124 (4.7%) | 0/748 (0.0%) | 0/3124 (0.0%) |
| 65-344+ | 99 | 864/7984 (10.8%) | 12/818 (1.5%) | 27/7984 (0.3%) |

## Reading

- On the full set, **interior neurons pass the correlational purpose screen more often than pure-end neurons and popularity matches**. This reverses the small 7-parent pilot (interior 4.2% vs pure 7.3%), which was under-powered on pure ends (55 units).
- This is still **correlational** (next-token distributions on held-out contexts). It does not show that interior neurons do two causal jobs.
- No shuffled-label control was re-run on all 334 parents (cost). The pilot’s shuffled rate was 0.5%.

Per-parent table: `purpose_score_each.md`. Raw rows: `purpose_score_each.jsonl`.
