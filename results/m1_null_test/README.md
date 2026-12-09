# m1_null_test: Method 1 sub-structure against the curveball null

Run 2026-12-06 on the VM (CPU, seconds). Two tests:
- **Main (Michelle, 2026-12-06):** per size bin, exact one-sided **paired sign test** of d_c = G_c − ~G_c, each
  parent's held-out gain against the gain of its own curveball-shuffled matrix. Under H0 (no co-activation beyond the
  margins) the real and shuffled matrices are exchangeable, so d_c is symmetric about 0. Ties dropped; Bonferroni over
  the 4 bins (0.0125 per bin).
- **Secondary (Test 2):** per parent, one-sided empirical p-value of G_c against the null gains of all parents in its
  size bin (pooled reference), then Benjamini–Hochberg at FDR 5% over all 4,299 parents.

## Main result: paired sign test

| size bin | parents | real > own null | real < own null | ties | share real > null (untied) | median d | one-sided p |
|---|---|---|---|---|---|---|---|
| 8–16 | 2,528 | 1,200 | 1,276 | 52 | 48% | −0.001 | 0.94 |
| 17–32 | 1,062 | 809 | 206 | 47 | 80% | +0.086 | 2.8 × 10⁻⁸⁵ |
| 33–64 | 478 | 450 | 14 | 14 | 97% | +0.245 | 4.4 × 10⁻¹¹⁴ |
| 65–344 | 231 | 231 | 0 | 0 | 100% | +0.583 | 2.9 × 10⁻⁷⁰ |

H0 rejected in every bin from 17 neurons up; **not** in 8–16, where parents beat their own shuffle about half the time.
With the five original bins the paired test rejects in 65–128 (172/172, p 1.7 × 10⁻⁵²) and 129–344 (59/59,
p 1.7 × 10⁻¹⁸) separately; the paired test has no resolution problem.

**Consequence for the secondary test:** the pooled test's 180 discoveries in the 8–16 bin are not supported by the
paired test. The pooled reference likely fits small parents poorly (their null gains vary a lot, so a real parent can
beat other parents' nulls without beating its own). Report per-parent counts for bins above 16 neurons, or with this
caveat.

## Shared neurons: paired sign test (added 2026-12-07, Michelle: "I want a formal test")
Script `scripts/m1_shared_null_test.py`, outputs in `shared/` (and `shared/sensitivity_five_bins/`).
e_c = shared neurons in parent c (members of >= 2 stable sub-communities, `shared` in the fit JSON) minus the same
count on its own curveball shuffle. H0 per bin: real and shuffle exchangeable, P(e_c > 0) = P(e_c < 0). Exact one-sided
sign test on untied parents, Bonferroni over the 4 bins (0.0125), a separate family from the gain test.

| size bin | parents | e > 0 | e < 0 | ties | parents with shared, real / null | shared neurons, real / null | one-sided p |
|---|---|---|---|---|---|---|---|
| 8–16 | 2,528 | 322 | 3 | 2,203 | 323 / 4 | 442 / 5 | 8.4 × 10⁻⁹² |
| 17–32 | 1,062 | 211 | 0 | 851 | 211 / 0 | 449 / 0 | 3.0 × 10⁻⁶⁴ |
| 33–64 | 478 | 123 | 1 | 354 | 123 / 1 | 527 / 1 | 5.9 × 10⁻³⁶ |
| 65–344 | 231 | 98 | 0 | 133 | 98 / 1 | 567 / 2 | 3.2 × 10⁻³⁰ |

Rejected in every bin; totals 1,985 real vs 8 null. Five bins: 65–128 58/0 (p 3.5 × 10⁻¹⁸), 129–344 40/0 (p 9.1 × 10⁻¹³).

**Confound check:** a shared neuron needs >= 2 stable sub-communities, so a null that rarely splits would have few
shared neurons trivially. It does not explain the result: parents with >= 2 stable sub-communities, real / null, are
759 / 577 (8–16), 374 / 410 (17–32), 163 / 73 (33–64), 129 / 10 (65–344). Among those that split, the share with shared
neurons is 43 / 56 / 75 / 76% real vs 1 / 0 / 1 / 10% null (null 10% = 1 of 10). In small parents the shuffle splits as
often as the real data but its sub-communities almost never overlap.

**Caveats:** most parents are ties (0 shared in both), so the test is about the untied ~16%; the 8–16 bin rejects here
although the gain test does not, so overlap there rests on this count, not on better held-out fit; the count depends on
the membership threshold (0.2).

## Inputs
- Blob `stat236/full_v1_mm/fit_all_v2/hpf_real/p_*.json` and `hpf_null/p_*.json` (4,299 each), fetched with
  `az storage blob download-batch --auth-mode login` (VM identity). These are the fits of `fit_all_v2` (20k rows per
  parent, 3 seeds per K, K <= 16, 20 stability seeds).
- Gain = `k_scores[K].mean - k_scores[1].mean` at the chosen K. This reproduces the table in `docs/OSCARS_WORK.md`
  ("What it found") exactly: medians 1.02 / 0.50 / 0.28 / 0.17 / 0.11, null 95th 0.00 / 0.04 / 0.16 / 0.20 / 0.23,
  above 100 / 100 / 77 / 44 / 13%.

## Size bins (decision, Michelle 2026-12-06)
Primary bins (both tests): **8–16, 17–32, 33–64, 65–344**. The original five bins (65–128 and 129–344 separate) are
kept as a sensitivity run. The merge was chosen **after** seeing the five-bin result, because with 59 null parents the
129–344 bin cannot produce p below 1/60 = 0.0167, above the BH threshold (0.0115), so it rejected 0 of 59 even though
every real gain in it exceeds every null gain in it. Null gains are about 0 in both merged bins (null 95th pct 0.04 and
0.00), so the merged reference is close to both.

## Commands
```
python3 scripts/m1_parent_null_test.py --fit-dir <copy of full_v1_mm/fit_all_v2> --out results/m1_null_test
python3 scripts/m1_parent_null_test.py --fit-dir <same> --out results/m1_null_test/sensitivity_five_bins \
    --bins 8-16,17-32,33-64,65-128,129-344
python3 scripts/m1_shared_null_test.py --fit-dir <same> --out results/m1_null_test/shared
python3 scripts/m1_shared_null_test.py --fit-dir <same> --out results/m1_null_test/shared/sensitivity_five_bins \
    --bins 8-16,17-32,33-64,65-128,129-344
```

## Files
- `summary.md`, `summary.json`: the paired test (main) and the per-parent counts (secondary), primary bins.
- `parents.csv`: one row per parent (neurons, bin, K and gain real and null, p, BH q-value, rejected).
- `sensitivity_five_bins/`: the same with the original five bins.
- `shared/`: the shared-neuron paired test (summary.md/json, parents.csv with real and null counts, split flags).

## Secondary result: per-parent pooled test (primary bins)

| size bin | parents | real gain (median) | null gain (median) | null 95th pct | smallest possible p | rejected at 5% FDR |
|---|---|---|---|---|---|---|
| 8–16 | 2,528 | 0.11 | 0.12 | 0.23 | 0.0004 | 180 (7%) |
| 17–32 | 1,062 | 0.17 | 0.09 | 0.20 | 0.0009 | 350 (33%) |
| 33–64 | 478 | 0.28 | 0.00 | 0.16 | 0.0021 | 292 (61%) |
| 65–344 | 231 | 0.59 | 0.00 | 0.02 | 0.0043 | 225 (97%) |

1,047 of 4,299 parents rejected (24%); BH threshold p ≤ 0.0115. Within 65–344: 166 of 172 parents with 65–128 neurons
and 59 of 59 with 129–344.

Five-bin sensitivity: 987 of 4,299 (23%); identical below 65 neurons; 65–128: 165 of 172; 129–344: 0 of 59 (resolution).

## Notes for reading
- The null is not centered at 0 in small parents: 94% of null parents with 8–16 neurons and 68% with 17–32 choose
  K > 1, with median null gains 0.12 and 0.09. In the 8–16 bin the real median (0.11) is at the null median.
- Each parent was shuffled once, so the reference distribution is pooled over parents in a bin (assumes similar null
  gains within a bin).
- Rejection = co-activation beyond the margins for that parent; not evidence that the fitted sub-communities are
  correct or causal.
