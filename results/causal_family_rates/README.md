# causal_family_rates: certified rates by candidate family, Tier 1, Tier 2 and the 24-parent pilot

Run 2026-12-07 on the VM (CPU, seconds) by `scripts/causal_family_rates.py`, which reuses `load_world` and
`summarize` from neuron-communities `scripts/mm/threshold_causal_report.py` (branch mm-fix-hpf-bkn). Requested by
Michelle ("Run the Tier 2 comparison"); mid-run she asked that the main comparison be against Shilov et al.'s pooled
Leiden dictionary, added as `leiden-pool` = the parent (gamma 32) plus the nested Leiden communities inside it
(gamma 64-1024, src `leiden`).

Definitions: a (prompt, set) pair is certified when KL(clean || ablate set) >= 0.7 and some contiguous sub-span of its
member layers with layer necessity >= 0.7 keeps KL <= 0.2 (sets over 24 member layers are not tested; authors' released
code, which differs from the paper's text in places: docs/METHODOLOGY.md 6.1). Rates are Horvitz-Thompson weighted over each set's matched held-out prompts
(>= 2 members in the top-5); 95% intervals resample parents. Paired contrasts: difference of the two families' rates on
parents where both were tested, parent bootstrap (1,000, seed 0), plus counts of parents where each is higher.

Three rates are contrasted separately (added 2026-12-07, Michelle: "test necessity, sufficiency and certification
separately"): necessity = HT necessary / HT matched; sufficiency = HT certified / HT necessary (only necessary pairs
reach the sufficiency test, so this is conditional on necessity; contrasts use parents where both families have
necessary pairs); certification = HT certified / HT matched. H0: equal rates; two-sided; reject when the 95% percentile
interval excludes 0; `bootstrap p` = 2 x min(share of bootstrap differences <= 0, >= 0), floored at 1/1000. No
multiplicity correction. Certification results are unchanged from the first run.

A fourth rate, sufficiency given necessary on sets with <= 24 member layers only, removes the code's span-limit
artefact: sets over 24 member layers never reach the sub-span test and so count as never sufficient, which mostly
penalises parents (Tier 1: 42% of the parent's necessary pairs). With the limit removed, Tier 1's sufficiency leads of
Method 1 over parent (+27.5 points) and random (+19.7) are no longer significant (−2.1 [−7.4, +0.9]; +11.6 [−3.1,
+20.9]); Tier 2's Method 1 − parent becomes −9.6 [−17.2, −3.2].

Inputs (Blob, sizes checked against the indexes): `full_v1_mm/causal_{tier1,tier2,pilot_L24}/world/` files
`assignments/pairs.npz`, `screen/kl_drop.npy`, `screen/subspan.npz`, `candidates/candidates.json.gz`.

Commands:
```
python3 scripts/causal_family_rates.py --world <tier1 world> --nc neuron-communities --name "Tier 1 ..." --out results/causal_family_rates/tier1
python3 scripts/causal_family_rates.py --world <tier2 world> --nc neuron-communities --name "Tier 2 ..." --out results/causal_family_rates/tier2
python3 scripts/causal_family_rates.py --world <tier2 world> --nc neuron-communities --name "Tier 2 ..." --bins 8-16,17-32,33-64 --out results/causal_family_rates/tier2_bins
python3 scripts/causal_family_rates.py --world <pilot_L24 world> --nc neuron-communities --name "pilot L24 (24 parents)" --out results/causal_family_rates/pilotL24
```

Check: Tier 1 reproduces `results/causal_thr/vs_tier1/threshold_causal.md` (410 mm-hpf sets, 0.71% [0.24, 1.60];
parent 0.85% [0.58, 1.24]). The random covers are 0.15%; that table's "0.002" is 0.0015 rounded.

## Method 1 results (certified rate; paired difference, points)

| run | parents | Method 1 | random covers | parent | Leiden pool | M1 − random | M1 − parent | M1 − Leiden pool |
|---|---|---|---|---|---|---|---|---|
| Tier 1 (> 64 neurons) | 233 | 0.71% | 0.15% | 0.85% (172 parents <= 128) | not tested | +0.56 [+0.14, +1.42] | −0.28 [−0.56, +0.03] | — |
| Tier 2 (<= 64 neurons) | 772 | 0.55% | 0.42% | 0.99% | not tested | +0.13 [+0.08, +0.20] | −0.52 [−1.04, −0.20] | — |
| pilot L24 | 24 | 0.58% | 0.59% | 1.99% | 0.83% | −0.01 [−0.35, +0.34] | +0.36 [−0.75, +1.89] | −0.26 [−0.54, +0.06] |

**Leiden pool:** Tier 1 and Tier 2 dropped the nested Leiden communities from their GPU stages (user, 12-04), so the
pooled Leiden dictionary was tested causally only in the 24-parent pilot. For certification, 21 parents had observations in both families: Method 1 was below the pool in 14, above it in 6, and tied in 1 (paired difference −0.26 points, 95% interval [−0.54, +0.06]). The conditional-sufficiency contrast used 20 parents because it also required necessary pairs in both families. A Tier-scale comparison needs a GPU run on the dropped Leiden pairs
(Tier 1: `world/assignments/pairs_with_leiden.npz` on Cannon; Tier 2: 3.15M pairs dropped, `leiden_dropped.json`).

## Tier 3 (added 2026-12-08)

`tier3/`, `tier3_bins/`: the 594 parents of 17-64 neurons with >= 1 Method 1 sub-community not in Tier 2
(`full_v1_mm/causal_tier3`; Method 1 and its random covers only, so no parent or Method 2 rows). Method 1 vs random:
necessity +0.34 points [+0.04, +0.54] (p 0.022), sufficiency given necessity +3.8 [+0.7, +6.9] (p 0.020, 365 parents;
no necessary Tier 3 set spans more than 24 member layers, so the <= 24 column equals the full one), certification +0.24 [+0.15, +0.33] (p 0.001). The script now reads parent sizes
for `--bins` from `candidates/candidates_all_srcs.json.gz` when the world holds no parent sets (Blob
`full_v1_mm/causal_family_rates/scripts_v2/`, index `blob_index/full_v1_mm_causal_family_rates_tier3.json`).
```
python3 scripts/causal_family_rates.py --world <tier3 world> --nc neuron-communities --name "Tier 3 (594 parents of 17-64 neurons with >= 1 sub-community, not in Tier 2)" [--bins 17-32,33-64] --out results/causal_family_rates/tier3[_bins]
```
