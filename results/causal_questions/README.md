# causal_questions: two questions about the sub-communities' causal tests (2026-12-07)

Michelle, 2026-12-07: "let's make the script answer two questions:
1. Is the sub-structure causally relevant? (i.e. do the sub-communities explain more prompts than randomly created
   sub-communities do?)
2. Do sub-communities within the same parent explain distinct sets of prompts compared to each other? That is, are the
   sets of prompts explained by each sub-community of the same parent disjoint?"

Script: `scripts/causal_questions.py` (CPU, seconds; estimators and tests in its docstring). It reads the same causal
worlds as `results/causal_family_rates/` (Blob `full_v1_mm/causal_{tier1,tier2,pilot_L24}/world/`: `assignments/pairs.npz`,
`screen/kl_drop.npy`, `screen/subspan.npz`, `candidates/candidates.json.gz`) and uses `load_world` from neuron-communities
`scripts/mm/threshold_causal_report.py` (branch mm-fix-hpf-bkn). "Explained" = certified under the released code's rule
(docs/METHODOLOGY.md 6.1). This replaces the parent rate contrasts of `causal_family_rates`, whose two sides were averaged
over different matched prompts.

Short version:
- **Estimators.** Counts are Horvitz–Thompson (HT) estimates of held-out prompts, which correct for each set's prompts
  being sampled under a cap. Two sibling sets are sampled independently, so a prompt tested for both gets weight
  w_k × w_l.
- **Q1.** U is the number of distinct prompts explained by at least one set of a parent, computed with
  inclusion–exclusion over sibling pairs. We compare U for the sub-communities with U for random covers matched in set
  sizes and shared-neuron counts (mean of 3 draws).
- **Q2.** J is the share of the prompts explained by a sibling pair that both siblings explain, pooled over pairs
  (0 = disjoint). We compare J with the same quantity for the random covers' sibling pairs. J matched is the same share
  for matched (active) prompts.
- **Tests.** Paired parent bootstrap, B = 1000, two-sided. H0 is rejected when the 95% interval excludes 0. No
  multiplicity correction.

## Results, Method 1 (HPF)

| World | Q1: prompts explained, sub / random | Difference [95% CI] | Ratio [95% CI] | Q2: J sub [95% CI] | J random | J sub − J random [95% CI] | J matched, sub |
|---|---|---|---|---|---|---|---|
| Tier 1 (190 parents) | 27,474 / 4,631 | +22,843 [+6,321, +52,629] | 5.93 [2.13, 17.33] | 1.0% [0.2, 3.8] | 1.6% | −0.6 [−2.0, +2.0] | 24.1% |
| Tier 2 (727 parents) | 7,646 / 4,915 | +2,731 [+1,974, +3,706] | 1.56 [1.39, 1.78] | 3.1% [2.0, 4.7] | 4.8% | −1.7 [−3.2, −0.1] | 20.5% |
| Pilot (21 parents) | 2,626 / 2,217 | +409 [+146, +804] | 1.18 [1.03, 3.83] | 1.8% [0.0, 2.4] | 0.3% | +1.5 [−1.3, +2.2] | 23.4% |
| Tier 3 (594 parents; added 12-08) | 4,790 / 2,589 | +2,200 [+1,481, +3,276] | 1.85 [1.53, 2.80] | 2.3% [0.2, 3.0] | 0.5% | +1.8 [−0.6, +2.5] | 10.0% |
| Tier 2 + Tier 3, parents of 17-64 neurons (998) | 10,819 / 6,266 | +4,553 [+3,408, +5,874] | 1.73 [1.54, 2.05] | 3.1% [2.0, 4.5] | 3.6% | −0.5 [−2.8, +1.1] | 19.5% |

- **Q1: yes.** The sub-communities explain more prompts than random covers in every world, and in every Tier 2 size bin
  (ratios 1.31, 1.40, 1.83). Method 2 (BKN) agrees: ratio 2.47 in Tier 1 and 1.44 in Tier 2.
- **Q2: nearly disjoint, but not exactly.** Siblings are active together on about 20–24% of their matched prompts, yet
  both explain only 1–3% of their explained prompts.
  - Almost all of the overlap is in pairs that share neurons. Pairs sharing no neurons have J ≈ 0 (Tier 1: 0 prompts;
    Tier 2: 1 prompt).
  - In Tier 2, the overlap is smaller than for random covers (−1.7 points [−3.2, −0.1]).
  - It is exactly disjoint only for pairs that share no neurons.

- **Tier 3 (12-08).** The 594 parents of 17-64 neurons with at least one Method 1 sub-community that Tier 2 left out
  (Tier 2 required an overlapping pair), run as `full_v1_mm/causal_tier3` (gpu_test 66950018 + 67037088, Method 1 and
  its 3 random covers only, so no parent or Method 2 sets). Q1 holds there too (17-32: 2.41, 33-64: 1.59), and in the
  pooled 17-64 population (1.73; both bins 1.72-1.74), so Q1 does not depend on Tier 2's selection. Q2: Tier 3's
  sibling pairs almost all share no neurons (171 of 172) and have J 0.5%.

## Caveats

- **U counts by pairs only.** It removes prompts explained by two siblings, not by three or more, so it is a lower
  bound where triple overlaps exist. Q2 shows those overlaps are rare.
- **The weights make some intervals wide.** HT weights are large where few prompts were tested, so for example
  Tier 1's Q1 ratio interval is [2.13, 17.33].
- **The pilot's intervals rest on 21 parents.**

## Files and commands

`{tier1, tier2, tier2_bins, pilotL24, tier3, tier3_bins, tier2plus3_17to64}/questions.{md,json}`; both methods; Q2 is also split by whether the pair shares
neurons.

```
S=<dir holding the three worlds>
python3 scripts/causal_questions.py --world $S/tier1/world --nc neuron-communities --name "Tier 1 (233 parents: 231 > 64 neurons plus 507, 615)" --out results/causal_questions/tier1
python3 scripts/causal_questions.py --world $S/tier2/world --nc neuron-communities --name "Tier 2 (772 parents <= 64 neurons with a pair)" --out results/causal_questions/tier2
python3 scripts/causal_questions.py --world $S/tier2/world --nc neuron-communities --name "Tier 2 (772 parents <= 64 neurons with a pair)" --bins 8-16,17-32,33-64 --out results/causal_questions/tier2_bins
python3 scripts/causal_questions.py --world $S/tier3/world --nc neuron-communities --name "Tier 3 (594 parents of 17-64 neurons with >= 1 sub-community, not in Tier 2)" --out results/causal_questions/tier3
python3 scripts/causal_questions.py --world $S/tier3/world --nc neuron-communities --name "Tier 3 (594 parents of 17-64 neurons with >= 1 sub-community, not in Tier 2)" --bins 17-32,33-64 --out results/causal_questions/tier3_bins
python3 scripts/causal_questions.py --world $S/tier2/world $S/tier3/world --nc neuron-communities --name "Tier 2 + Tier 3, parents of 17-64 neurons with >= 1 sub-community" --bins 17-64,17-32,33-64 --out results/causal_questions/tier2plus3_17to64
python3 scripts/causal_questions.py --world $S/pilotL24/world --nc neuron-communities --name "pilot L24 (24 parents)" --out results/causal_questions/pilotL24
```

Blob: `full_v1_mm/causal_questions/`, index `blob_index/full_v1_mm_causal_questions.json`; Tier 3, pooled outputs and the
multi-world script (`scripts_v2/causal_questions.py`: `--world` takes several worlds, parents must be disjoint; reproduces
single-world outputs exactly) in `blob_index/full_v1_mm_causal_questions_tier3.json`. Tier 3 world:
`full_v1_mm/causal_tier3/` (index `blob_index/full_v1_mm_causal_tier3.json`).
