# case_study_subtypes: a parent whose sub-communities explain different token classes (2026-12-07, redrafted after review)

Michelle, 2026-12-07: "I want a case study of the type of prompts/model behaviour explained by the parent, and the
disjoint subtypes explained by disjoint subcommunities within that parent. Rigorously search for such a case study."

**Result (redrafted after an adversarial review, `docs/reviews/2026-12-07-case-study-review.md`).** The search found
a partial example, not a clean one.
- Tier 2 parent 625 (35 neurons) is active around the tokens " St", "st" and "Saint".
- Two of its Method 1 sub-communities explain different **input token classes**:
  - sub-community 0 (17 neurons) explains prompts ending in a spelled-out saint word (" Saint", " San", " Sant",
    " Sao": 13 of its 18 explained prompts);
  - sub-community 1 (12 neurons) explains prompts ending in a stand-alone "st" in other spellings (" st", "st",
    "-st", "ST": 16 of its 19).
- On the same prompts, each explains only its own class, and random subsets of the same size do not show this.
- But the split leaves out most of what the parent does. The parent's largest class, the capitalised " St" (34 of its
  78 explained prompts), is explained by neither sub-community (2 of 34). Together they explain 20 of the 78 (26%),
  no more than a single random 17-neuron subset of the parent (10–26).
- **What this case does not show:** one token carrying two behaviours that the split assigns to two neuron sets. The
  first draft claimed this; the review showed the labels were a function of the input token.
- The earlier supporting cases (parents 321 and 606) do not survive review as support (see the end).

## How the case was found

1. **Screen** (`scripts/case_study_search.py --step screen`, outputs in `search/`). The rule was fixed before any
   prompt text was read.
   - Universe: 766 (world, parent) rows in Tier 1, Tier 2 and the 24-parent pilot that have a parent set and at least 2
     Method 1 sub-communities (756 distinct parents per the review; some appear in two worlds).
   - The parent is certified on ≥ 20 prompts.
   - At least 2 sub-communities are each certified on ≥ 8 prompts, at least 3 of which the parent also explains.
   - The siblings are co-tested on ≥ 100 prompts.
   - Prompts certified for two siblings are ≤ 5% of the siblings' certified prompts.
   - Result: **21 parents pass** (parent 615 passes in both Tier 1 and the pilot).
2. **Decode and read** (`scripts/heldout_prompt_text.py`, `search/prompts.jsonl`, `search/summary.txt`).
   - The certified prompts of every passing parent's sets were decoded, up to 150 per set.
   - All 21 were read.
3. **Score** (`--step purity`, `search/purity.md`).
   - Each sub-community's explained prompts get their most common next word or target token.
   - Score = the lowest share among the sub-communities, counted only when their top labels differ.
   - Top three: 606 (why / reason, 0.62), 625 (st / saint, 0.50), 321 (scenario / case, 0.37).
   - This score was written after a first read of the summaries.
4. **Check** (`scripts/case_study_subtypes.py`, `parent{625,321,606}/case_study.md`).
   - Each parent's prompts are labelled by a fixed rule, written down in the script.
   - The rule is applied to every prompt any of the parent's sets was tested on: 9,990 decoded prompts for the three
     parents.
   - Checks A–G run on those labels (`parent625/case_study.md`).
5. **Adversarial review and redraft** (`docs/reviews/2026-12-07-case-study-review.md`). A Fable 5.2 reviewer
   found the first reading wrong (below). `scripts/case_study_review_checks.py` recomputes every number this README
   now cites (`parent625/review_checks.txt`).

## Parent 625: what holds

Primary label: the class of the prompt's last (target) token. Classes: saint word (" Saint", " Saints", " San",
" Sant", " Santa", " Santo", " Sao"…), " St" (capital, leading space), other "st" (" st", "st", "-st", "-St", "St",
"ST", " ST"), everything else. Certified / tested, unweighted (`parent625/review_checks.txt` §1):

| Set | Saint word | " St" | Other "st" | Everything else | All |
|---|---|---|---|---|---|
| Parent (35 neurons) | 4 / 89 | **34 / 132** | 30 / 118 | 10 / 1,649 | 78 / 1,988 |
| Sub-community 0 (17) | **13 / 149** | 3 / 197 | 0 / 82 | 2 / 456 | 18 / 884 |
| Sub-community 1 (12) | 0 / 27 | 0 / 191 | **16 / 190** | 3 / 537 | 19 / 945 |
| Sub-community 2 (4) | 0 / 16 | 1 / 110 | 0 / 114 | 3 / 1,178 | 4 / 1,418 |

Tests, in order of weight:
1. **Same prompts, both sets active** (346 prompts where both sub-communities have ≥ 2 members in the top-5; §3).
   On title-labelled prompts sub-community 0 is certified on 8 and sub-community 1 on 0 (exact sign test, two-sided,
   p = 0.008). On fragment-labelled prompts, 0 vs 10 (p = 0.002). Necessity alone: 12 vs 1 and 3 vs 21. Both survive
   a Bonferroni correction for the two tests. This rules out "each set is merely active on different prompts".
2. **Size-matched random subsets of the parent** (§4; 3 draws, so descriptive). Sub-community 0 on titles: 16 / 246,
   against 5 / 235, 0 / 172 and 3 / 227 for random 17-neuron sets (pooled Fisher p = 7 × 10⁻⁵). On fragments it is
   0 / 169, while the random sets explain 28 / 544, 36 / 698 and 12 / 559. Sub-community 1 on fragments: 19 / 611
   against 0 / 275, 4 / 402 and 1 / 349 for random 12-neuron sets (p = 4 × 10⁻⁵).
3. **Independence.** Certified prompts come from almost all distinct documents (17 of 18 and 19 of 19 for the two
   sub-communities, per the review).

Dropped from the first draft:
- the Fisher p = 2.5 × 10⁻¹⁰ and Cramér's V = 1.00 on explained prompts (check B). The screen required siblings to
  share almost no explained prompts, so a clean table was selected for;
- the one-sided checks C and G, whose direction was chosen after looking (two of four fail Bonferroni);
- the necessity-KL medians (check F: 0.02 vs 0.00, too weak to cite).
The original outputs stay in `parent625/case_study.md`.

## Parent 625: what does not hold, and competing explanations

- **Coverage** (§2). Of the parent's 78 explained prompts, sub-community 0 explains 8, sub-community 1 12,
  sub-community 2 3. The real three-set cover explains 23. Single random subsets explain 20, 26 and 10; random
  three-set covers 20, 28 and 12. On distinct prompts explained anywhere, the real cover gets 41 against 33, 42 and 17
  for the random covers. So this parent does not illustrate Q1 (Method 1 finds more than random covers).
- **The " St" hole.** 34 of the parent's 78 are " St" (15 saint titles such as "St| Louis", 19 names or words such
  as "Seymour St|edman"). The sub-communities explain 2 of them. On the 175 co-tested " St" prompts: 3 and 0.
  The review notes that the three random sets that do explain " St" prompts all hold L18:563 and L18:2711
  (sub-community 1), L15:9273 (sub-community 2) and L21:11879 (in no sub-community); the Method 1 split may cut
  across the " St" mechanism. Not tested.
- **Layer depth.** Sub-community 0 has 7 of its 17 neurons at layer ≤ 10 (three at layer 0). Sub-community 1 has
  none below layer 14 except the shared L0:6586. "Sub-community 0 explains saint words" may just mean it holds the
  early token detectors for those words. Per the review, its certifying spans all start at layers 0–5, and removing
  L0:6586 drops sub-community 1 from 19 to 8 explained prompts (sub-community 0 from 18 to 15).
- **Method 1 is not needed to find the split, but its sets test better** (GPU follow-up, `results/case625_followup/`).
  Nested Leiden at γ = 128 has a 9-neuron set inside sub-community 0 (saint words 7/140, other "st" 0/36) and a
  6-neuron set with 5 neurons in sub-community 1 (0/27, 9/186): the same direction. Their paired test does not meet
  the pre-registered rule: titles 3 vs 0 (p = 0.25), fragments 0 vs 4 (p = 0.12) on 257 co-tested prompts.
- **Corpus** is not a confound: the review finds the same sign within wiki, fineweb and finemath.

## Labels

- The first draft labelled by continuation: "title" (target is a saint word, " St" or "St." followed by a name) vs
  "fragment" (target ends or starts with "st" and the next token is a letter). The rule is in
  `scripts/case_study_subtypes.py`.
- These labels are noisy. In the reviewer's hand check of a random 50 titles, 50 fragments and 40 others:
  - about 10 of 50 titles are wrong (common nouns "the saint", ordinals "1st", Santa Claus), and about 17 of the
    correct ones are city names (San Francisco, São Paulo);
  - about 12 of 50 fragments are not the "st" token at all (" Star|craft", " Str|ickland");
  - 3 of 40 others are real titles where the target is the "." of "St.".
- For sub-communities 0 and 1 the old labels coincide with token class (13 + 3 of 16 titles are saint words or
  " St"; all 19 fragments are "st" tokens). For " St", the old label depends on a token the model has not seen.
- So the labels are **input-token classes**. The GPU follow-up (`results/case625_followup/`) recorded the model's
  own top-1 prediction:
  - on sub-community 0's explained prompts it predicts a name on 16 of 18; on sub-community 1's, a word piece on
    19 of 19. So the split is also a split in what the model does next, though almost automatically: document labels
    and model labels agree on nearly every prompt (fragment → word piece 810 of 825);
  - on the 216 " St" prompts the model predicts word piece 100, "." 71, name 39, so " St" does carry two behaviours,
    but sub-community 1 explains none of them. "One token, two behaviours" stays untested.

## Supporting cases (not support after review)

Parents 321 ("case" vs "scenario", [[11, 0], [0, 13]]) and 606 ("why" vs "reason", [[8, 0], [0, 6]]) look similar on
explained prompts. They are not evidence:
- In 321, random subsets split case vs scenario just as cleanly (`mm-hpf-random:1` 21 / 0, `:2` 2 / 14, per the
  review), and check C for sub-community 2 is p = 0.81.
- In 606 the counts are 8 and 6 and the random covers are too sparse to compare.
Outputs stay in `parent321/` and `parent606/`.

## Caveats

- **Selection.** Parent 625 was the cleanest of 21 screened parents, picked after reading them. Its numbers describe
  this case, not how often such splits occur. The population-level test is `results/causal_questions/` (Q2).
- **Small counts**: 13 and 16 prompts in the key classes; 8 and 10 discordant pairs in the paired test.
- **Weights.** Counts are unweighted. Sub-community weights are all 1.0 (a census of matched prompts, so untested means
  not matched); the parent's prompts were sampled under the cap (w = 1.62).
- **Random subsets: only 3 draws.**
- **Shared neurons.** Sub-communities 0 and 1 share L0:6586; sub-communities 1 and 2 share L20:1384; 4 parent neurons
  are in no sub-community. "Disjoint" in this case study refers to explained prompts, not to neurons.

## Files and commands

- `search/`: screen.json (all 766), passed.json, sets.json, ids.json, prompts.jsonl, purity.md, summary.txt.
- `inputs/`: pairs.csv (every tested pair of the three parents' sets, with KL values), cands.json, prompt_ids.json,
  prompts.jsonl.
- `parent{625,321,606}/`: case_study.md, case_study.json, pairs_labelled.csv (first-draft checks A–G).
- `parent625/review_checks.txt`: the re-checks after review (`scripts/case_study_review_checks.py`).

```
S=<dir holding the causal worlds (Blob full_v1_mm/causal_{tier1,tier2,pilot_L24}/world/)>
PY=neuron-communities/.venv/bin/python      # has pyarrow/tokenizers/safetensors
python3 scripts/case_study_search.py --step screen --world tier1=$S/tier1/world --world tier2=$S/tier2/world --world pilotL24=$S/pilotL24/world --out results/case_study_subtypes/search
$PY scripts/heldout_prompt_text.py --ids results/case_study_subtypes/search/ids.json --cache <tmp> --out results/case_study_subtypes/search/prompts.jsonl
python3 scripts/case_study_search.py --step purity --prompts results/case_study_subtypes/search/prompts.jsonl --out results/case_study_subtypes/search
python3 scripts/case_study_subtypes.py --extract $S/tier2/world --parents 625,321,606 --out results/case_study_subtypes/inputs
$PY scripts/heldout_prompt_text.py --ids results/case_study_subtypes/inputs/prompt_ids.json --cache <tmp> --out results/case_study_subtypes/inputs/prompts.jsonl
python3 scripts/case_study_subtypes.py --pairs results/case_study_subtypes/inputs/pairs.csv --prompts results/case_study_subtypes/inputs/prompts.jsonl --cands results/case_study_subtypes/inputs/cands.json --parent 625 --labels st --main 0,1 --out results/case_study_subtypes/parent625
# likewise: --parent 321 --labels case --main 2,3 ; --parent 606 --labels why --main 0,2
$PY scripts/case_study_review_checks.py --dir results/case_study_subtypes > results/case_study_subtypes/parent625/review_checks.txt
```

Prompt text comes from the token chunks on Blob (stage4a `stat236/world_v1/tokens/…`) and the held-out manifest
(stat236 `world_v1/heldout/full/`). The decoder fetches one chunk at a time and deletes it, so the VM's disk is not
filled. Blob copy of this folder: `full_v1_mm/case_study_subtypes/`, index `blob_index/full_v1_mm_case_study_subtypes.json`.
