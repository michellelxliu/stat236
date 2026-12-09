# Pre-registration: "sibling sub-communities explain disjoint subsets of the parent's prompts, and these subsets are behaviour subtypes of the parent's behaviour" (written 2026-12-07, before any result below was computed)

Michelle, 2026-12-07: "I want to make the claim that sibling sub-communities explain disjoint subsets of prompts explained
by the parent, and that these disjoint subsets correspond to model behavior subtypes of the model behavior type
explained by the parent. Rigorously test this claim against the data."

Known before writing this (from earlier analyses, so not tested again as new evidence): siblings' explained prompts
overlap little (pooled Jaccard 1.0% Tier 1, 3.1% Tier 2; `results/causal_questions/`), and the overlap that exists is
in pairs sharing neurons (`results/causal_overlap_test/`). One hand-picked case (parent 625) splits by input-token
class, not clearly by behaviour (`results/case_study_subtypes/`).

## Data

- Causal worlds of Tier 1 (233 parents, > 64 neurons plus 507, 615) and Tier 2 (772 parents <= 64 neurons with a pair),
  analysed separately. Method 1 sub-communities ("sub"); random covers (3 draws, matched sizes and shared-neuron counts)
  as the control everywhere; the parent set where it exists (parents <= 128 neurons).
- Explained = certified (released-code rule, docs/METHODOLOGY.md 6.1).
- Behaviour labels per held-out prompt (no model logits were stored, so the model's own prediction is not available):
  - **NEXT** (primary): the document's next token, i.e. the token the model is predicting at the target position. It
    is the observed continuation, not the model's top-1.
  - **TARGET**: the last input token (to separate input features from output behaviour).
  - **NEXTCLASS**: a coarse class of the next token's text: newline/whitespace; punctuation; digit; word start (leading
    space then letter); word continuation (letter, no leading space); other.

## Claim parts, tests and decision rules

Part A, "subsets of prompts explained by the parent" (parents with a parent set).
- A1 containment: pi = P(parent certified | sub-community certified), on prompts the parent was also tested on
  (unweighted). Parent-bootstrap 95% CI (B = 2000). Compared with random covers (paired parent bootstrap).
  Supported if pi's lower bound >= 0.8.
- A2 coverage: kappa = HT-estimated share of the parent's explained prompts that at least one sibling also explains
  (weights w_parent x w_sib; union by inclusion-exclusion to pairs). Compared with random covers. "The siblings
  partition the parent's explained prompts" is supported only if kappa's lower bound >= 0.5.

Part B, "disjoint": J_P = pooled Jaccard of sibling pairs restricted to prompts the parent explains (HT, weights
w_parent x w_k x w_l). Supported if J_P's upper bound <= 0.10. Descriptive comparison with random covers.

Part C, "subsets correspond to behaviour subtypes". Unit: prompts explained by exactly one sibling (uniquely
explained), labelled by that sibling. Eligible parent: >= 2 siblings with >= 5 uniquely explained prompts each (only
those siblings enter).
- C1 (primary): siblings differ in behaviour. Statistic T = sum over parents of n_p x MI_p(sibling; NEXT). Null:
  shuffle sibling labels across the parent's uniquely explained prompts (keeps group sizes and the label
  distribution), B = 2000, one-sided. Effect size: excess MI = (T - mean null) / sum n_p, also as a share of the
  pooled label entropy.
- C2 (primary): more than arbitrary subsets of the parent. Per parent z_p = (MI_p - null mean) / null sd for subs and,
  per draw, for random covers (averaged over eligible draws). Paired over parents eligible for both: mean z_sub -
  z_random with a parent-bootstrap 95% CI and a two-sided sign test.
- C3 (secondary): beyond the input token. Same as C1 with the shuffle within (parent, TARGET) strata, so only
  differences in NEXT among prompts with the same last input token count.
- C4 (secondary): explanation, not just activity. C1 restricted to uniquely explained prompts on which at least one
  other eligible sibling was also tested (and did not pass).
- C5 (primary): subtypes of the parent's type. For each set with >= 5 explained prompts, the NEXT distribution of all
  its explained prompts. Similarity = cosine of the label-frequency vectors (changed from histogram intersection
  before any result, because cosine over ~1,500 sets is one sparse matrix product). Statistic: mean similarity of same-parent sibling pairs minus mean of
  pairs of sets from different parents (same tier). Null: permute parent labels across sets (within tier), B = 2000,
  one-sided (same-parent more similar).
- C1, C3, C4 repeated with TARGET and NEXTCLASS as labels (secondary).

Primary tests: C1, C2, C5 in each tier (6 tests), Bonferroni alpha = 0.05 / 6. The claim's behaviour part is
supported only if C1 and C5 reject in both tiers; "beyond arbitrary subsets" needs C2. Everything else is secondary
and reported with its p-value uncorrected.

## Limitations stated in advance

- NEXT is the document's continuation, not the model's output; a GPU pass recording the model's top-k on the explained
  prompts would replace it.
- Token identity is a fine label: MI on small samples is biased upward, which the permutation null removes (it is
  computed with the same group sizes).
- Tier 1's parent was tested on few of the sub-communities' prompts (3% co-tested), so Part A rests mostly on Tier 2.
