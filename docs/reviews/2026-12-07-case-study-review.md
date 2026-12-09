# Adversarial review of the parent-625 case study, and the response (2026-12-07)

- Reviewer: Claude Code `Agent`, subagent type general-purpose, model `fable` (Fable 5.2), default effort; read-only,
  CPU only. Exact brief: `docs/reviews/2026-12-07-case-study-review-prompt.md`.
- Reviewer's scratch scripts (`a1.py`–`a10.py`) stayed in the session scratchpad and are not kept. The numbers the
  redraft cites were recomputed independently by `scripts/case_study_review_checks.py`
  (output `results/case_study_subtypes/parent625/review_checks.txt`).
- The reviewer's report is reproduced verbatim in the appendix below.

## Response, finding by finding

| # | Finding (severity) | Re-checked? | Decision |
|---|---|---|---|
| 1 | Split is by input token class, not two behaviours on " St" (fatal for the framing) | Yes. Sub 0 certified: 13 saint-word, 3 " St", 2 other. Sub 1: 16 other-"st", 0 " St", 3 other. On 175 co-tested " St" prompts: 3 vs 0. | Accepted. Retitled; reframed as a token-class split. |
| 2 | Sub-communities cover little of the parent; single random subsets do as well (major) | Yes. Subs 0+1 explain 20 of the parent's 78 (26%), all three 23; single random sets 20, 26, 10; " St" is 34 of the 78, subs explain 2. | Accepted. Coverage stated in the main text; Q1 claim removed; denominator wording fixed. |
| 3 | Labels are noisy; "fragment" pools several things (major) | Token-class table recomputed; hand re-labelling (reviewer's 140) not redone. | Accepted. Token class is now the primary label; old labels kept as secondary with the reviewer's error estimate. |
| 4 | Statistics: B p-value is selected; C/G one-sided post hoc; F weak; better paired test exists (major) | Yes. Paired on 346 co-tested prompts: titles 8 vs 0 (exact sign p = 0.008), fragments 0 vs 10 (p = 0.002). Size-matched random: sub 0 titles 16/246 vs pooled 8/634 (p = 7e-5); sub 1 fragments 19/611 vs 5/1026 (p = 4e-5). | Accepted. B, C, F, G p-values dropped from the lead; paired and size-matched tests lead. |
| 5 | Layer depth competes as an explanation; nested Leiden finds a similar split (major) | Layers yes (sub 0: 7 of 17 at layer ≤ 10; sub 1: none below 14 except L0:6586). Leiden overlap and span data not re-checked (span file sits in another session's scratchpad). | Accepted as a caveat; Leiden note attributed to the review. |
| 6 | Supporting cases 321 and 606 are weak (major) | Not recomputed; the README already called G non-significant. | Accepted. Cut to one line, "similar-looking, not tested". |
| 7 | "Next" is not the model's prediction (minor) | — | Accepted. Labels are called input-token classes; GPU top-k listed as future work. |
| 8 | Factual errors (minor) | 766 rows vs 756 parents not re-checked; others accepted. | Fixed in the README. |

## Appendix: the reviewer's report (verbatim)

# Adversarial review: parent-625 case study (2026-12-07)

**Verdict up front:** the dissociation between the two sub-communities is real, but the headline reading ("one token, two behaviours, two sub-communities") is not supported. The split is by input token class, not by behaviour on a shared token. On the shared " St" token, where the parent does most of its work, neither sub-community explains anything to speak of.

No repository files were edited. My scratch scripts are in `/tmp/claude-1000/-home-michellelxliu-stat236/dea0cc00-db8e-4cd9-9a69-f059e4abcef1/scratchpad/review/` (`a1.py` to `a10.py`).

One source note: for the layer-span check (finding 5) I read `subspan.npz` from another session's scratchpad, `/tmp/claude-1000/-home-michellelxliu-stat236/88d787d1-7f2c-41b3-a6cc-03e243056db5/scratchpad/tier_cmp/tier2/world/screen/`. It is not in the repo. Its `kl_sub` matches `pairs.csv` to 5e-8.

## Findings, most serious first

### 1. FATAL for the framing: the two sub-communities split by token, not by behaviour on " St"

The README says: "On the shared ' St' token, the parent carries two behaviours … Its Method 1 split assigns the two behaviours to two sets of neurons." The outline title is "one token, two behaviours, two sub-communities".

Certified / tested by target-token class (`pairs_labelled.csv` joined with `prompts.jsonl`):

| Set | Saint-words (Saint, Saints, San, Sant, Sao…) | " St" (capital, leading space) | Other "st" tokens (" st", "st", "-st", "ST", "St" no space) | Everything else |
|---|---|---|---|---|
| Parent | 4 / 113 | **34 / 132** | 30 / 118 | 10 / 1625 |
| Sub-community 0 | **13 / 159** | 3 / 197 | 0 / 82 | 2 / 446 |
| Sub-community 1 | 1 / 58 (0 / 27 on Saint itself) | **0 / 191** | **16 / 190** | 2 / 506 |
| Sub-community 2 | 0 / 43 | 1 / 110 | 0 / 114 | 3 / 1151 |

- **Sub-community 0's 16 "titles"** are 9 Saint/Saints, 4 San/Sant/Sao and only 3 " St". Its rate is 22% on Saint tokens (9 / 41) and 2.5% on " St" titles (3 / 121).
- **Sub-community 1's 19 "fragments"** include none on " St" (0 / 96 " St" fragments, 0 / 191 " St" overall).
- **On the shared token**, the split is 3 / 113 titles vs 0 / 82 fragments for sub-community 0 (Fisher one-sided p = 0.19) and 0 vs 0 for sub-community 1. On the 175 " St" prompts where both are tested: 3 and 0 certified.
- **The selection already showed this.** `search/purity.md` ranks 625 by the *target* label kind ("st 0.84" vs "saint 0.50"), so it was picked because the sub-communities' target tokens differ.
- **The label is a function of the input token** for 13 of 16 and 19 of 19 explained prompts. Calling it a "behaviour" (the model "has to produce a saint's name") adds nothing the data shows.

Fix: retitle and restate as a token-class split (wording at the end). Drop "one token, two behaviours" and "on the shared ' St' token".

### 2. MAJOR: the parent's main behaviour is explained by neither sub-community, and random subsets do as well

- **" St" is the parent's core.** 34 of its 78 explained prompts are on " St" (19 word or surname continuations such as "Seymour St|edman", 15 titles). Sub-community 0 explains 2 of the 34, sub-communities 1 and 2 explain 0.
- **Coverage of the parent's 78:** sub-communities 0 and 1 together explain 20 (26%), all three explain 23 (29%). All 78 had at least one sub-community active, so 55 are explained by none.
- **Single random 17-neuron sets explain as much:** 20, 26 and 10 of the parent's 78 (random:0, :1000, :2000). On " St" they explain 13, 8 and 5, against 3 for sub-community 0.
- **Distinct prompts explained:** real cover 41; random covers 33, 42, 17. So this parent does not illustrate Q1, contrary to the outline's "Illustrates Q1 and Q2 of 2.1 on one parent".
- **Possible reason (not tested):** all three successful random sets contain L18:563 and L18:2711 (sub-community 1), L15:9273 (sub-community 2) and L21:11879 (in no sub-community), mixed with sub-community 0's early-layer neurons. The Method 1 partition may cut across the " St"-continuation mechanism.
- **Denominator error in the README caveat.** "6 / 19 titles and 12 / 50 fragments" uses tested counts. Sub-community weights are all 1.0 (a census of matched prompts), so untested means not matched, and the fragment figure is 12 / 53. Also "the prompts per set were sampled under the cap" holds only for the parent (w = 1.62; 1,988 of about 3,230).

Fix: state the 26% coverage and the " St" hole in the main text, not only as a caveat. Do not call the two sub-communities "the parent's two behaviours". Remove the Q1 claim for this parent.

### 3. MAJOR: the label rule is noisy and "fragment" pools at least six different things

I re-labelled a random 50 / 50 / 40 sample (seed 1) of title / fragment / other.

- **Title: about 10 of 50 wrong.**
  - Common noun: "the saint|. When", "patron saints| of Chile", "this saint| was sent", "the Saint| in the bath".
  - Ordinals and units: "1st| ed.", "1 st| Order", "st| 19 t".
  - Santa Claus: "Santa| suits", "Santa| himself".
  - Of the correct ones, about 17 of 50 are city names (San Francisco, St. Louis, São Paulo), not saints.
- **Other: 3 of 40 are true titles** where the target is the "." of "St." ("St.| Francis of Ass…"). The rule cannot see these. Sub-community 0's two "other" hits are this type; one is "S.| Maria", not "St." as the README says.
- **Fragment: about 12 of 50 are not the "st" token at all** (" straw|weight", " stake|holderism", " Star|craft", " Str|ickland", "stan|ford").

Fragment sub-kinds, certified / tested:

| Fragment kind | Parent | Sub-community 1 |
|---|---|---|
| " St" + continuation | 19 / 56 | 0 / 96 |
| lower-case " st" | 11 / 28 | 6 / 63 |
| "st" / "-st" without space | 8 / 46 | 6 / 60 |
| "St" other spacing | 8 / 22 | 2 / 33 |
| "ST" capitals | 3 / 12 | 2 / 20 |
| word-internal "…st" | 1 / 161 | 2 / 242 |
| longer "St…" tokens (Str, Ste, Stef) | 3 / 180 | 1 / 97 |

So sub-community 1 covers the stand-alone "st" token in non-" St" spellings (16 / 176) and almost nothing else. The parent's 53 "fragments" are mostly a different thing (" St" names). The apparent agreement, "parent 53 fragments, sub-community 1 19 fragments", comes from the coarse label.

A token-class rule gives the same clean separation for the two sub-communities ([[13, 0], [0, 16]] plus the " St" column) but changes what it means. Fix: label by token class crossed with continuation, and report the table in finding 1.

### 4. MAJOR: the statistics as reported

- **Check B (p = 2.5e-10) carries no evidential weight.** The screen required siblings to share at most 5% of explained prompts. The parent was then chosen as the best of 21 on label purity, and the labels were written after reading. Report the table without the p-value and without Cramér's V = 1.00.
- **Checks C and G are one-sided tests whose direction was chosen after looking.** Two of the four (p = 0.028 and 0.017) fail a Bonferroni correction over the 4 to 6 tests reported. They also compare different prompt sets.
- **A better test exists and passes.** On the 346 prompts where both sub-communities are tested (same prompts, both active):
  - 166 fragments: sub-community 0 certified on 0, sub-community 1 on 10 (exact sign test p = 0.002).
  - 122 titles: 8 vs 0 (p = 0.008).
  - Necessary counts: 3 vs 21 on fragments, 12 vs 1 on titles.
  - On each one's certified co-tested prompts, the other's necessity KL is at most 0.29 (medians 0.03 and 0.01).
- **This answers the "merely active on different prompts" worry: it is not just activity.** But 175 of the 346 co-tested prompts are " St", where nothing happens. The effect comes from Saint and lower-case "st" tokens.
- **Independence is nearly fine.** Certified prompts come from 17 of 18, 19 of 19 and 78 of 78 distinct documents. Two of sub-community 0's hits are from the same wiki page (San Bovo).
- **Check D lumps set sizes.** Matched by size:
  - Sub-community 0 vs random 17-neuron sets, titles: 16 / 246 vs 5 / 235, 0 / 172, 3 / 227 (pooled Fisher p = 7e-5).
  - Sub-community 0 vs random 17-neuron sets, fragments: 0 / 169 vs 28 / 544, 36 / 698, 12 / 559.
  - Sub-community 1 vs random 12-neuron sets, fragments: 19 / 611 vs 0 / 275, 4 / 402, 1 / 349.
  - With 3 draws this is descriptive. The honest summary is that sub-community 0 is enriched for Saint-words and depleted for everything else, relative to random subsets.
- **Check F is too weak to cite.** Medians are 0.02 vs 0.00, and sub-community 0 is necessary on only 25 of 246 titles. Report the necessary fraction or an AUC instead (title vs fragment AUC = 0.70).

### 5. MAJOR: layer depth is a competing explanation

- **Sub-community 0** has 7 of 17 neurons at or below layer 10, including three in layer 0. All 18 of its certifying spans start at layers 0 to 5, and 14 end by layer 16.
- **Sub-community 1** has nothing below layer 14 except the shared L0:6586. 9 of its 19 spans start at that neuron's layer 0; the rest sit in layers 14 to 26.
- **Reading:** "sub-community 0 explains Saint tokens" may mean "it holds the early-layer detectors for Saint/San tokens, which pass an early-span sufficiency test". That is token identity again.
- **The shared neuron matters more for sub-community 1.** Removing it (private sets) drops sub-community 1 from 19 to 8 and sub-community 0 from 18 to 15 explained prompts.
- **Not an artefact of the 24-layer skip:** the sets have 14, 9 and 20 member layers.
- **Nested Leiden finds nearly the same partition.** At γ = 128, `leiden:12800000` (9 neurons) lies wholly inside sub-community 0, and `leiden:12800002` has 5 of its 6 neurons in sub-community 1. The case does not show that Method 1 is needed. The Leiden sets were not causally tested.
- **Corpus is not a confound.** Rates have the same sign within wiki, fineweb and finemath.

### 6. MAJOR: the supporting cases are weaker than stated

- **Parent 321.**
  - Check C for sub-community 2 is p = 0.81 (11 / 323 vs 0 / 6). The README omits this.
  - Random subsets do split case vs scenario in the same file: `mm-bkn-random:1` 21 / 0, `:2002` 21 / 0, `:2` 2 / 14, `:2000` 2 / 14.
  - The two HPF sets co-tested only 168 prompts, with 0 vs 4 certified.
  - The HPF random draws have 2 sets and mostly zero counts.
- **Parent 606.** 6 and 8 prompts. Random covers are too sparse to say anything (Cramér's V is nan, 1.00, nan).
- Fix: drop both from the paper, or give them one clause as "similar-looking, not tested".

### 7. MINOR: "next tokens of the document" as the label

- For " St" the label depends on a token the model has not seen, so it is not the model's behaviour.
- For Saint and "st" tokens the label is fixed by the input, so the issue does not arise, but then it is not a behaviour label either.
- Weak evidence that context predicts the label on " St": the parent's necessity KL has median 1.55 on fragments vs 0.09 on titles (AUC 0.375, p = 0.014).
- Fix: store the clean top-k predictions for the roughly 120 certified prompts (a small GPU job), or call the labels "input token class".

### 8. MINOR: errors and inconsistencies

- "all 766 parents": `screen.json` has 766 (world, parent) rows but 756 distinct parents. Ten appear in both Tier 1 and the pilot, not only 615.
- "(2 other, both 'St.' + a saint's name)": one is "S. Maria Portus".
- "They share only a layer-0 neuron" is true for sub-communities 0 and 1. Sub-communities 1 and 2 also share L20:1384, and 4 parent neurons belong to no sub-community.
- "Each is active on the other type but never explains it": true by count, but sub-community 0 is necessary on 3 fragments and sub-community 1 on 1 title.
- "Counts are unweighted (… the prompts per set were sampled under the cap)": see finding 2.
- The reviewer brief says "with no overlap" while the README says one shared neuron. Make clear that the disjointness is of prompts.

## Verdict

The case study survives only in reduced form.

**What holds:**
- Two sub-communities of parent 625 that share one layer-0 neuron and are active together on 346 prompts have a double dissociation in necessity and certification on those same prompts (0 vs 10 and 8 vs 0).
- Sub-community 0 is enriched for Saint-words relative to size-matched random subsets (16 / 246 vs 8 / 634 pooled). Sub-community 1 is enriched for stand-alone "st" relative to 12-neuron random subsets.

**What does not hold:**
- "One token, two behaviours".
- "The parent's two behaviours".
- Illustration of Q1.
- The p = 2.5e-10.
- The two supporting cases as support.

**Wording I would accept:**

> "As an illustration (chosen post hoc as the cleanest of 21 screened parents; not a rate), parent 625 (35 neurons) is active around the tokens 'St', 'st' and 'Saint'. Two of its Method 1 sub-communities, which share one layer-0 neuron, explain different token classes: sub-community 0 (17 neurons, mostly early layers) explains prompts ending in a spelled-out saint word (Saint, San, Sant, Sao: 13 of its 18 explained prompts; 22% of the Saint prompts where it is active), and sub-community 1 (12 neurons, layers 14 to 26) explains prompts ending in a stand-alone 'st' that begins or continues a word (16 of 19). On the 346 prompts where both are active, each explains only its own class (8 vs 0 and 0 vs 10; exact sign tests p = 0.008 and 0.002), and ablating the other set barely moves the output (KL ≤ 0.29). Size-matched random subsets of the parent do not show this selectivity (3 draws). The split is partial: on the capitalised token ' St', which accounts for 34 of the parent's 78 explained prompts, the two sub-communities explain 2; together they explain 26% of the parent's explained prompts, no more than a single random 17-neuron subset (10 to 26 of 78). Labels are input-token classes; we did not record the model's predictions."

**CPU-only additions that would strengthen it (all run above):** the token-class table, the co-tested sign tests, the size-matched random comparison, the span-layer table, and the Leiden-overlap note.

**The one thing that needs a GPU:** the clean top-k predictions on the certified prompts, plus a test of the γ = 128 Leiden sets, to say whether Method 1 adds anything here.
