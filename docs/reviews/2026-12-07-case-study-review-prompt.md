# Prompt given to the adversarial reviewer of the parent-625 case study (2026-12-07)

Agent: Claude Code `Agent` tool, subagent_type general-purpose, model `fable` (Fable 5.2), default effort.
Requested by Michelle: "Run this case study by an adversarial Fable 5.2 reviewer. Then integrate that reviewer's
critiques/comments/suggestions to redraft the case study."

---

You are an adversarial reviewer for a research write-up (Stat 236 project: overlapping neuron communities in
Llama-3.1-8B, extending Shilov et al., arXiv 2611.23112). Your job is to find what is wrong, overstated, unsupported or
missing in one case study, and to say what would fix it. Do not be polite; be specific and check claims against the
data and code yourself rather than trusting the write-up.

The claim under review: in Tier 2 parent community 625 (35 MLP neurons), which handles the token " St"/"st", one
Method 1 sub-community (17 neurons) explains "saint title" prompts (a saint's name follows) and another (12 neurons)
explains "st as a word fragment" prompts, with no overlap; random subsets of the parent do not split this way. Two
weaker cases (parents 321, 606) are offered as support.

Read, in /home/michellelxliu/stat236:
- `results/case_study_subtypes/README.md` (the case study as written) and `docs/writeup/results_method1_outline.md`
  section 2.3 (how it would enter the paper).
- `results/case_study_subtypes/parent625/case_study.md` (+ parent321, parent606).
- The code: `scripts/case_study_search.py` (screen and ranking), `scripts/case_study_subtypes.py` (labels and tests),
  `scripts/heldout_prompt_text.py` (prompt decoding).
- Data you can analyse with Python (system `python3` has numpy/pandas/scipy; `neuron-communities/.venv/bin/python`
  also has pyarrow/tokenizers): `results/case_study_subtypes/inputs/pairs.csv` (every tested (prompt, set) pair of the
  three parents' sets: p = prompt id, src/k/draw = set, kl_drop = necessity KL, kl_sub = best sub-span sufficiency KL,
  cert = certified, w = Horvitz–Thompson weight), `inputs/prompts.jsonl` (decoded text per prompt: context tail,
  target token, next tokens of the document), `inputs/cands.json` (set members; neuron id = layer * 14336 + index),
  `parent625/pairs_labelled.csv`, and `search/` (screen of all 766 parents, purity scores, decoded prompts).
- Definitions of necessity / sufficiency / certification: `docs/METHODOLOGY.md` section 6.1–6.2.
- Population-level context: `results/causal_questions/README.md`.

Do NOT edit any file in the repository. You may write scratch files only under
/tmp/claude-1000/-home-michellelxliu-stat236/dea0cc00-db8e-4cd9-9a69-f059e4abcef1/scratchpad/review/.
Do not run anything on a GPU or a cluster, and do not download data (everything needed is local).

Things to probe (not exhaustive; add your own):
1. Is the label rule sound? Re-label a sample of the prompts yourself and report disagreements. Does the "fragment"
   category mix different behaviours (e.g. surnames like "Seymour St|edman", words split mid-word, all-caps)? Would a
   different, defensible rule change the result?
2. Are the statistics valid? Independence of (prompt, set) pairs, the choice of Fisher tests, one- vs two-sided,
   selection (the parent was picked after reading 21 candidates), multiple testing across checks, small counts, the
   random-cover comparison with only 3 draws.
3. Is there a simpler explanation? E.g. are the two sub-communities simply active on different prompts (matching rule:
   >= 2 members in the top-5), so "explains different prompts" follows from "is matched on different prompts"? Is the
   split a layer-span artefact (which layers each set occupies vs the 24-layer limit and sub-span rule)? Does the
   corpus source (wiki vs fineweb vs finemath) confound it? Check the numbers.
4. Does the evidence support "two behaviours of the parent"? How much of the parent's explained prompts do the two
   sub-communities actually cover, and what explains the rest?
5. Is the "next tokens of the document" a fair stand-in for the model's behaviour?
6. Is anything in the README or outline wrong, inconsistent with the files, or overstated? Quote it.
7. What additional CPU-only analysis on the local files would most strengthen or break the claim? If cheap, run it
   and report the numbers.

Report: a list of findings, most serious first. For each: the claim or step, what is wrong (with the numbers or file
lines you checked), severity (fatal / major / minor), and a concrete fix (an analysis, a rewording, or a caveat). End
with a verdict: does the case study survive, in what reduced form, and what exact wording would you accept for the
paper?
