# Plan: shared-neuron function test on every screen candidate ("batch1"), 2026-12-08

Michelle, 2026-12-08: "Run the method on all 428 candidates from the screen. Launch subagents as needed."
Method: `docs/methods/shared-neuron-function-test.md`. Screen: `results/shared_neuron_screen/` (2,015 rows, 428
met the power bar nA, nB ≥ 100 and ≥ 8 private members per side). Written before any GPU result exists.

## Population

The 428 power-bar rows minus the 3 already tested (L26#9502 1-3, L27#6280 1-2, L27#5107 0-2) = **425
candidates** (312 Tier 1, 113 Tier 2; one test per (shared neuron, sub-community pair)). Contexts are rebuilt
from the firing data exactly as in the single-candidate runs (≥ 2 private co-firers of one group, < 2 of the
other, candidate excluded); a candidate whose rebuilt context drops below 100 prompts is excluded and recorded.

## Automatic class rule (replaces the per-case hand choice; fixed before any GPU result)

Hand-chosen classes do not scale to 425 cases, so classes come from one rule applied to each candidate's
context next-token tables (document next token; decode, strip, lowercase):

- a word is **eligible** for a side if it is alphabetic and occurs ≥ 2 times among that side's next tokens;
- an eligible word is **assigned** to a side if its frequency there is ≥ 2× its frequency on the other side
  (so the two classes are disjoint by construction);
- **clsA / clsB** = each side's assigned words, as explicit token-id classes (every vocabulary token whose
  decoded-stripped-lowercased form is one of the words; build.py `--classes-file`, the L27#5107 machinery);
- the candidate is **tested only if both classes cover ≥ 10% of their own side's prompts**. The rest are
  recorded as *unclassifiable at the method's class-coverage bar* with their coverages — they are part of the
  batch's denominator and are reported, not silently dropped.

The lens step's class-name probes are meaningless for synthetic class names (clsA/clsB); the lens is kept as
the top-30/bottom-30 token lists only — the same reduced role as in the L0#6586 and L27#5107 runs.

## Prompt caps (compute; fixed before the run)

A few candidates fire on tens of thousands of held-out prompts (max 29,253), which would multiply the batch's
GPU cost several-fold for no power. Each candidate's prompt set is capped **after** the context and
min-side checks, by uniform random subsampling with a fixed seed (numpy default_rng(0), build.py `--cap-side
1000 --cap-neither 500`): at most 1,000 prompts per context and 500 neither/both prompts. Contexts below the
caps are used in full. All statistics are per-prompt medians and Wilcoxon tests, unbiased under uniform
subsampling; 1,000 prompts per side is ~3–7× the earlier single runs.

## Job and runner

- Per candidate, exactly the single-candidate pipeline (build.py job; stream_eval pass 1 with α ∈ {0, 0.5, 2,
  4}, paired no-edit rows, fp32 tail, h recorded; patching pass 2 cross/own/identity; logit lens), with the
  default control sets: (b) up to 19 parent members outside both groups (**the pool may be smaller, even
  empty** — recorded per candidate, reported descriptively when < 19), (c) 19 same-layer out-of-parent
  neurons matched on firing count.
- Batch driver `e1_gpu/cannon/shared_neuron_batch.sh` (new; dry-run tested): one worker per MIG slice, each
  processing its stride of the cost-sorted manifest one candidate at a time; no smoke step (the pipeline is
  validated by 5 single runs; pass 1's own finiteness checks remain); per-candidate upload to Blob
  `full_v1_mm/batch1/<name>/` with md5 verification; resumable (DONE markers + shard skipping).
- gpu_test (fairshare-exempt), 2 jobs × 8 MIG slices, 12 h, ~48 CPUs / 320 GB per job (≤ 6 CPUs and 40 GB per
  MIG). A short pilot (8 small candidates, LIMIT=1) validates the driver and calibrates throughput before the
  full submission. Built: **286 tested candidates** (139 unclassifiable at the coverage bar; 0 lost their
  contexts on rebuild), 35.6M pass-1 rows total, largest candidate 360k ≈ 106 slice-hours compute +
  per-candidate overhead ≈ 8 h per slice over 16.

## Decision rules (per candidate: the method's section 4, as in the five single-candidate runs)

All at α = 0, per-prompt medians, index = Δ(own class) − Δ(other class):

- **Q1** per group (median member index < 0, Wilcoxon over members p ≤ 0.05, below the (c) controls). A side
  with < 10 members is flagged low-powered; a Q1 failure never counts against the candidate.
- **Q2** per context: "like the members" (index < 0, p ≤ 0.05, at or below own-group members' median);
  "generic" (Δown, Δother, class mass all < 0 at p ≤ 0.05); else "neither".
- **H-specific** (original rule): index < 0, p ≤ 0.05, rank 1 of 20 against both control sets, both sides —
  decided only where (b) has its full 19 units; otherwise decided on (c) alone with (b) descriptive (the
  established deviation). **H-generic**, **H-info** as written.
- **"Special"**: (1) like the members on both contexts; (2) index percentile ≤ 10 among own-group members on
  both; (3) no private member with index < 0 at p ≤ 0.05 on both contexts and a two-sided measure (max of its
  two indices) at or below the candidate's (`scripts/shared_neuron_unit_comparison.py`).
- **Multiple testing** (new at this scale): per-candidate verdicts keep the method's thresholds unchanged for
  comparability with cases 1–5, and the batch summary additionally reports how many "special" and
  "like-the-members" calls survive Benjamini–Hochberg at FDR 5% applied to the per-side index p-values across
  all tested candidates. Headline rates are reported against both denominators: tested candidates and all 428.

## Analysis and record

`scripts/shared_neuron_batch_analyze.py` (verified: reproduces the 3 single-run verdicts exactly) runs
analyze.py + the rule-3 member panel per candidate and writes one verdict row each to
`results/shared_neuron_batch1/verdicts.csv`. The batch gets one summary section in
`docs/shared_neuron_case_studies.md` (verdict counts, the denominator, the strongest cases named) rather than
425 hand-written sections; everything is uploaded to Blob (`full_v1_mm/batch1/` per candidate, VM-side
results under `full_v1_mm/shared_neuron_batch1_results/`).

## Expectation recorded before the run (not a rule)

From 5 cases: most candidates will be "not special" (generic or family members); the magnitude-coded
mechanism should dominate; "special" calls should concentrate in the screen's high next-token-separation
rows. The batch turns the case-study anecdotes into a rate with a pre-registered denominator.

## Addendum (2026-12-08, before results): typology reporting

`docs/shared_neuron_case_studies.md` now carries a neuron typology (added in a parallel session at
Michelle's request). The batch summary will classify every tested candidate into it and report counts
per type, mapped from verdicts.csv columns:

- **1a** two-sided switch, distinctive: `special == True`
- **1b** two-sided switch, redundant: like-members on both sides but `mem_within > 0` (or percentile > 10)
- **2** generic workhorse: H-generic verdict (ablation moves class mass the same way on both sides / Q2-generic pattern)
- **3** passenger: everything else

The summary will also test the typology's selection-signal hypothesis on the batch: high next-token
separation between sides predicts type 1, extreme balance predicts type 2. Both signals are in
batch_records.csv (screen columns), so this is a cross-tab of screen signal vs resulting type. This
addendum changes reporting only; the pre-registered per-candidate tests and thresholds are unchanged.

### Addendum 2 (2026-12-08, before full-batch results): typology is now a 2x2 grid

The typology in docs/shared_neuron_case_studies.md was revised (parallel session): rows = function
(switch: psi < 0 in both contexts, judged on psi*; context-free: all Deltas < 0 with psi ~ 0, judged on
class-mass rank among members; passenger = null), columns = distinctive vs redundant vs the parent's
private members. Cells: 1a switch+distinctive (= special), 1b switch+redundant, 2d context-free+
distinctive, 2r context-free+redundant (empty so far — a prediction the batch tests), 3 passenger.
Encoding (sign vs magnitude, from h) stays an orthogonal annotation.

Batch mapping change: the former type-2 bucket (H-generic) is split 2d/2r by whether any private
member beats the candidate on the class-mass effect. verdicts.csv currently ranks candidates among
controls/members on the *index* (rank_b/rank_c, pct columns), not on class mass; the index is ~0 for
context-free units, so it is a poor splitter. At analysis time: if unit_comparison.csv carries
per-member class-mass deltas, compute the proper class-mass rank; otherwise approximate with the
available rank columns and say so explicitly in the batch summary rather than reporting an undivided
type 2.

Resolution: results.json already stores the class-mass measure per control (`med_dpron`, `dpron_rank`)
and ctl_b are the parent's private members, so the 2d/2r split uses `dpron_rank_b` on both sides
(rank 1 on both = 2d), extracted by shared_neuron_batch_analyze.py (updated). Caveat: when the (b)
pool is empty (n_controls_b = 0; some parents have no eligible private-member controls) the rank is
vacuously 1 — those type-2 candidates are reported as "2, member comparison unavailable" rather than
2d, with dpron_rank_c given as a flagged approximation.
