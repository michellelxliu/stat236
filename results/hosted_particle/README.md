# With the input token fixed, do the MODEL-split sub-communities follow the prediction? (2026-12-08)

Michelle, 2026-12-07:
- "To solve the 'holding the input token fixed' issue, what if you generate synthetic input data?"
- "Let's put each test sentence into real corpus text."
- "Draft and implement this plan."

Plan and pre-registration, written before the run, with Amendment A made before any ablation result:
[`docs/plans/2026-12-07-hosted-particle-test.md`](../../docs/plans/2026-12-07-hosted-particle-test.md).
The open question came from [`results/subtype_prevalence/README.md`](../subtype_prevalence/README.md).

## Design, in one paragraph

Three Tier 1 parents whose sibling sets split by the model's predicted word:

| parent | set A | set B | A's word | B's word |
|---|---|---|---|---|
| 98 | 8863 | 8865 | " up" | " out" |
| 213 | 15382 | 15386 | " in" | " into" |
| 75 | 7076 | 7078 | " less" | " more" |

- **Sentences.** Each ends on a fixed word: a verb, or a degree word for parent 75. Its earlier words steer the
  model toward A's word or B's. Example: "...so she asked the children to **pick**" (→ up) vs "...it was hard to
  **pick**" (→ out). There are 3 sentences per steer per fixed word.
- **Real text before each sentence.** Every sentence was placed after a sentence break in 12 real held-out
  documents: 6 from prompts that only A explains and 6 from prompts that only B explains.
- **The intervention.** On each of the 2,160 items, each set was zero-ablated at the last position. This is the
  same code path as the causal certification.
- **Two measures:**
  - how much the predicted word's log-prob drops;
  - how much the log-odds of A's word over B's word move.

  Both are measured against a no-edit row from the same pass.
- **What counts.** Only items where the model's clean top-1 is the steered word, and only fixed words with at least
  3 such items per steer.
- **Unit of analysis:** the fixed word, so the input token is the same on both sides of every comparison.

## Result

**All three parents: "tracks the prediction"** (pre-registered rule 4). The same verdict holds when items are
included by the sign of the log-probs instead of top-1.

| parent | fixed words | DD | S_A | S_B | ENG_A | ENG_B |
|---|---|---|---|---|---|---|
| 98 (up / out) | 11 | +2.68 (p 0.0005) | +2.14 | +2.72 | +1.27 | +1.22 |
| 213 (in / into) | 9 | +2.76 (p 0.002) | +2.60 | +1.13 | +1.84 | +0.65 |
| 75 (less / more) | 8 | +0.68 (p 0.004) | +2.53 | +0.20 | +0.38 | +0.25 |

All values are medians over fixed words, in nats. Every test has p ≤ 0.004 (one-sided Wilcoxon). DD, S_A and S_B
are above 0 for every fixed word in every parent (28 of 28).
- **DD:** A serves A's word and B serves B's word, beyond generic support of whatever is predicted.
- **S_A, S_B:** with the input token fixed, the set's push changes with what is predicted.
- **ENG_A, ENG_B:** the set matters for its own word on its own items.

**In plain words.** Take a fixed verb. When the model is about to say " up", removing set A costs " up" a median
1.3 nats (0.1 to 2.2 by verb) and removing set B costs it about nothing. When the same verb is about to be followed by " out", it is the other way
round. The per-word tables in [`results.md`](results.md) show this cross pattern (N_B on A-steered items and N_A on
B-steered items are about 0) for almost every verb. Parents 213 and 75 show it as well. So the split we found by
MODEL labels follows what the model is about to say, not only which input word came last.

**Activations (exploratory) point the same way.** A's members are active when A's word is predicted and not
otherwise. For parent 98 the mean activation of A's members is +0.36 vs +0.03; for parent 213, +1.06 vs −0.16. B's
members show the mirror pattern.

### Things that qualify it

- **Random covers sometimes do it too, but more weakly.** A random cover is a random subset of the parent, drawn
  with the same sizes. Some random-cover pairs also get "tracks the prediction":
  - parent 98: draws 1 and 2;
  - parent 213: draw 1.

  Their dissociation is much weaker (DD 0.36–0.82 against the sub pair's 2.7). The pre-registered secondary test
  (sub DD minus random-cover DD, per fixed word) is positive in all three parents (+1.86, +2.46, +0.76; p ≤ 0.004).

  Reading: the parent as a whole carries both behaviours, so a random half of it picks up some of each. Method 1's
  split separates them far more cleanly than chance does.
- **Parent 75's B set is closer to a fixed "more" push.** S_B is small (+0.20): B pushes " more" over " less" by
  about 1 nat whatever the context (E_B ≈ −0.9 vs −1.3). It still passes the rule, because the direction holds on
  all 8 words. A (" less") is strongly gated by the prediction (S_A +2.5).
- **"Prediction" here means the context-determined prediction.** The steering contexts differ in their words, so
  this test cannot separate "follows the predicted word" from "follows the context words that set it up". What it
  does rule out is the explanation we could not test before: that the sets only respond to the last input token's
  class.
- **The sentences are hand-written** (`sentences.json`, by Claude, before any output was seen), and only a fraction
  steer the model as intended. Inclusion ranged from 1 to 36 of 36 items per fixed word and steer. Two fixed words
  were dropped for too few items: "pick" (98, up side 2/36) and "look" (213, in side 1/36).
- **Zero-ablation at the last position only,** as in certification. Effects of the sets at earlier positions are
  not tested.

### Deviations from the plan (all reported, none changes a verdict's inputs)

1. **Rule 1 strictly fails on one item.** Rule 1 requires the no-edit row's KL ≤ 0.01 (Amendment A) on every item.
   One positive-control item (item 2261, a real parent-75 prompt) has 0.0133. All 2,160 hosted items, which every
   decisive test uses, are ≤ 0.0064 (99th percentile 0.0022). Read strictly, the rule says the run is invalid. I
   have not changed the rule; this is for Michelle to judge.
2. **Amendment A was made after the first job's smoke step, before any ablation result.**
   - The first job (66966550, `gpu_test`, 31 min) stopped at the smoke step's runner check: the no-edit-row KL was
     1.6×10⁻³ against a limit of 10⁻³ that I had taken from a tiny CPU model.
   - Effects were then paired with the same pass's no-edit row, and the limit was set to 0.01.
   - The smoke process had also hung for about 27 minutes at exit. Smoke and the full pass now run in one process,
     which ends with `os._exit`.
   - Nothing of value was lost: the smoke output was deleted and the step re-run.

## Positive control (real prompts, unedited)

On prompts certified for A, ablating A gives a median KL of 1.1–1.6 and ablating B gives 0.00; on prompts certified
for B, the reverse. 95–100% of own-set prompts are at or above the 0.7 necessity threshold, so the runner
reproduces the certification.

## Run record

- **Prompts.** Everything the model received is stored:
  - [`sentences.json`](../../laasya_and_michelle_simple_model/e1_gpu/hosted_particle/sentences.json): the
    sentences;
  - `job/items.jsonl`: per item, its sentence, host prompt id, host ending and token count;
  - `job/items.npz`: the exact token ids;
  - `job/sets.json`: the members of every set.

  All of these are under `laasya_and_michelle_simple_model/e1_gpu/hosted_particle/` and in Blob.
- **Model:** base Llama-3.1-8B, revision d04e592b, in bf16. It ran one forward pass per item (plus cached-tail
  rows), with no sampling and no reasoning trace.
- **Stored per item:** the clean top-20 ids and log-probs; each row's log-probs of the two words, KL and top-1; and
  the parent members' activations.
- **Jobs:**

  | job | partition | resources | result |
  |---|---|---|---|
  | 66966550 | `gpu_test` | 1 MIG 3g.20gb slice, 4 CPUs, 32 GB | failed at the smoke step's runner check (31 min) |
  | 66972916 | `gpu_test` | same | completed in 17 min: 9.7 min for 2,268 items, then upload |

  Both are fairshare-exempt.
- **Code:** `laasya_and_michelle_simple_model/e1_gpu/hosted_particle/`:
  - `build.py` (VM): hosts and items;
  - `run.py` (GPU), which uses `neuron_communities.tail.Trunk`;
  - `analyze.py` (VM);
  - job script `e1_gpu/cannon/hosted_particle.sh`.

  `run/meta/sha256.txt` holds the hashes of the code and inputs the job ran.
- **Checks before the run:**
  - `run.py` on a tiny random Llama: the no-edit row reproduces the clean pass, the Trunk rows match a plain forward
    with hooks, and shards resume;
  - `analyze.py` recovered planted "tracks", "fixed direction" and "generic" effects;
  - on the real model, the smoke step found Trunk vs plain forward ≤ 0.12 nats.
- **Blob:**
  - job outputs `full_v1_mm/hosted_particle/` (26 files, verified by the job; index
    `blob_index/full_v1_mm_hosted_particle.json`);
  - this folder `full_v1_mm/hosted_particle_results/` (index
    `blob_index/full_v1_mm_hosted_particle_results.json`).

```
PY=neuron-communities/.venv/bin/python; E=laasya_and_michelle_simple_model/e1_gpu/hosted_particle
$PY $E/build.py --world <tier1 world> --nc neuron-communities --sentences $E/sentences.json --cache <dir> --out $E/job
# Cannon: cd laasya_and_michelle_simple_model && sbatch -A rcai_lab -p gpu_test -t 03:00:00 -c 4 --mem=32G --gres=gpu:1 \
#     gpu_job.sbatch bash e1_gpu/cannon/hosted_particle.sh
$PY $E/analyze.py --job $E/job --run results/hosted_particle/run/pass --out results/hosted_particle
```
