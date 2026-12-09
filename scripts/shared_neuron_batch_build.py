"""Batch builder for the shared-neuron function test over every screen candidate (2026-12-08).

Takes the 428 screen rows that met the method's power bar (nA, nB >= 100; >= 8 private members per side),
minus the 3 already tested, and for each: rebuilds the firing lists, derives token classes by the
pre-registered automatic rule (below), and builds a GPU job dir with build.py --classes-file.

Automatic class rule (fixed before any GPU result; batch plan doc records it):
  words = document next tokens of the context prompts (decode, strip, lowercase);
  a word is eligible for a side if it is alphabetic and occurs >= 2 times on that side;
  it is assigned to the side where its frequency is >= 2x the other side's;
  clsA/clsB = the assigned words' token ids (every vocab token decoding to one of the words);
  the candidate is BUILT only if both classes cover >= 10% of their own side's prompts.
  Candidates failing this are recorded as unclassifiable (reason kept), not built.

  python scripts/shared_neuron_batch_build.py --data <scratchpad>/data --out-jobs <jobs/batch1> \
      --post-cache <scratchpad>/batch_post --manifest <jobs/batch1>/manifest.txt [--build-workers 4]
"""
import argparse
import collections
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

D = 14336
TOKENIZER = ("/home/michellelxliu/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B/snapshots/"
             "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b/tokenizer.json")
TOKENS = "results/subtype_claim/inputs/heldout_tokens.npz"
DONE = {(26 * D + 9502, "1-3"), (27 * D + 6280, "1-2"), (27 * D + 5107, "0-2")}

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="dir with full_v1_mm/causal_tier{1,2}/fit_pilot/hpf_real + tier1 world/merged")
ap.add_argument("--out-jobs", required=True)
ap.add_argument("--post-cache", required=True, help="dir for per-parent post npz + per-layer freq npy (not synced)")
ap.add_argument("--manifest", required=True)
ap.add_argument("--build-workers", type=int, default=4)
ap.add_argument("--screen", default="results/shared_neuron_screen/screen.json")
a = ap.parse_args()
OUT = Path(a.out_jobs); OUT.mkdir(parents=True, exist_ok=True)
PC = Path(a.post_cache); PC.mkdir(parents=True, exist_ok=True)

rows = json.load(open(a.screen))
cand = [r for r in rows if r["nA"] >= 100 and r["nB"] >= 100 and r["privA"] >= 8 and r["privB"] >= 8
        and (r["gid"], r["pair"]) not in DONE]
print(f"{len(cand)} candidates")
parents = {}
for r in cand:
    parents.setdefault((r["tier"], r["parent"]), []).append(r)

# ---- fits: members per parent; needed gids and layers
fits = {}
for (tier, p) in parents:
    fits[(tier, p)] = json.load(open(f"{a.data}/full_v1_mm/{tier}/fit_pilot/hpf_real/p_{p:05d}.json"))
need = sorted(set().union(*[set(h["members"]) for h in fits.values()]))
cand_layers = sorted({r["gid"] // D for r in cand})
by_layer = collections.defaultdict(list)
for g in need:
    by_layer[g // D].append(g)
print(f"{len(need)} neurons over {len(by_layer)} layers; candidate layers {cand_layers}")

# ---- one pass over layers: post lists + candidate-layer freq
post = {}
for L in sorted(set(by_layer) | set(cand_layers)):
    z = np.load(f"{a.data}/full_v1_mm/causal_tier1/world/merged/L{L:02d}.npz")
    ip, ix = z["indptr"], z["indices"]
    k = int(ip[1] - ip[0]); assert np.all(np.diff(ip) == k)
    top = ix.reshape(-1, k)
    for g in by_layer.get(L, []):
        post[g] = np.nonzero((top == g % D).any(1))[0].astype(np.int32)
    if L in cand_layers:
        f = PC / f"freq_L{L:02d}.npy"
        if not f.exists():
            np.save(f, np.bincount(ix, minlength=D).astype(np.int64))
    print(f"L{L:02d}", end=" ", flush=True)
print()
for (tier, p), h in fits.items():
    f = PC / f"post_{tier}_{p:05d}.npz"
    if not f.exists():
        np.savez(f, **{str(g): post[g] for g in h["members"]})

# ---- next-token words
T = np.load(TOKENS)
nxt = T["next"]
tok = Tokenizer.from_file(TOKENIZER)
print("decoding vocab...", flush=True)
vocab_word = [tok.decode([i]).strip().lower() for i in range(tok.get_vocab_size())]
word_ids = collections.defaultdict(list)
for i, w in enumerate(vocab_word):
    if w:
        word_ids[w].append(i)
word_of = np.array(vocab_word + [""], dtype=object)  # index -1 (next = -1) -> ""

# ---- per candidate: contexts, classes, build
records, manifest = [], []

def classify(r):
    tier, p = r["tier"], r["parent"]
    h = fits[(tier, p)]
    comp = {c["k"]: set(c["members"]) for c in h["components"]}
    ka, kb = (int(x) for x in r["pair"].split("-"))
    g = r["gid"]
    A = sorted(comp[ka] - comp[kb] - {g}); B = sorted(comp[kb] - comp[ka] - {g})
    F = post[g]
    nA = np.zeros(len(F), np.int16); nB = np.zeros(len(F), np.int16)
    for m in A:
        nA += np.isin(F, post[m], assume_unique=True)
    for m in B:
        nB += np.isin(F, post[m], assume_unique=True)
    sa = F[(nA >= 2) & (nB < 2)]; sb = F[(nB >= 2) & (nA < 2)]
    rec = {"name": f"l{g // D}_{g % D}_p{ka}_{kb}", "neuron": r["neuron"], "tier": tier, "parent": p,
           "pair": r["pair"], "fires": len(F), "nA": len(sa), "nB": len(sb),
           "privA": len(A), "privB": len(B)}
    if min(len(sa), len(sb)) < 100:
        rec["status"] = "context<100 on rebuild"
        return rec, None
    ca = collections.Counter(word_of[nxt[sa]]); cb = collections.Counter(word_of[nxt[sb]])
    fa = {w: c / len(sa) for w, c in ca.items() if w and w.isalpha() and c >= 2}
    fb = {w: c / len(sb) for w, c in cb.items() if w and w.isalpha() and c >= 2}
    clsA = sorted(w for w in fa if fa[w] >= 2 * (cb.get(w, 0) / len(sb)))
    clsB = sorted(w for w in fb if fb[w] >= 2 * (ca.get(w, 0) / len(sa)))
    covA = sum(fa[w] for w in clsA); covB = sum(fb[w] for w in clsB)
    rec |= {"covA": round(covA, 3), "covB": round(covB, 3),
            "wordsA": len(clsA), "wordsB": len(clsB),
            "topA": ",".join(sorted(clsA, key=lambda w: -fa[w])[:4]),
            "topB": ",".join(sorted(clsB, key=lambda w: -fb[w])[:4])}
    if not clsA or not clsB or covA < 0.10 or covB < 0.10:
        rec["status"] = "unclassifiable (coverage)"
        return rec, None
    jd = OUT / rec["name"]; jd.mkdir(exist_ok=True)
    idsA = sorted({i for w in clsA for i in word_ids[w]})
    idsB = sorted({i for w in clsB for i in word_ids[w]})
    (jd / "classes_file.json").write_text(json.dumps({"clsA": idsA, "clsB": idsB}))
    (jd / "classes_words.json").write_text(json.dumps({"clsA": clsA, "clsB": clsB,
                                                       "covA": covA, "covB": covB}))
    rec["status"] = "build"
    args = ["--hpf", f"{a.data}/full_v1_mm/{tier}/fit_pilot/hpf_real/p_{p:05d}.json",
            "--post", str(PC / f"post_{tier}_{p:05d}.npz"),
            "--freq-layer", str(PC / f"freq_L{g // D:02d}.npy"),
            "--tokens", TOKENS, "--tokenizer", TOKENIZER, "--out", str(jd),
            "--neuron", r["neuron"], "--comp-a", str(ka), "--comp-b", str(kb),
            "--classes", "clsA,clsB", "--classes-file", str(jd / "classes_file.json"),
            "--cls-a", "clsA", "--cls-b", "clsB",
            "--cap-side", "1000", "--cap-neither", "500", "--seed", "0",
            "--expect-a", str(len(sa)), "--expect-b", str(len(sb))]
    return rec, args

def build(rec_args):
    rec, args = rec_args
    if args is None:
        return rec
    r = subprocess.run([sys.executable, "laasya_and_michelle_simple_model/e1_gpu/shared_neuron/build.py"] + args,
                       capture_output=True, text=True)
    if r.returncode != 0:
        rec["status"] = "build FAILED: " + (r.stdout + r.stderr).strip().splitlines()[-1][:200]
        return rec
    z = np.load(OUT / rec["name"] / "rows.npz")
    rec["rows"] = int(len(z["row_id"]))
    # freq file must sit in the job dir for the Cannon tokens/lens steps
    import shutil
    shutil.copy(PC / f"freq_L{int(rec['neuron'][1:].split('#')[0]):02d}.npy",
                OUT / rec["name"] / f"freq_L{int(rec['neuron'][1:].split('#')[0]):02d}.npy")
    return rec

todo = [classify(r) for r in cand]
print("classified:", collections.Counter(t[0].get("status") for t in todo))
with ThreadPoolExecutor(a.build_workers) as ex:
    records = list(ex.map(build, todo))
built = [r for r in records if r.get("rows")]
built.sort(key=lambda r: -r["rows"])
Path(a.manifest).write_text("".join(r["name"] + "\n" for r in built))
with open(OUT / "batch_records.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=sorted({k for r in records for k in r}))
    w.writeheader(); w.writerows(records)
print("statuses:", collections.Counter(r["status"].split(":")[0] for r in records))
print(f"built {len(built)}; total rows {sum(r['rows'] for r in built):,}; "
      f"max {built[0]['rows']:,} ({built[0]['name']}); manifest {a.manifest}")
