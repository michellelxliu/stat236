"""Step 0 of the shared-neuron function test (method: docs/methods/shared-neuron-function-test.md). VM, CPU.

Builds the firing lists the test needs from the world's per-layer top-k files:
  post.npz          for every member of the parent (and the candidate): the held-out prompt rows where it is in its
                    layer's top-k ("fires"); key = global neuron id as a string
  freq_L<LL>.npy    firing count of every neuron in the candidate's layer (bincount over all rows), for the
                    popularity-matched same-layer controls

Rows of merged/L<LL>.npz are the held-out kept rows directly (977,991 in causal_tier1; checked: rebuilding
L25#9259's and L25#7511's lists reproduces results/fig1_community29_check/post29.npz exactly).

  python prep.py --hpf p_00029.json --merged-dir <world>/merged --neuron L25#9259 --out <job dir>
Fetch the layers first (only those of the parent's members), e.g.
  python scripts/blob_fetch.py --index blob_index/full_v1_mm_causal_tier1.json --dest <tmp> \
      --include full_v1_mm/causal_tier1/world/merged/L25.npz ...
"""
import argparse
import json
from pathlib import Path

import numpy as np

D = 14336


def parse_neuron(s: str) -> int:
    s = s.strip()
    if s.upper().startswith("L") and "#" in s:
        layer, idx = s[1:].split("#")
        return int(layer) * D + int(idx)
    return int(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hpf", required=True, help="Method 1 fit json of the parent (components, members)")
    ap.add_argument("--merged-dir", required=True, help="dir holding L<LL>.npz (indptr, indices; exactly k per row)")
    ap.add_argument("--neuron", required=True, help="candidate: global id or 'L25#9259'")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = parse_neuron(a.neuron)
    h = json.load(open(a.hpf))
    members = sorted(set(h["members"]) | {S})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    by_layer = {}
    for g in members:
        by_layer.setdefault(g // D, []).append(g)
    post = {}
    for L, gs in sorted(by_layer.items()):
        f = Path(a.merged_dir) / f"L{L:02d}.npz"
        if not f.exists():
            raise SystemExit(f"missing {f}: fetch layer {L} first")
        z = np.load(f)
        ip, ix = z["indptr"], z["indices"]
        k = int(ip[1] - ip[0])
        assert np.all(np.diff(ip) == k), "rows must hold exactly k neurons"
        top = ix.reshape(-1, k)
        for g in gs:
            post[str(g)] = np.nonzero((top == g % D).any(1))[0].astype(np.int32)
        if L == S // D:
            np.save(out / f"freq_L{L:02d}.npy", np.bincount(ix.astype(np.int64), minlength=D))
        print(f"L{L:02d}: {len(gs)} neurons, {len(top):,} rows, k={k}", flush=True)
    np.savez_compressed(out / "post.npz", **post)
    print(f"post.npz: {len(post)} neurons; candidate L{S // D}#{S % D} fires on {len(post[str(S)]):,} rows")


if __name__ == "__main__":
    main()
