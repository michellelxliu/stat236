"""Batch analysis for the shared-neuron screen batch (2026-12-08): loops analyze.py and the rule-3
member panel over every fetched run, then writes one verdict row per candidate.

  python scripts/shared_neuron_batch_analyze.py --runs <dir with batch1/<name>/{job,pass1,pass2,logit_lens.json}> \
      --out results/shared_neuron_batch1 [--workers 3]

Output: results/shared_neuron_batch1/verdicts.csv (one row per candidate: the method's rule outcomes,
key effect sizes, the rule-3 comparison, and the "special" decision per the batch plan), plus each
candidate's gpu/results.{md,json} and unit_comparison.csv under results/shared_neuron_batch1/<name>/.
"""
import argparse
import csv
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=3)
a = ap.parse_args()
RUNS, OUT = Path(a.runs), Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
ANALYZE = "laasya_and_michelle_simple_model/e1_gpu/shared_neuron/analyze.py"
UNITCMP = "scripts/shared_neuron_unit_comparison.py"


def one(run: Path):
    name = run.name
    od = OUT / name
    row = {"name": name}
    try:
        if not (od / "gpu" / "results.json").exists():
            r = subprocess.run([sys.executable, ANALYZE, "--run", str(run), "--out", str(od / "gpu")],
                               capture_output=True, text=True)
            if r.returncode != 0:
                row["status"] = "analyze FAILED: " + (r.stdout + r.stderr).strip().splitlines()[-1][:160]
                return row
        r = subprocess.run([sys.executable, UNITCMP, str(run), str(od / "unit_comparison.csv")],
                           capture_output=True, text=True)
        cmp_out = r.stdout
        if r.returncode != 0:
            row["status"] = "unitcmp FAILED: " + (r.stdout + r.stderr).strip().splitlines()[-1][:160]
            return row
        res = json.load(open(od / "gpu" / "results.json"))
        U = json.load(open(run / "job" / "units.json"))
        ca, cb = U["contexts"]["a"]["cls"], U["contexts"]["b"]["cls"]
        rules = res["rules"]
        row |= {"status": "ok", "neuron": U["neuron_name"],
                "nA": len(U["prompts"][ca]), "nB": len(U["prompts"][cb]),
                "privA": len(U["members_a"]), "privB": len(U["members_b"]),
                "n_controls_b": len(U["controls_b"])}
        for k, v in rules.items():
            row[k] = v
        amd = res["amendment_A"]
        for s, lab in ((ca, "A"), (cb, "B")):
            q2 = amd[s]["Q2"]
            abl = res[s]
            rank = lambda ctl: 1 + sum(1 for c in abl[ctl]["med_index"] if c <= abl["med_index"])
            row |= {f"idx_{lab}": abl["med_index"], f"p_idx_{lab}": abl["p_index"],
                    f"pct_{lab}": q2["pct_index_among_members"], f"class_{lab}": q2["class_"],
                    f"rank_b_{lab}": rank("ctl_b"), f"rank_c_{lab}": rank("ctl_c"),
                    f"dpron_{lab}": abl.get("med_dpron"),
                    f"dpron_rank_b_{lab}": abl["ctl_b"].get("dpron_rank"),
                    f"dpron_rank_c_{lab}": abl["ctl_c"].get("dpron_rank"),
                    f"kl_{lab}": abl["med_klp"], f"flip_{lab}": abl["flip"],
                    f"q1_{lab}": rules.get(f"Q1_{s}_group")}
        pv = res["patch_values"]
        row |= {"h_A": pv[f"m_{ca}"], "h_B": pv[f"m_{cb}"],
                "frac_pos_A": pv[f"frac_pos_{ca}"], "frac_pos_B": pv[f"frac_pos_{cb}"],
                "patch_A": res["patch"][ca]["med_cross_minus_own"], "patch_p_A": res["patch"][ca]["p"],
                "patch_B": res["patch"][cb]["med_cross_minus_own"], "patch_p_B": res["patch"][cb]["p"]}
        # rule 3 from unit_comparison printout
        import re
        m = re.search(r"members significant .*: (\d+) of (\d+)", cmp_out)
        n_both, n_mem = (int(m.group(1)), int(m.group(2))) if m else (None, None)
        m2 = re.search(r"members with two_sided <= candidate's: (\d+)", cmp_out)
        n_within = int(m2.group(1)) if m2 else None
        row |= {"mem_sig_both": n_both, "n_members": n_mem, "mem_within": n_within}
        like_both = row["class_A"] == "like the members" and row["class_B"] == "like the members"
        beats = (row["pct_A"] is not None and row["pct_A"] <= 10 and row["pct_B"] <= 10)
        row["special"] = bool(like_both and beats and n_within == 0)
    except Exception as e:  # noqa: BLE001 - one candidate must not kill the batch
        row["status"] = f"EXC {type(e).__name__}: {e}"
    return row


runs = sorted(p for p in RUNS.iterdir() if (p / "job").is_dir())
print(f"{len(runs)} runs")
with ThreadPoolExecutor(a.workers) as ex:
    rows = list(ex.map(one, runs))
ok = [r for r in rows if r.get("status") == "ok"]
with open(OUT / "verdicts.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
    w.writeheader(); w.writerows(rows)
import collections
print("statuses:", collections.Counter(r["status"].split(":")[0].split(" ")[0] for r in rows))
print("special:", sum(1 for r in ok if r.get("special")),
      "| like-members both sides:", sum(1 for r in ok if r.get("class_A") == r.get("class_B") == "like the members"),
      "| H_generic:", sum(1 for r in ok if r.get("H_generic")),
      "| H_specific:", sum(1 for r in ok if r.get("H_specific")))
print("->", OUT / "verdicts.csv")
