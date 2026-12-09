# m1_ground_truth: known circuits in the Method 1 fits

Run 2026-12-07 on the VM from the fit_all_v2 JSONs (Blob `stat236/full_v1_mm/fit_all_v2/hpf_{real,null}/`).
Command: `python3 scripts/m1_ground_truth_check.py --fit-dir <copy of fit_all_v2> --nc neuron-communities --out results/m1_ground_truth`
(neuron-communities on branch mm-fix-hpf-bkn, for the Feucht neuron sets).

Findings: the a/an community stays whole (parent 615: one stable 24-neuron component holds all 5 a/an neurons in the
parent). The 10 Feucht layer-18 neurons in parent 7 are split 3 / 2 / 5-unassigned across stable components and none is
shared; parents 1 and 507 put no Feucht neuron in a stable component. This corrects docs/OSCARS_WORK.md ("seven in one
component, three in another"), which the saved fits do not support.
