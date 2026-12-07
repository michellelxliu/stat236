# Merges in the threshold hierarchy: causal effect of the union vs its parts (causal_thr world)

Tested clusters: 2283. Merge events (union with >= 2 tested children): 432; grow events (one child plus former singletons): 700. Paired (union, child, prompt) rows: 16,069; merge triples (union and both largest children on one prompt): 167.

## 1. Certified rate of the union vs its children (HT-weighted, one row per merge event)

| merge level | events | median union size | union certified | best child certified | union passes where no child does |
|---|---|---|---|---|---|
| z <= 64 | 1 | 74 | 0.015 (mean 0.015) | 0.014 (mean 0.014) | 0.00 |
| 96 | 18 | 75 | 0.000 (mean 0.033) | 0.005 (mean 0.038) | 0.00 |
| 128 | 96 | 76 | 0.000 (mean 0.008) | 0.005 (mean 0.010) | 0.08 |
| 192 | 142 | 55 | 0.005 (mean 0.009) | 0.005 (mean 0.013) | 0.10 |
| 256 | 131 | 41 | 0.005 (mean 0.012) | 0.005 (mean 0.012) | 0.18 |
| >= 384 | 44 | 22 | 0.010 (mean 0.034) | 0.000 (mean 0.014) | 0.30 |

## 2. Same prompts: ablating the union vs ablating one child

Rows are (union, child, prompt) with both tested. 'Gain' = union necessary where the child is not. 'Grow' unions add former singletons, not another cluster, so they control for adding neurons. Intervals resample parents.

| kind | merge level | rows | parents | median neurons added | child necessary | union necessary | gain (U nec, X not) | loss (X nec, U not) | median KL(U) - KL(X) |
|---|---|---|---|---|---|---|---|---|---|
| merge | 96 | 122 | 16 | 15 | 0.041 | 0.049 | 0.016 [0.000, 0.038] | 0.008 | 0.000 |
| merge | 128 | 938 | 95 | 52 | 0.009 | 0.039 | 0.031 [0.018, 0.045] | 0.000 | 0.002 |
| merge | 192 | 2,240 | 139 | 33 | 0.011 | 0.034 | 0.024 [0.017, 0.031] | 0.000 | 0.004 |
| merge | 256 | 2,334 | 128 | 26 | 0.004 | 0.045 | 0.041 [0.030, 0.054] | 0.001 | 0.012 |
| merge | >= 384 | 939 | 42 | 14 | 0.013 | 0.079 | 0.067 [0.039, 0.100] | 0.001 | 0.019 |
| merge | all | 6,584 | 211 | 27 | 0.009 | 0.045 | 0.037 [0.029, 0.045] | 0.001 | 0.007 |
| grow | z <= 64 | 389 | 90 | 2 | 0.036 | 0.039 | 0.003 [0.000, 0.008] | 0.000 | -0.000 |
| grow | 96 | 635 | 147 | 7 | 0.020 | 0.022 | 0.002 [0.000, 0.005] | 0.000 | 0.000 |
| grow | 128 | 586 | 89 | 19 | 0.019 | 0.026 | 0.009 [0.002, 0.017] | 0.002 | 0.000 |
| grow | 192 | 2,369 | 94 | 1 | 0.013 | 0.015 | 0.003 [0.001, 0.005] | 0.001 | 0.000 |
| grow | 256 | 2,494 | 98 | 3 | 0.016 | 0.028 | 0.013 [0.007, 0.021] | 0.001 | 0.001 |
| grow | >= 384 | 3,012 | 113 | 3 | 0.007 | 0.016 | 0.009 [0.005, 0.014] | 0.000 | 0.002 |
| grow | all | 9,485 | 215 | 3 | 0.013 | 0.021 | 0.008 [0.005, 0.011] | 0.001 | 0.000 |

### Gain per neuron added (merge vs grow, matched on neurons added)

| neurons added | merge rows | merge gain | grow rows | grow gain |
|---|---|---|---|---|
| 1–1 | 0 | – | 3,080 | 0.003 [0.001, 0.004] |
| 2–3 | 94 | 0.000 [0.000, 0.000] | 2,190 | 0.009 [0.004, 0.015] |
| 4–8 | 650 | 0.038 [0.015, 0.060] | 1,979 | 0.007 [0.003, 0.011] |
| 9–32 | 3,170 | 0.031 [0.021, 0.042] | 2,165 | 0.015 [0.008, 0.022] |
| 33–200 | 2,670 | 0.046 [0.036, 0.056] | 71 | 0.028 [0.000, 0.077] |

## 3. Merge triples: does the union do what neither part does?

Prompts on which the union U and its two largest children A, B were all tested.

| merge level | prompts | parents | U necessary | A or B necessary | U necessary, neither A nor B | U certified | A or B certified | U certified, neither A nor B |
|---|---|---|---|---|---|---|---|---|
| 256 | 76 | 24 | 0.105 | 0.026 | 0.092 [0.018, 0.149] | 0.066 | 0.000 | 0.066 [0.000, 0.125] |
| >= 384 | 51 | 16 | 0.039 | 0.039 | 0.020 [0.000, 0.077] | 0.039 | 0.000 | 0.039 [0.000, 0.103] |
| all | 167 | 61 | 0.084 | 0.036 | 0.060 [0.015, 0.104] | 0.048 | 0.000 | 0.048 [0.007, 0.092] |
