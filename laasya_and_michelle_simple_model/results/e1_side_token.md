# E1 side-token check (CPU, from published medians)

Uses published *median* delta log-prob per bridge (e1_results.md), not per-prompt tests. Negative means ablation lowers that side's top-class log-prob. Zero-ish values (±0.000) are effectively no movement. Per-prompt shards are on Blob/Cannon, not local.

| group | n | both sides down | X down | Y down | median dX | median dY |
|---|---|---|---|---|---|---|
| E1 two-sided (b) | 6 | 1 | 2 | 3 | +0.000 | -0.011 |
| other bridges | 69 | 20 | 32 | 33 | +0.000 | +0.000 |

Share both-sides-down: two-sided **17%** [0, 50] vs other **29%** [18, 42]; difference **-12** [-39, +29] (parent bootstrap).

## The six E1 two-sided bridges

| bridge | parent | top X | dX | top Y | dY | both down? |
|---|---|---|---|---|---|---|
| L27#10602 | 1 | `201` | -0.000 | `200` | -0.029 | no |
| L25#38 | 48 | `are` | -0.010 | `be` | +0.023 | no |
| L28#8678 | 94 | `two` | -0.031 | `2` | -0.021 | yes |
| L25#639 | 156 | `,` | +0.007 | `million` | +0.000 | no |
| L5#5645 | 163 | `example` | +0.000 | `the` | +0.011 | no |
| L23#6282 | 189 | `{` | +0.000 | `frac` | -0.084 | no |

## Reading

- Only **1 of 6** E1 two-sided bridges (L28#8678, `two` vs `2`) has median top-class log-prob down on **both** sides. Several others move one side or move the wrong way.
- Among the other 69 bridges, both-sides-down is also common by this coarse median rule (20/69), so the E1 rank-test winners are **not** enriched for side-token necessity in these medians.
- Conclusion for the paper: E1’s two-sided KL excess is mostly **not** carried by the sides’ top next tokens. Keep E1 as a weak / exploratory causal probe.
