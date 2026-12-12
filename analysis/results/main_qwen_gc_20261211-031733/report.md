# qwen3.5-2b-base, k2, main batch: 8 seeds x 4 arms (main_qwen_gc)

Integrity problems: none
Note: gpu_mem_cap_gb differs across runs: 0.0: U0 L0 X0 P0 U1 L1 X1; 23.5: P1 U2 L2 X2 P2 U3 L3 X3 P3 U4 L4 X4 P4 U5 L5 X5 P5 U6 L6 X6 P6 U7 L7 X7 P7
Config keys that vary across runs: {'arm': 24, 'attempt_dir': 31, 'seed': 28, 'gpu_mem_cap_gb': 25}
tf/gen disagreements at the final eval, all runs: 287; outputs without an end token: 0

## Gate (exact match; atomic on the 27 composed primitives, and IID)

| Arm | atomic mean | atomic min seed | IID mean | IID min seed | atomic-only depth-1 gate failed on seeds |
|---|---|---|---|---|---|
| U | 100.00 | 100.00 | 100.00 | 100.00 | none |
| L | 100.00 | 100.00 | 99.96 | 99.67 | none |
| X | 100.00 | 100.00 | 99.25 | 96.33 | none |
| P | 100.00 | 100.00 | 100.00 | 100.00 | none |

Gate at 95% on arm means: PASS; on every single seed: PASS

## Per seed: IID, Pair and gap (exact match, %)

| Seed | U IID | U Pair | U gap | L IID | L Pair | L gap | X IID | X Pair | X gap | P IID | P Pair | P gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 100.0 | 100.0 | +0.0 | 100.0 | 78.7 | +21.3 | 100.0 | 99.7 | +0.3 | 100.0 | 90.0 | +10.0 |
| 1 | 100.0 | 99.3 | +0.7 | 100.0 | 50.0 | +50.0 | 98.0 | 90.3 | +7.7 | 100.0 | 92.7 | +7.3 |
| 2 | 100.0 | 100.0 | +0.0 | 100.0 | 77.7 | +22.3 | 96.3 | 99.7 | -3.3 | 100.0 | 99.7 | +0.3 |
| 3 | 100.0 | 99.3 | +0.7 | 100.0 | 98.3 | +1.7 | 99.7 | 99.3 | +0.3 | 100.0 | 99.7 | +0.3 |
| 4 | 100.0 | 99.7 | +0.3 | 100.0 | 83.0 | +17.0 | 100.0 | 98.3 | +1.7 | 100.0 | 99.3 | +0.7 |
| 5 | 100.0 | 99.7 | +0.3 | 100.0 | 98.7 | +1.3 | 100.0 | 99.3 | +0.7 | 100.0 | 94.7 | +5.3 |
| 6 | 100.0 | 100.0 | +0.0 | 99.7 | 80.0 | +19.7 | 100.0 | 99.7 | +0.3 | 100.0 | 89.7 | +10.3 |
| 7 | 100.0 | 99.3 | +0.7 | 100.0 | 87.3 | +12.7 | 100.0 | 92.7 | +7.3 | 100.0 | 85.3 | +14.7 |
| mean | 100.0 | 99.7 | +0.3 | 100.0 | 81.7 | +18.3 | 99.2 | 97.4 | +1.9 | 100.0 | 93.9 | +6.1 |

## Contrasts (percentage points; mean [95% t-interval over seeds], exact sign-flip p, seed signs)

| Contrast | exact program match | teacher-forced exact | execution match | program bootstrap 95% (exact) |
|---|---|---|---|---|
| closure (gap X - gap U) | +1.54 [-1.42, +4.50] p=0.289 (+6/-2/0:0) | +1.62 [-1.40, +4.65] p=0.289 (+6/-2/0:0) | +1.54 [-1.36, +4.44] p=0.289 (+6/-2/0:0) | [+0.20, +2.62] |
| wiring (gap X - gap L) | -16.38 [-28.14, -4.61] p=0.008 (+0/-8/0:0) | -16.21 [-27.72, -4.70] p=0.008 (+0/-8/0:0) | -16.33 [-28.10, -4.56] p=0.008 (+0/-8/0:0) | [-18.25, -14.67] |
| vocabulary (gap L - gap U) | +17.92 [+5.16, +30.67] p=0.008 (+8/-0/0:0) | +17.83 [+5.24, +30.42] p=0.008 (+8/-0/0:0) | +17.88 [+5.20, +30.55] p=0.008 (+8/-0/0:0) | [+16.50, +19.33] |
| brevity (gap P - gap U) | +5.79 [+1.28, +10.31] p=0.031 (+7/-1/0:0) | +5.83 [+1.26, +10.41] p=0.031 (+7/-1/0:0) | +5.75 [+1.34, +10.16] p=0.023 (+7/-1/0:0) | [+4.83, +6.75] |

Per-seed differences (exact): closure (gap X - gap U): [0.333, 7.0, -3.333, -0.333, 1.333, 0.333, 0.333, 6.667]; wiring (gap X - gap L): [-21.0, -42.333, -25.667, -1.333, -15.333, -0.667, -19.333, -5.333]; vocabulary (gap L - gap U): [21.333, 49.333, 22.333, 1.0, 16.667, 1.0, 19.667, 12.0]; brevity (gap P - gap U): [10.0, 6.667, 0.333, -0.333, 0.333, 5.0, 10.333, 14.0]

## Per-model criteria (exact match)

- closure_at_least_10_and_ci_excludes_0: False
- pair_error_pct: {'U': 0.3333333333333428, 'L': 18.29166666666667, 'X': 2.625, 'P': 6.125}
- relative_pair_error_reduction_X_to_U: 0.8730158730158694
- relative_reduction_at_least_25pct: True
- wiring_ci_excludes_0: True
- wiring_share: -10.621621621621616
- wiring_share_informative: False
- wiring_share_at_least_two_thirds: False
- null_shape_closure_under_5_and_ci_inside_pm10: True
- support_criteria_all_met_this_model: False

## All splits (exact match %, mean over seeds [min, max])

| Split | U | L | X | P |
|---|---|---|---|---|
| atomic | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| iid | 100.0 [100.0, 100.0] | 100.0 [99.7, 100.0] | 99.2 [96.3, 100.0] | 100.0 [100.0, 100.0] |
| pair | 99.7 [99.3, 100.0] | 81.7 [50.0, 98.7] | 97.4 [90.3, 99.7] | 93.9 [85.3, 99.7] |
| pair_d2 | 100.0 [100.0, 100.0] | 83.3 [46.0, 99.3] | 98.0 [91.3, 100.0] | 95.8 [89.3, 100.0] |
| atomic_only | 56.6 [41.7, 75.6] | 39.2 [32.2, 46.1] | 40.6 [25.6, 75.6] | 59.4 [25.0, 86.1] |
| depth | 69.5 [43.6, 85.4] | 31.6 [0.0, 51.4] | 39.5 [2.4, 89.6] | 83.5 [64.6, 95.6] |
| depth_pair | 67.5 [40.0, 85.0] | 24.6 [0.0, 47.2] | 35.3 [0.6, 71.0] | 73.3 [61.6, 95.2] |
| pair, held-out pair at step 1>2 | 100.0 [100.0, 100.0] | 81.8 [51.3, 100.0] | 98.1 [92.0, 100.0] | 95.1 [88.7, 100.0] |
| pair, held-out pair at step 2>3 | 99.3 [98.7, 100.0] | 81.6 [48.7, 98.0] | 96.7 [88.7, 100.0] | 92.7 [82.0, 99.3] |
| atomic_only depth 2 | 68.8 [52.8, 79.2] | 51.2 [38.9, 59.7] | 51.2 [34.7, 88.9] | 66.5 [38.9, 86.1] |
| atomic_only depth 3 | 48.5 [34.3, 73.1] | 31.2 [22.2, 41.7] | 33.6 [19.4, 66.7] | 54.6 [15.7, 86.1] |
| depth depth 4 | 95.6 [73.0, 100.0] | 76.2 [0.0, 100.0] | 78.6 [9.0, 100.0] | 100.0 [100.0, 100.0] |
| depth depth 5 | 98.2 [92.0, 100.0] | 58.1 [0.0, 97.0] | 57.4 [3.0, 99.0] | 98.6 [96.0, 100.0] |
| depth depth 6 | 79.4 [17.0, 99.0] | 16.6 [0.0, 48.0] | 30.8 [0.0, 95.0] | 92.4 [67.0, 100.0] |
| depth depth 7 | 52.1 [10.0, 91.0] | 5.1 [0.0, 20.0] | 18.8 [0.0, 74.0] | 74.8 [39.0, 95.0] |
| depth depth 8 | 22.1 [5.0, 51.0] | 2.1 [0.0, 10.0] | 12.0 [0.0, 83.0] | 51.9 [18.0, 85.0] |
| depth_pair depth 4 | 94.2 [81.0, 100.0] | 58.8 [0.0, 98.0] | 74.6 [3.0, 100.0] | 92.4 [87.0, 100.0] |
| depth_pair depth 5 | 96.1 [89.0, 100.0] | 48.1 [0.0, 93.0] | 50.9 [0.0, 96.0] | 87.8 [71.0, 100.0] |
| depth_pair depth 6 | 74.8 [13.0, 97.0] | 11.1 [0.0, 34.0] | 25.9 [0.0, 78.0] | 80.4 [71.0, 98.0] |
| depth_pair depth 7 | 51.0 [9.0, 90.0] | 4.0 [0.0, 16.0] | 17.5 [0.0, 68.0] | 62.9 [29.0, 94.0] |
| depth_pair depth 8 | 21.4 [2.0, 44.0] | 1.1 [0.0, 6.0] | 7.6 [0.0, 46.0] | 43.2 [18.0, 84.0] |

## Execution match % (mean over seeds)

| Split | U | L | X | P |
|---|---|---|---|---|
| atomic | 100.0 | 100.0 | 100.0 | 100.0 |
| iid | 100.0 | 100.0 | 99.2 | 100.0 |
| pair | 99.7 | 81.8 | 97.4 | 94.0 |
| pair_d2 | 100.0 | 83.3 | 98.0 | 95.8 |
| atomic_only | 57.2 | 40.2 | 40.8 | 59.7 |
| depth | 72.2 | 34.6 | 41.9 | 86.1 |
| depth_pair | 70.1 | 27.8 | 38.0 | 75.9 |

## First-error class of failed items, pooled over seeds

- iid L: 1/2400 failed; {'wrong_length': 1}
- iid X: 18/2400 failed; {'wrong_return_field': 17, 'wrong_primitive': 1}
- pair U: 8/2400 failed; {'wrong_primitive': 7, 'wrong_length': 1}; position {'at junction step': 8}; trained successor of the previous primitive at the held-out junction: 6
- pair L: 439/2400 failed; {'wrong_primitive': 437, 'wrong_length': 1, 'wrong_order': 1}; position {'at junction step': 438, 'after junction': 1}; trained successor of the previous primitive at the held-out junction: 398
- pair X: 63/2400 failed; {'wrong_primitive': 54, 'wrong_return_field': 8, 'wrong_prev_out_other': 1}; position {'at junction step': 53, 'after junction': 10}; trained successor of the previous primitive at the held-out junction: 40
- pair P: 147/2400 failed; {'wrong_primitive': 147}; position {'at junction step': 147}; trained successor of the previous primitive at the held-out junction: 133
- pair_d2 L: 200/1200 failed; {'wrong_primitive': 199, 'wrong_length': 1}; position {'at junction step': 200}; trained successor of the previous primitive at the held-out junction: 182
- pair_d2 X: 24/1200 failed; {'wrong_primitive': 23, 'wrong_prev_out_trained_pred': 1}; position {'at junction step': 24}; trained successor of the previous primitive at the held-out junction: 19
- pair_d2 P: 50/1200 failed; {'wrong_primitive': 50}; position {'at junction step': 50}; trained successor of the previous primitive at the held-out junction: 49
- atomic_only U: 625/1440 failed; {'wrong_primitive': 624, 'wrong_length': 1}
- atomic_only L: 875/1440 failed; {'wrong_primitive': 867, 'wrong_length': 4, 'wrong_own_out_field': 3, 'wrong_in_field': 1}
- atomic_only X: 855/1440 failed; {'wrong_primitive': 739, 'wrong_prev_out_other': 30, 'wrong_prev_out_own': 27, 'wrong_prev_out_trained_pred': 25, 'wrong_in_field': 20, 'wrong_return_field': 13, 'wrong_length': 1}
- atomic_only P: 585/1440 failed; {'wrong_primitive': 585}
- depth U: 1220/4000 failed; {'wrong_length': 731, 'wrong_primitive': 488, 'unparseable': 1}
- depth L: 2734/4000 failed; {'wrong_length': 1955, 'wrong_primitive': 775, 'wrong_order': 3, 'unparseable': 1}
- depth X: 2420/4000 failed; {'wrong_length': 1408, 'wrong_primitive': 941, 'wrong_prev_out_other': 30, 'wrong_prev_out_own': 30, 'wrong_return_field': 8, 'wrong_order': 2, 'wrong_prev_out_trained_pred': 1}
- depth P: 659/4000 failed; {'wrong_primitive': 514, 'wrong_length': 143, 'wrong_order': 2}
- depth_pair U: 1300/4000 failed; {'wrong_length': 726, 'wrong_primitive': 572, 'unparseable': 2}; position {'after junction': 934, 'at junction step': 253, 'before junction': 113}; trained successor of the previous primitive at the held-out junction: 24
- depth_pair L: 3015/4000 failed; {'wrong_length': 1677, 'wrong_primitive': 1335, 'wrong_order': 1, 'unparseable': 1, 'wrong_in_field': 1}; position {'at junction step': 1248, 'after junction': 1297, 'before junction': 470}; trained successor of the previous primitive at the held-out junction: 547
- depth_pair X: 2588/4000 failed; {'wrong_length': 1352, 'wrong_primitive': 1105, 'wrong_prev_out_other': 72, 'wrong_prev_out_own': 39, 'wrong_return_field': 11, 'wrong_prev_out_trained_pred': 5, 'wrong_order': 4}; position {'at junction step': 713, 'after junction': 1367, 'before junction': 508}; trained successor of the previous primitive at the held-out junction: 108
- depth_pair P: 1067/4000 failed; {'wrong_primitive': 959, 'wrong_length': 100, 'wrong_order': 8}; position {'at junction step': 637, 'before junction': 76, 'after junction': 354}; trained successor of the previous primitive at the held-out junction: 437

## Exploratory: chains that revisit a primitive (A>B>A)

- iid.U: revisit: 100.0% of 133 items (12 chains); no_revisit: 100.0% of 2267 items (204 chains)
- iid.L: revisit: 100.0% of 133 items (12 chains); no_revisit: 100.0% of 2267 items (204 chains)
- iid.X: revisit: 87.2% of 133 items (12 chains); no_revisit: 100.0% of 2267 items (204 chains)
- iid.P: revisit: 100.0% of 133 items (12 chains); no_revisit: 100.0% of 2267 items (204 chains)
- pair.U: revisit: 95.9% of 74 items (74 chains); no_revisit: 99.8% of 2326 items (2326 chains)
- pair.L: revisit: 75.7% of 74 items (74 chains); no_revisit: 81.9% of 2326 items (2326 chains)
- pair.X: revisit: 87.8% of 74 items (74 chains); no_revisit: 97.7% of 2326 items (2326 chains)
- pair.P: revisit: 90.5% of 74 items (74 chains); no_revisit: 94.0% of 2326 items (2326 chains)

## Exact match by eval step (mean over seeds, %)

| Split.arm | 0 | 160 | 320 | 480 | 640 | 800 |
|---|---|---|---|---|---|---|
| atomic.U | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| atomic.L | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| atomic.X | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| atomic.P | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| iid.U | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| iid.L | 0.0 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0 |
| iid.X | 0.0 | 98.7 | 99.3 | 99.3 | 99.2 | 99.2 |
| iid.P | 0.0 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0 |
| pair.U | 0.0 | 99.6 | 99.6 | 99.7 | 99.7 | 99.7 |
| pair.L | 0.0 | 79.9 | 81.0 | 81.4 | 81.6 | 81.7 |
| pair.X | 0.0 | 95.3 | 97.0 | 97.3 | 97.3 | 97.4 |
| pair.P | 0.0 | 91.2 | 93.2 | 93.7 | 94.0 | 93.9 |
| pair_d2.U | 0.0 | 99.8 | 100.0 | 100.0 | 100.0 | 100.0 |
| pair_d2.L | 0.0 | 81.8 | 82.7 | 83.0 | 83.2 | 83.3 |
| pair_d2.X | 0.0 | 95.3 | 97.8 | 97.9 | 98.1 | 98.0 |
| pair_d2.P | 0.0 | 93.2 | 95.5 | 95.6 | 95.8 | 95.8 |
| atomic_only.U | 0.0 | 52.4 | 55.0 | 55.9 | 56.3 | 56.6 |
| atomic_only.L | 0.0 | 38.1 | 39.0 | 39.2 | 39.2 | 39.2 |
| atomic_only.X | 0.0 | 35.7 | 39.7 | 40.2 | 40.8 | 40.6 |
| atomic_only.P | 0.0 | 57.0 | 58.9 | 59.0 | 59.5 | 59.4 |
| depth.U | 0.0 | 69.5 | 69.1 | 69.2 | 69.3 | 69.5 |
| depth.L | 0.0 | 33.1 | 32.5 | 32.1 | 31.9 | 31.6 |
| depth.X | 0.0 | 41.4 | 39.2 | 39.3 | 39.3 | 39.5 |
| depth.P | 0.0 | 82.0 | 83.2 | 83.5 | 83.7 | 83.5 |
| depth_pair.U | 0.0 | 67.4 | 66.9 | 67.4 | 67.5 | 67.5 |
| depth_pair.L | 0.0 | 24.9 | 24.6 | 24.7 | 24.6 | 24.6 |
| depth_pair.X | 0.0 | 36.7 | 34.5 | 35.0 | 35.0 | 35.3 |
| depth_pair.P | 0.0 | 69.4 | 71.9 | 72.6 | 73.2 | 73.3 |

Train loss, last epoch mean, by arm (mean over seeds): U 0.0000, L 0.0000, X 0.0000, P 0.0000

Not done: mixed logistic model with average marginal effects (statsmodels is not installed in .venv; nothing is installed while queues depend on package parity); continuous teacher-forced outcomes from eval .npz; probes/final.npz
