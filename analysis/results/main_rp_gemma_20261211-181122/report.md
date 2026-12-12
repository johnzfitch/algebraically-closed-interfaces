# gemma-4-e2b, k2, main batch: 8 seeds x 4 arms (main_rp_gemma)

Integrity problems: none
Config keys that vary across runs: {'attempt_dir': 31, 'arm': 24, 'seed': 28}
tf/gen disagreements at the final eval, all runs: 791; outputs without an end token: 1030

## Gate (exact match; atomic on the 27 composed primitives, and IID)

| Arm | atomic mean | atomic min seed | IID mean | IID min seed | atomic-only depth-1 gate failed on seeds |
|---|---|---|---|---|---|
| U | 99.54 | 98.77 | 99.67 | 98.67 | none |
| L | 99.54 | 98.77 | 99.62 | 98.00 | none |
| X | 99.54 | 97.53 | 98.79 | 92.33 | none |
| P | 98.92 | 96.30 | 99.88 | 99.67 | none |

Gate at 95% on arm means: PASS; on every single seed: FAIL

## Per seed: IID, Pair and gap (exact match, %)

| Seed | U IID | U Pair | U gap | L IID | L Pair | L gap | X IID | X Pair | X gap | P IID | P Pair | P gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 99.0 | 96.3 | +2.7 | 100.0 | 96.0 | +4.0 | 100.0 | 92.0 | +8.0 | 100.0 | 80.7 | +19.3 |
| 1 | 98.7 | 98.0 | +0.7 | 99.3 | 70.3 | +29.0 | 100.0 | 95.7 | +4.3 | 99.7 | 95.3 | +4.3 |
| 2 | 100.0 | 99.0 | +1.0 | 99.7 | 96.7 | +3.0 | 99.3 | 99.0 | +0.3 | 99.7 | 97.0 | +2.7 |
| 3 | 100.0 | 99.0 | +1.0 | 100.0 | 89.7 | +10.3 | 99.3 | 98.3 | +1.0 | 100.0 | 100.0 | +0.0 |
| 4 | 99.7 | 99.7 | +0.0 | 100.0 | 79.7 | +20.3 | 100.0 | 80.3 | +19.7 | 100.0 | 98.0 | +2.0 |
| 5 | 100.0 | 96.7 | +3.3 | 100.0 | 98.0 | +2.0 | 92.3 | 85.3 | +7.0 | 100.0 | 100.0 | +0.0 |
| 6 | 100.0 | 98.0 | +2.0 | 100.0 | 99.3 | +0.7 | 99.3 | 97.3 | +2.0 | 100.0 | 99.3 | +0.7 |
| 7 | 100.0 | 84.7 | +15.3 | 98.0 | 87.3 | +10.7 | 100.0 | 83.3 | +16.7 | 99.7 | 97.0 | +2.7 |
| mean | 99.7 | 96.4 | +3.2 | 99.6 | 89.6 | +10.0 | 98.8 | 91.4 | +7.4 | 99.9 | 95.9 | +4.0 |

## Contrasts (percentage points; mean [95% t-interval over seeds], exact sign-flip p, seed signs)

| Contrast | exact program match | teacher-forced exact | execution match | program bootstrap 95% (exact) |
|---|---|---|---|---|
| closure (gap X - gap U) | +4.12 [-1.42, +9.67] p=0.062 (+5/-2/0:1) | +4.12 [-1.17, +9.42] p=0.039 (+7/-1/0:0) | +4.29 [-1.25, +9.84] p=0.062 (+5/-2/0:1) | [+2.21, +5.83] |
| wiring (gap X - gap L) | -2.63 [-11.14, +5.89] p=0.609 (+4/-4/0:0) | -2.67 [-11.31, +5.98] p=0.625 (+4/-4/0:0) | -2.58 [-11.02, +5.85] p=0.609 (+4/-4/0:0) | [-4.76, -0.66] |
| vocabulary (gap L - gap U) | +6.75 [-3.09, +16.59] p=0.188 (+5/-3/0:0) | +6.79 [-3.14, +16.72] p=0.188 (+5/-3/0:0) | +6.88 [-2.79, +16.54] p=0.172 (+5/-3/0:0) | [+5.33, +8.17] |
| brevity (gap P - gap U) | +0.71 [-6.13, +7.55] p=0.734 (+4/-4/0:0) | +0.58 [-6.22, +7.39] p=0.773 (+4/-4/0:0) | +0.83 [-6.08, +7.74] p=0.711 (+4/-4/0:0) | [-0.37, +1.75] |

Per-seed differences (exact): closure (gap X - gap U): [5.333, 3.667, -0.667, 0.0, 19.667, 3.667, -0.0, 1.333]; wiring (gap X - gap L): [4.0, -24.667, -2.667, -9.333, -0.667, 5.0, 1.333, 6.0]; vocabulary (gap L - gap U): [1.333, 28.333, 2.0, 9.333, 20.333, -1.333, -1.333, -4.667]; brevity (gap P - gap U): [16.667, 3.667, 1.667, -1.0, 2.0, -3.333, -1.333, -12.667]

## Per-model criteria (exact match)

- closure_at_least_10_and_ci_excludes_0: False
- pair_error_pct: {'U': 3.5833333333333286, 'L': 10.375, 'X': 8.583333333333329, 'P': 4.083333333333343}
- relative_pair_error_reduction_X_to_U: 0.5825242718446605
- relative_reduction_at_least_25pct: True
- wiring_ci_excludes_0: False
- wiring_share: -0.6363636363636382
- wiring_share_informative: False
- wiring_share_at_least_two_thirds: False
- null_shape_closure_under_5_and_ci_inside_pm10: True
- support_criteria_all_met_this_model: False

## All splits (exact match %, mean over seeds [min, max])

| Split | U | L | X | P |
|---|---|---|---|---|
| atomic | 99.6 [98.9, 100.0] | 99.6 [98.9, 100.0] | 99.6 [97.8, 100.0] | 99.0 [96.7, 100.0] |
| iid | 99.7 [98.7, 100.0] | 99.6 [98.0, 100.0] | 98.8 [92.3, 100.0] | 99.9 [99.7, 100.0] |
| pair | 96.4 [84.7, 99.7] | 89.6 [70.3, 99.3] | 91.4 [80.3, 99.0] | 95.9 [80.7, 100.0] |
| pair_d2 | 94.9 [82.0, 100.0] | 82.1 [60.7, 100.0] | 90.4 [62.7, 100.0] | 93.2 [61.3, 100.0] |
| atomic_only | 55.0 [30.0, 80.6] | 41.2 [32.2, 52.2] | 22.5 [7.2, 40.0] | 67.8 [25.6, 88.3] |
| depth | 22.5 [1.2, 48.2] | 28.3 [4.6, 57.4] | 28.3 [0.0, 51.0] | 32.8 [10.2, 46.0] |
| depth_pair | 19.8 [1.8, 45.6] | 22.4 [1.6, 46.0] | 22.4 [0.4, 37.2] | 28.4 [9.0, 38.2] |
| pair, held-out pair at step 1>2 | 96.4 [85.3, 100.0] | 89.9 [68.7, 99.3] | 93.2 [84.0, 99.3] | 97.2 [86.7, 100.0] |
| pair, held-out pair at step 2>3 | 96.4 [84.0, 99.3] | 89.3 [72.0, 99.3] | 89.7 [75.3, 100.0] | 94.6 [74.7, 100.0] |
| atomic_only depth 2 | 62.2 [38.9, 88.9] | 50.5 [37.5, 63.9] | 27.1 [4.2, 52.8] | 71.0 [30.6, 95.8] |
| atomic_only depth 3 | 50.2 [24.1, 78.7] | 35.1 [28.7, 44.4] | 19.4 [6.5, 31.5] | 65.7 [22.2, 99.1] |
| depth depth 4 | 61.4 [0.0, 99.0] | 66.8 [8.0, 100.0] | 66.4 [0.0, 100.0] | 74.6 [31.0, 100.0] |
| depth depth 5 | 16.5 [0.0, 50.0] | 33.1 [2.0, 82.0] | 26.6 [0.0, 52.0] | 47.4 [20.0, 76.0] |
| depth depth 6 | 19.2 [1.0, 59.0] | 19.2 [4.0, 47.0] | 30.5 [0.0, 59.0] | 21.4 [0.0, 67.0] |
| depth depth 7 | 12.5 [0.0, 38.0] | 18.2 [2.0, 39.0] | 15.6 [0.0, 42.0] | 17.2 [0.0, 45.0] |
| depth depth 8 | 2.8 [0.0, 7.0] | 4.4 [0.0, 19.0] | 2.4 [0.0, 13.0] | 3.5 [0.0, 9.0] |
| depth_pair depth 4 | 54.5 [0.0, 96.0] | 54.1 [3.0, 85.0] | 56.4 [0.0, 94.0] | 68.4 [18.0, 99.0] |
| depth_pair depth 5 | 14.2 [0.0, 49.0] | 26.9 [1.0, 71.0] | 24.6 [1.0, 58.0] | 42.5 [17.0, 71.0] |
| depth_pair depth 6 | 15.5 [2.0, 43.0] | 15.2 [4.0, 44.0] | 20.4 [1.0, 45.0] | 17.0 [0.0, 58.0] |
| depth_pair depth 7 | 11.1 [1.0, 32.0] | 12.4 [0.0, 29.0] | 9.0 [0.0, 22.0] | 12.5 [0.0, 43.0] |
| depth_pair depth 8 | 3.8 [0.0, 10.0] | 3.2 [0.0, 13.0] | 1.9 [0.0, 6.0] | 1.6 [0.0, 5.0] |

## Execution match % (mean over seeds)

| Split | U | L | X | P |
|---|---|---|---|---|
| atomic | 99.6 | 99.6 | 99.6 | 99.0 |
| iid | 99.7 | 99.6 | 98.8 | 99.9 |
| pair | 96.6 | 89.7 | 91.4 | 96.0 |
| pair_d2 | 94.9 | 82.1 | 90.6 | 93.2 |
| atomic_only | 55.3 | 41.7 | 23.3 | 68.1 |
| depth | 26.1 | 32.2 | 31.3 | 39.1 |
| depth_pair | 23.3 | 26.5 | 25.2 | 34.0 |

## First-error class of failed items, pooled over seeds

- atomic U: 3/720 failed; {'wrong_primitive': 3}
- atomic L: 3/720 failed; {'wrong_length': 2, 'wrong_primitive': 1}
- atomic X: 3/720 failed; {'wrong_return_field': 2, 'wrong_length': 1}
- atomic P: 7/720 failed; {'wrong_primitive': 4, 'wrong_length': 3}
- iid U: 8/2400 failed; {'wrong_primitive': 8}
- iid L: 9/2400 failed; {'wrong_primitive': 6, 'wrong_in_field': 2, 'wrong_length': 1}
- iid X: 29/2400 failed; {'wrong_primitive': 28, 'wrong_length': 1}
- iid P: 3/2400 failed; {'wrong_primitive': 3}
- pair U: 86/2400 failed; {'wrong_primitive': 85, 'wrong_length': 1}; position {'at junction step': 84, 'after junction': 2}; trained successor of the previous primitive at the held-out junction: 41
- pair L: 249/2400 failed; {'wrong_primitive': 243, 'wrong_own_out_field': 3, 'wrong_length': 2, 'wrong_in_field': 1}; position {'at junction step': 247, 'after junction': 2}; trained successor of the previous primitive at the held-out junction: 141
- pair X: 206/2400 failed; {'wrong_primitive': 177, 'wrong_return_field': 11, 'wrong_prev_out_other': 7, 'wrong_in_field': 5, 'wrong_length': 2, 'wrong_prev_out_trained_pred': 2, 'wrong_prev_out_own': 1, 'unparseable': 1}; position {'after junction': 22, 'at junction step': 181, 'before junction': 3}; trained successor of the previous primitive at the held-out junction: 80
- pair P: 98/2400 failed; {'wrong_primitive': 98}; position {'at junction step': 96, 'after junction': 1, 'before junction': 1}; trained successor of the previous primitive at the held-out junction: 53
- pair_d2 U: 61/1200 failed; {'wrong_primitive': 61}; position {'at junction step': 35, 'before junction': 26}; trained successor of the previous primitive at the held-out junction: 15
- pair_d2 L: 215/1200 failed; {'wrong_primitive': 209, 'unparseable': 5, 'wrong_length': 1}; position {'at junction step': 122, 'before junction': 93}; trained successor of the previous primitive at the held-out junction: 60
- pair_d2 X: 115/1200 failed; {'wrong_primitive': 110, 'wrong_length': 2, 'wrong_return_field': 2, 'wrong_in_field': 1}; position {'at junction step': 59, 'before junction': 52, 'after junction': 4}; trained successor of the previous primitive at the held-out junction: 34
- pair_d2 P: 81/1200 failed; {'wrong_primitive': 75, 'unparseable': 4, 'wrong_order': 1, 'wrong_length': 1}; position {'at junction step': 22, 'before junction': 58, 'after junction': 1}; trained successor of the previous primitive at the held-out junction: 18
- atomic_only U: 648/1440 failed; {'wrong_primitive': 643, 'wrong_length': 4, 'unparseable': 1}
- atomic_only L: 846/1440 failed; {'wrong_primitive': 784, 'wrong_in_field': 36, 'wrong_own_out_field': 18, 'wrong_length': 6, 'unparseable': 2}
- atomic_only X: 1116/1440 failed; {'wrong_primitive': 756, 'wrong_prev_out_other': 167, 'wrong_in_field': 98, 'wrong_prev_out_own': 34, 'wrong_prev_out_trained_pred': 30, 'wrong_return_field': 26, 'wrong_length': 3, 'unparseable': 2}
- atomic_only P: 463/1440 failed; {'wrong_primitive': 358, 'wrong_length': 86, 'unparseable': 19}
- depth U: 3101/4000 failed; {'wrong_length': 1473, 'wrong_primitive': 1291, 'unparseable': 330, 'wrong_order': 7}
- depth L: 2866/4000 failed; {'wrong_primitive': 1667, 'wrong_length': 1013, 'unparseable': 126, 'wrong_in_field': 29, 'wrong_own_out_field': 18, 'wrong_order': 13}
- depth X: 2868/4000 failed; {'wrong_primitive': 1377, 'wrong_length': 1224, 'wrong_prev_out_other': 113, 'unparseable': 89, 'wrong_prev_out_own': 22, 'wrong_return_field': 14, 'wrong_prev_out_trained_pred': 12, 'wrong_in_field': 11, 'wrong_order': 6}
- depth P: 2687/4000 failed; {'wrong_primitive': 1939, 'wrong_length': 714, 'wrong_order': 34}
- depth_pair U: 3207/4000 failed; {'wrong_primitive': 1499, 'wrong_length': 1381, 'unparseable': 319, 'wrong_order': 8}; position {'after junction': 1822, 'before junction': 623, 'at junction step': 762}; trained successor of the previous primitive at the held-out junction: 120
- depth_pair L: 3105/4000 failed; {'wrong_primitive': 2041, 'wrong_length': 872, 'unparseable': 128, 'wrong_in_field': 30, 'wrong_own_out_field': 25, 'wrong_order': 9}; position {'at junction step': 1065, 'before junction': 578, 'after junction': 1462}; trained successor of the previous primitive at the held-out junction: 335
- depth_pair X: 3102/4000 failed; {'wrong_primitive': 1675, 'wrong_length': 1055, 'wrong_prev_out_other': 154, 'unparseable': 147, 'wrong_prev_out_own': 24, 'wrong_in_field': 22, 'wrong_return_field': 11, 'wrong_prev_out_trained_pred': 8, 'wrong_order': 6}; position {'at junction step': 979, 'after junction': 1527, 'before junction': 596}; trained successor of the previous primitive at the held-out junction: 239
- depth_pair P: 2864/4000 failed; {'wrong_primitive': 2153, 'wrong_length': 648, 'wrong_order': 39, 'unparseable': 24}; position {'at junction step': 767, 'after junction': 1397, 'before junction': 700}; trained successor of the previous primitive at the held-out junction: 189

## Exploratory: chains that revisit a primitive (A>B>A)

- iid.U: revisit: 100.0% of 133 items (12 chains); no_revisit: 99.6% of 2267 items (204 chains)
- iid.L: revisit: 98.5% of 133 items (12 chains); no_revisit: 99.7% of 2267 items (204 chains)
- iid.X: revisit: 97.0% of 133 items (12 chains); no_revisit: 98.9% of 2267 items (204 chains)
- iid.P: revisit: 100.0% of 133 items (12 chains); no_revisit: 99.9% of 2267 items (204 chains)
- pair.U: revisit: 93.2% of 74 items (74 chains); no_revisit: 96.5% of 2326 items (2326 chains)
- pair.L: revisit: 83.8% of 74 items (74 chains); no_revisit: 89.8% of 2326 items (2326 chains)
- pair.X: revisit: 77.0% of 74 items (74 chains); no_revisit: 91.9% of 2326 items (2326 chains)
- pair.P: revisit: 97.3% of 74 items (74 chains); no_revisit: 95.9% of 2326 items (2326 chains)

## Exact match by eval step (mean over seeds, %)

| Split.arm | 0 | 40 | 80 | 120 | 160 | 200 |
|---|---|---|---|---|---|---|
| atomic.U | 0.0 | 76.9 | 99.0 | 99.6 | 99.6 | 99.6 |
| atomic.L | 0.0 | 62.6 | 97.8 | 99.6 | 99.6 | 99.6 |
| atomic.X | 0.0 | 48.1 | 96.7 | 99.2 | 99.6 | 99.6 |
| atomic.P | 0.0 | 80.0 | 97.4 | 98.3 | 99.0 | 99.0 |
| iid.U | 0.0 | 72.6 | 99.1 | 99.7 | 99.7 | 99.7 |
| iid.L | 0.0 | 40.3 | 98.0 | 99.1 | 99.6 | 99.6 |
| iid.X | 0.0 | 13.8 | 92.8 | 98.0 | 98.8 | 98.8 |
| iid.P | 0.0 | 67.8 | 97.6 | 99.6 | 99.8 | 99.9 |
| pair.U | 0.0 | 58.7 | 94.6 | 96.3 | 96.5 | 96.4 |
| pair.L | 0.0 | 24.9 | 79.7 | 86.5 | 89.4 | 89.6 |
| pair.X | 0.0 | 8.3 | 78.0 | 88.5 | 91.0 | 91.4 |
| pair.P | 0.0 | 60.1 | 90.7 | 94.0 | 96.1 | 95.9 |
| pair_d2.U | 0.0 | 62.1 | 89.6 | 95.5 | 95.1 | 94.9 |
| pair_d2.L | 0.0 | 24.3 | 75.3 | 82.4 | 83.1 | 82.1 |
| pair_d2.X | 0.0 | 11.8 | 76.7 | 84.1 | 89.9 | 90.4 |
| pair_d2.P | 0.0 | 60.1 | 87.2 | 91.3 | 93.2 | 93.2 |
| atomic_only.U | 0.0 | 26.6 | 53.5 | 54.7 | 54.9 | 55.0 |
| atomic_only.L | 0.0 | 9.9 | 30.3 | 37.0 | 40.7 | 41.2 |
| atomic_only.X | 0.0 | 1.0 | 11.6 | 19.0 | 22.2 | 22.5 |
| atomic_only.P | 0.0 | 30.5 | 54.3 | 65.2 | 68.1 | 67.8 |
| depth.U | 0.0 | 12.5 | 27.7 | 22.5 | 22.4 | 22.5 |
| depth.L | 0.0 | 4.0 | 20.9 | 24.2 | 28.0 | 28.3 |
| depth.X | 0.0 | 1.2 | 14.4 | 25.4 | 27.5 | 28.3 |
| depth.P | 0.0 | 16.0 | 34.8 | 33.0 | 32.7 | 32.8 |
| depth_pair.U | 0.0 | 9.2 | 25.0 | 20.1 | 19.9 | 19.8 |
| depth_pair.L | 0.0 | 1.3 | 14.1 | 18.5 | 22.4 | 22.4 |
| depth_pair.X | 0.0 | 0.3 | 9.3 | 18.7 | 22.1 | 22.4 |
| depth_pair.P | 0.0 | 13.8 | 29.5 | 27.2 | 28.5 | 28.4 |

Train loss, last epoch mean, by arm (mean over seeds): U 0.0000, L 0.0000, X 0.0000, P 0.0000

Not done: mixed logistic model with average marginal effects (statsmodels is not installed in .venv; nothing is installed while queues depend on package parity); continuous teacher-forced outcomes from eval .npz; probes/final.npz
