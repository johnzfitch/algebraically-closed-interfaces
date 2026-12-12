# smollm3-3b-base, k2, main batch: 8 seeds x 4 arms (main_rp_smollm3)

Integrity problems: none
Config keys that vary across runs: {'arm': 24, 'attempt_dir': 31, 'seed': 28}
tf/gen disagreements at the final eval, all runs: 369; outputs without an end token: 86

## Gate (exact match; atomic on the 27 composed primitives, and IID)

| Arm | atomic mean | atomic min seed | IID mean | IID min seed | atomic-only depth-1 gate failed on seeds |
|---|---|---|---|---|---|
| U | 100.00 | 100.00 | 99.71 | 97.67 | none |
| L | 100.00 | 100.00 | 100.00 | 100.00 | none |
| X | 100.00 | 100.00 | 99.75 | 98.67 | none |
| P | 100.00 | 100.00 | 99.88 | 99.33 | none |

Gate at 95% on arm means: PASS; on every single seed: PASS

## Per seed: IID, Pair and gap (exact match, %)

| Seed | U IID | U Pair | U gap | L IID | L Pair | L gap | X IID | X Pair | X gap | P IID | P Pair | P gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 100.0 | 98.0 | +2.0 | 100.0 | 98.0 | +2.0 | 100.0 | 96.0 | +4.0 | 99.7 | 63.7 | +36.0 |
| 1 | 100.0 | 99.3 | +0.7 | 100.0 | 87.0 | +13.0 | 99.7 | 90.3 | +9.3 | 100.0 | 100.0 | +0.0 |
| 2 | 97.7 | 93.7 | +4.0 | 100.0 | 92.3 | +7.7 | 100.0 | 97.7 | +2.3 | 100.0 | 81.0 | +19.0 |
| 3 | 100.0 | 100.0 | +0.0 | 100.0 | 94.3 | +5.7 | 100.0 | 80.3 | +19.7 | 100.0 | 99.7 | +0.3 |
| 4 | 100.0 | 96.0 | +4.0 | 100.0 | 61.0 | +39.0 | 98.7 | 95.7 | +3.0 | 99.3 | 73.7 | +25.7 |
| 5 | 100.0 | 100.0 | +0.0 | 100.0 | 100.0 | +0.0 | 100.0 | 98.7 | +1.3 | 100.0 | 96.0 | +4.0 |
| 6 | 100.0 | 100.0 | +0.0 | 100.0 | 97.7 | +2.3 | 100.0 | 95.3 | +4.7 | 100.0 | 72.3 | +27.7 |
| 7 | 100.0 | 100.0 | +0.0 | 100.0 | 99.0 | +1.0 | 99.7 | 99.0 | +0.7 | 100.0 | 88.3 | +11.7 |
| mean | 99.7 | 98.4 | +1.3 | 100.0 | 91.2 | +8.8 | 99.8 | 94.1 | +5.6 | 99.9 | 84.3 | +15.5 |

## Contrasts (percentage points; mean [95% t-interval over seeds], exact sign-flip p, seed signs)

| Contrast | exact program match | teacher-forced exact | execution match | program bootstrap 95% (exact) |
|---|---|---|---|---|
| closure (gap X - gap U) | +4.29 [-1.59, +10.17] p=0.094 (+6/-2/0:0) | +4.25 [-1.82, +10.32] p=0.109 (+6/-2/0:0) | +4.29 [-1.49, +10.07] p=0.086 (+6/-2/0:0) | [+3.16, +5.54] |
| wiring (gap X - gap L) | -3.21 [-15.29, +8.88] p=0.672 (+4/-4/0:0) | -3.33 [-15.74, +9.08] p=0.641 (+4/-4/0:0) | -3.17 [-15.02, +8.69] p=0.672 (+4/-4/0:0) | [-4.54, -1.96] |
| vocabulary (gap L - gap U) | +7.50 [-2.39, +17.39] p=0.031 (+6/-0/0:2) | +7.58 [-2.59, +17.76] p=0.031 (+6/-0/0:2) | +7.46 [-2.22, +17.14] p=0.016 (+7/-0/0:1) | [+6.29, +8.83] |
| brevity (gap P - gap U) | +14.21 [+3.48, +24.94] p=0.023 (+7/-1/0:0) | +14.00 [+3.19, +24.81] p=0.023 (+7/-1/0:0) | +14.17 [+3.44, +24.90] p=0.023 (+7/-1/0:0) | [+12.71, +15.75] |

Per-seed differences (exact): closure (gap X - gap U): [2.0, 8.667, -1.667, 19.667, -1.0, 1.333, 4.667, 0.667]; wiring (gap X - gap L): [2.0, -3.667, -5.333, 14.0, -36.0, 1.333, 2.333, -0.333]; vocabulary (gap L - gap U): [0.0, 12.333, 3.667, 5.667, 35.0, 0.0, 2.333, 1.0]; brevity (gap P - gap U): [34.0, -0.667, 15.0, 0.333, 21.667, 4.0, 27.667, 11.667]

## Per-model criteria (exact match)

- closure_at_least_10_and_ci_excludes_0: False
- pair_error_pct: {'U': 1.625, 'L': 8.833333333333329, 'X': 5.875, 'P': 15.666666666666657}
- relative_pair_error_reduction_X_to_U: 0.723404255319149
- relative_reduction_at_least_25pct: True
- wiring_ci_excludes_0: False
- wiring_share: -0.7475728155339806
- wiring_share_informative: False
- wiring_share_at_least_two_thirds: False
- null_shape_closure_under_5_and_ci_inside_pm10: False
- support_criteria_all_met_this_model: False

## All splits (exact match %, mean over seeds [min, max])

| Split | U | L | X | P |
|---|---|---|---|---|
| atomic | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| iid | 99.7 [97.7, 100.0] | 100.0 [100.0, 100.0] | 99.8 [98.7, 100.0] | 99.9 [99.3, 100.0] |
| pair | 98.4 [93.7, 100.0] | 91.2 [61.0, 100.0] | 94.1 [80.3, 99.0] | 84.3 [63.7, 100.0] |
| pair_d2 | 98.8 [94.0, 100.0] | 92.8 [70.0, 100.0] | 95.1 [78.0, 100.0] | 89.2 [69.3, 100.0] |
| atomic_only | 55.8 [31.7, 91.7] | 45.7 [35.0, 58.3] | 34.2 [26.1, 42.8] | 51.2 [18.9, 98.3] |
| depth | 56.9 [1.6, 99.2] | 49.1 [22.8, 65.0] | 27.5 [0.0, 50.8] | 70.0 [11.2, 97.2] |
| depth_pair | 53.6 [1.8, 97.2] | 42.5 [16.6, 59.8] | 22.4 [0.0, 38.6] | 57.2 [6.6, 85.4] |
| pair, held-out pair at step 1>2 | 98.7 [95.3, 100.0] | 92.3 [66.0, 100.0] | 94.8 [83.3, 99.3] | 86.2 [70.7, 100.0] |
| pair, held-out pair at step 2>3 | 98.1 [92.0, 100.0] | 90.0 [56.0, 100.0] | 93.4 [77.3, 98.7] | 82.5 [50.7, 100.0] |
| atomic_only depth 2 | 65.5 [44.4, 95.8] | 54.5 [44.4, 68.1] | 45.0 [37.5, 55.6] | 60.1 [25.0, 98.6] |
| atomic_only depth 3 | 49.4 [23.1, 88.9] | 39.8 [28.7, 56.5] | 27.1 [17.6, 34.3] | 45.3 [14.8, 98.1] |
| depth depth 4 | 72.6 [0.0, 100.0] | 80.2 [39.0, 100.0] | 67.8 [0.0, 98.0] | 89.0 [22.0, 100.0] |
| depth depth 5 | 70.5 [8.0, 100.0] | 62.2 [31.0, 83.0] | 39.9 [0.0, 75.0] | 77.0 [34.0, 99.0] |
| depth depth 6 | 61.8 [0.0, 100.0] | 54.5 [28.0, 83.0] | 18.2 [0.0, 50.0] | 67.2 [0.0, 99.0] |
| depth depth 7 | 47.4 [0.0, 99.0] | 31.0 [8.0, 66.0] | 9.5 [0.0, 30.0] | 63.9 [0.0, 95.0] |
| depth depth 8 | 32.0 [0.0, 97.0] | 17.4 [1.0, 50.0] | 2.0 [0.0, 8.0] | 53.0 [0.0, 95.0] |
| depth_pair depth 4 | 68.5 [0.0, 100.0] | 67.8 [34.0, 97.0] | 59.6 [0.0, 89.0] | 76.0 [16.0, 100.0] |
| depth_pair depth 5 | 68.4 [9.0, 100.0] | 57.4 [29.0, 81.0] | 32.9 [0.0, 60.0] | 65.8 [17.0, 95.0] |
| depth_pair depth 6 | 58.0 [0.0, 99.0] | 44.8 [17.0, 79.0] | 12.8 [0.0, 31.0] | 55.0 [0.0, 87.0] |
| depth_pair depth 7 | 42.9 [0.0, 95.0] | 26.1 [3.0, 61.0] | 5.5 [0.0, 15.0] | 49.0 [0.0, 84.0] |
| depth_pair depth 8 | 30.2 [0.0, 93.0] | 16.6 [0.0, 46.0] | 1.5 [0.0, 5.0] | 40.4 [0.0, 80.0] |

## Execution match % (mean over seeds)

| Split | U | L | X | P |
|---|---|---|---|---|
| atomic | 100.0 | 100.0 | 100.0 | 100.0 |
| iid | 99.7 | 100.0 | 99.8 | 99.9 |
| pair | 98.4 | 91.3 | 94.2 | 84.4 |
| pair_d2 | 98.8 | 92.8 | 95.1 | 89.2 |
| atomic_only | 56.4 | 46.7 | 35.4 | 52.1 |
| depth | 59.0 | 53.2 | 29.4 | 72.7 |
| depth_pair | 56.9 | 47.4 | 24.8 | 59.4 |

## First-error class of failed items, pooled over seeds

- iid U: 7/2400 failed; {'wrong_primitive': 7}
- iid X: 6/2400 failed; {'wrong_primitive': 5, 'wrong_return_field': 1}
- iid P: 3/2400 failed; {'wrong_primitive': 3}
- pair U: 39/2400 failed; {'wrong_primitive': 38, 'wrong_length': 1}; position {'at junction step': 37, 'after junction': 2}; trained successor of the previous primitive at the held-out junction: 24
- pair L: 212/2400 failed; {'wrong_primitive': 210, 'unparseable': 2}; position {'at junction step': 212}; trained successor of the previous primitive at the held-out junction: 153
- pair X: 141/2400 failed; {'wrong_primitive': 131, 'wrong_return_field': 6, 'wrong_prev_out_other': 3, 'wrong_prev_out_own': 1}; position {'at junction step': 132, 'after junction': 9}; trained successor of the previous primitive at the held-out junction: 76
- pair P: 376/2400 failed; {'wrong_primitive': 376}; position {'at junction step': 375, 'after junction': 1}; trained successor of the previous primitive at the held-out junction: 333
- pair_d2 U: 14/1200 failed; {'wrong_primitive': 14}; position {'at junction step': 14}; trained successor of the previous primitive at the held-out junction: 8
- pair_d2 L: 87/1200 failed; {'wrong_primitive': 87}; position {'at junction step': 87}; trained successor of the previous primitive at the held-out junction: 66
- pair_d2 X: 59/1200 failed; {'wrong_primitive': 58, 'wrong_return_field': 1}; position {'at junction step': 58, 'after junction': 1}; trained successor of the previous primitive at the held-out junction: 37
- pair_d2 P: 129/1200 failed; {'wrong_primitive': 129}; position {'at junction step': 129}; trained successor of the previous primitive at the held-out junction: 114
- atomic_only U: 636/1440 failed; {'wrong_primitive': 636}
- atomic_only L: 782/1440 failed; {'wrong_primitive': 755, 'wrong_in_field': 23, 'wrong_length': 4}
- atomic_only X: 947/1440 failed; {'wrong_primitive': 770, 'wrong_in_field': 88, 'wrong_prev_out_other': 39, 'wrong_prev_out_own': 22, 'wrong_return_field': 15, 'wrong_prev_out_trained_pred': 7, 'wrong_length': 6}
- atomic_only P: 703/1440 failed; {'wrong_primitive': 672, 'wrong_length': 31}
- depth U: 1726/4000 failed; {'wrong_length': 1054, 'wrong_primitive': 666, 'unparseable': 6}
- depth L: 2037/4000 failed; {'wrong_primitive': 1027, 'wrong_length': 954, 'unparseable': 48, 'wrong_order': 5, 'wrong_reference': 2, 'wrong_in_field': 1}
- depth X: 2901/4000 failed; {'wrong_length': 1398, 'wrong_primitive': 1089, 'wrong_prev_out_own': 292, 'wrong_prev_out_other': 95, 'wrong_in_field': 11, 'wrong_prev_out_trained_pred': 6, 'wrong_order': 5, 'wrong_return_field': 3, 'unparseable': 2}
- depth P: 1199/4000 failed; {'wrong_length': 673, 'wrong_primitive': 525, 'wrong_order': 1}
- depth_pair U: 1856/4000 failed; {'wrong_length': 1065, 'wrong_primitive': 782, 'unparseable': 8, 'wrong_order': 1}; position {'after junction': 1065, 'at junction step': 495, 'before junction': 296}; trained successor of the previous primitive at the held-out junction: 57
- depth_pair L: 2299/4000 failed; {'wrong_primitive': 1314, 'wrong_length': 923, 'unparseable': 53, 'wrong_order': 7, 'wrong_reference': 2}; position {'after junction': 1253, 'at junction step': 787, 'before junction': 259}; trained successor of the previous primitive at the held-out junction: 280
- depth_pair X: 3102/4000 failed; {'wrong_primitive': 1354, 'wrong_length': 1250, 'wrong_prev_out_own': 288, 'wrong_prev_out_other': 174, 'wrong_in_field': 16, 'wrong_prev_out_trained_pred': 11, 'wrong_return_field': 9}; position {'at junction step': 901, 'after junction': 1517, 'before junction': 684}; trained successor of the previous primitive at the held-out junction: 171
- depth_pair P: 1711/4000 failed; {'wrong_primitive': 1182, 'wrong_length': 525, 'wrong_order': 4}; position {'at junction step': 978, 'after junction': 561, 'before junction': 172}; trained successor of the previous primitive at the held-out junction: 626

## Exploratory: chains that revisit a primitive (A>B>A)

- iid.U: revisit: 94.7% of 133 items (12 chains); no_revisit: 100.0% of 2267 items (204 chains)
- iid.L: revisit: 100.0% of 133 items (12 chains); no_revisit: 100.0% of 2267 items (204 chains)
- iid.X: revisit: 97.0% of 133 items (12 chains); no_revisit: 99.9% of 2267 items (204 chains)
- iid.P: revisit: 100.0% of 133 items (12 chains); no_revisit: 99.9% of 2267 items (204 chains)
- pair.U: revisit: 97.3% of 74 items (74 chains); no_revisit: 98.4% of 2326 items (2326 chains)
- pair.L: revisit: 94.6% of 74 items (74 chains); no_revisit: 91.1% of 2326 items (2326 chains)
- pair.X: revisit: 87.8% of 74 items (74 chains); no_revisit: 94.3% of 2326 items (2326 chains)
- pair.P: revisit: 87.8% of 74 items (74 chains); no_revisit: 84.2% of 2326 items (2326 chains)

## Exact match by eval step (mean over seeds, %)

| Split.arm | 0 | 80 | 160 | 240 | 320 | 400 |
|---|---|---|---|---|---|---|
| atomic.U | 0.0 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0 |
| atomic.L | 0.0 | 99.7 | 100.0 | 100.0 | 100.0 | 100.0 |
| atomic.X | 0.0 | 99.6 | 100.0 | 100.0 | 100.0 | 100.0 |
| atomic.P | 0.0 | 97.6 | 100.0 | 100.0 | 100.0 | 100.0 |
| iid.U | 0.0 | 98.9 | 99.6 | 99.7 | 99.7 | 99.7 |
| iid.L | 0.0 | 99.2 | 100.0 | 100.0 | 100.0 | 100.0 |
| iid.X | 0.0 | 97.8 | 99.7 | 99.8 | 99.8 | 99.8 |
| iid.P | 0.0 | 98.3 | 99.8 | 99.9 | 99.9 | 99.9 |
| pair.U | 0.0 | 95.0 | 98.2 | 98.3 | 98.4 | 98.4 |
| pair.L | 0.0 | 87.4 | 90.8 | 91.0 | 91.2 | 91.2 |
| pair.X | 0.0 | 87.3 | 93.3 | 93.9 | 94.1 | 94.1 |
| pair.P | 0.0 | 76.5 | 82.7 | 84.0 | 84.2 | 84.3 |
| pair_d2.U | 0.0 | 96.4 | 98.4 | 98.8 | 98.7 | 98.8 |
| pair_d2.L | 0.0 | 88.8 | 92.3 | 92.7 | 92.8 | 92.8 |
| pair_d2.X | 0.0 | 90.9 | 93.3 | 94.8 | 94.8 | 95.1 |
| pair_d2.P | 0.0 | 81.3 | 86.9 | 88.6 | 89.1 | 89.2 |
| atomic_only.U | 0.0 | 47.0 | 54.2 | 55.2 | 55.6 | 55.8 |
| atomic_only.L | 0.0 | 39.4 | 44.9 | 45.5 | 45.7 | 45.7 |
| atomic_only.X | 0.0 | 24.9 | 31.9 | 33.8 | 34.7 | 34.2 |
| atomic_only.P | 0.0 | 41.2 | 49.6 | 50.4 | 50.8 | 51.2 |
| depth.U | 0.0 | 40.3 | 56.8 | 57.1 | 57.0 | 56.9 |
| depth.L | 0.0 | 38.2 | 49.5 | 49.1 | 48.9 | 49.1 |
| depth.X | 0.0 | 22.3 | 27.2 | 27.3 | 27.2 | 27.5 |
| depth.P | 0.0 | 56.7 | 71.7 | 69.7 | 70.0 | 70.0 |
| depth_pair.U | 0.0 | 37.4 | 53.5 | 53.6 | 53.8 | 53.6 |
| depth_pair.L | 0.0 | 32.1 | 42.3 | 42.1 | 42.4 | 42.5 |
| depth_pair.X | 0.0 | 18.0 | 22.2 | 22.3 | 22.4 | 22.4 |
| depth_pair.P | 0.0 | 42.6 | 56.9 | 56.6 | 57.1 | 57.2 |

Train loss, last epoch mean, by arm (mean over seeds): U 0.0000, L 0.0000, X 0.0000, P 0.0000

Not done: mixed logistic model with average marginal effects (statsmodels is not installed in .venv; nothing is installed while queues depend on package parity); continuous teacher-forced outcomes from eval .npz; probes/final.npz
