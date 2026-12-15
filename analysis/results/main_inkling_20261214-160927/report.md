# inkling-2-mini, k2, main batch: 8 seeds x 4 arms (main_inkling)

Integrity problems: ["config keys that differ beyond ['arm', 'attempt_dir', 'gpu_mem_cap_gb', 'seed']: ['tinker_info', 'tinker_run_id']"]
Config keys that vary across runs: {'tinker_info': 31, 'attempt_dir': 31, 'tinker_run_id': 31, 'arm': 24, 'seed': 28}
tf/gen disagreements at the final eval, all runs: 0; outputs without an end token: 1

## Gate (exact match; atomic on the 27 composed primitives, and IID)

| Arm | atomic mean | atomic min seed | IID mean | IID min seed | atomic-only depth-1 gate failed on seeds |
|---|---|---|---|---|---|
| U | 99.85 | 98.77 | 99.71 | 98.67 | none |
| L | 100.00 | 100.00 | 99.96 | 99.67 | none |
| X | 100.00 | 100.00 | 99.92 | 99.67 | none |
| P | 100.00 | 100.00 | 100.00 | 100.00 | none |

Gate at 95% on arm means: PASS; on every single seed: PASS

## Per seed: IID, Pair and gap (exact match, %)

| Seed | U IID | U Pair | U gap | L IID | L Pair | L gap | X IID | X Pair | X gap | P IID | P Pair | P gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 100.0 | 91.7 | +8.3 | 100.0 | 63.7 | +36.3 | 100.0 | 89.7 | +10.3 | 100.0 | 63.3 | +36.7 |
| 1 | 99.7 | 92.0 | +7.7 | 100.0 | 74.7 | +25.3 | 100.0 | 64.3 | +35.7 | 100.0 | 90.3 | +9.7 |
| 2 | 98.7 | 82.0 | +16.7 | 100.0 | 91.3 | +8.7 | 100.0 | 81.7 | +18.3 | 100.0 | 99.0 | +1.0 |
| 3 | 100.0 | 99.3 | +0.7 | 99.7 | 81.7 | +18.0 | 100.0 | 76.3 | +23.7 | 100.0 | 80.0 | +20.0 |
| 4 | 100.0 | 100.0 | +0.0 | 100.0 | 60.7 | +39.3 | 100.0 | 69.7 | +30.3 | 100.0 | 99.3 | +0.7 |
| 5 | 99.3 | 97.3 | +2.0 | 100.0 | 93.3 | +6.7 | 99.7 | 86.7 | +13.0 | 100.0 | 99.3 | +0.7 |
| 6 | 100.0 | 99.7 | +0.3 | 100.0 | 83.7 | +16.3 | 99.7 | 91.3 | +8.3 | 100.0 | 68.3 | +31.7 |
| 7 | 100.0 | 97.0 | +3.0 | 100.0 | 85.3 | +14.7 | 100.0 | 71.7 | +28.3 | 100.0 | 80.0 | +20.0 |
| mean | 99.7 | 94.9 | +4.8 | 100.0 | 79.3 | +20.7 | 99.9 | 78.9 | +21.0 | 100.0 | 85.0 | +15.0 |

## Contrasts (percentage points; mean [95% t-interval over seeds], exact sign-flip p, seed signs)

| Contrast | exact program match | teacher-forced exact | execution match | program bootstrap 95% (exact) |
|---|---|---|---|---|
| closure (gap X - gap U) | +16.17 [+6.30, +26.04] p=0.008 (+8/-0/0:0) | +16.17 [+6.30, +26.04] p=0.008 (+8/-0/0:0) | +15.96 [+6.31, +25.61] p=0.008 (+8/-0/0:0) | [+14.37, +17.92] |
| wiring (gap X - gap L) | +0.33 [-10.97, +11.64] p=0.961 (+5/-3/0:0) | +0.33 [-10.97, +11.64] p=0.961 (+5/-3/0:0) | +0.25 [-10.86, +11.36] p=1.000 (+5/-3/0:0) | [-1.71, +2.25] |
| vocabulary (gap L - gap U) | +15.83 [+3.94, +27.72] p=0.023 (+7/-1/0:0) | +15.83 [+3.94, +27.72] p=0.023 (+7/-1/0:0) | +15.71 [+3.98, +27.43] p=0.023 (+7/-1/0:0) | [+14.12, +17.50] |
| brevity (gap P - gap U) | +10.21 [-3.44, +23.86] p=0.094 (+6/-2/0:0) | +10.21 [-3.44, +23.86] p=0.094 (+6/-2/0:0) | +10.25 [-3.37, +23.87] p=0.086 (+6/-2/0:0) | [+8.67, +11.75] |

Per-seed differences (exact): closure (gap X - gap U): [2.0, 28.0, 1.667, 23.0, 30.333, 11.0, 8.0, 25.333]; wiring (gap X - gap L): [-26.0, 10.333, 9.667, 5.667, -9.0, 6.333, -8.0, 13.667]; vocabulary (gap L - gap U): [28.0, 17.667, -8.0, 17.333, 39.333, 4.667, 16.0, 11.667]; brevity (gap P - gap U): [28.333, 2.0, -15.667, 19.333, 0.667, -1.333, 31.333, 17.0]

## Per-model criteria (exact match)

- closure_at_least_10_and_ci_excludes_0: True
- pair_error_pct: {'U': 5.125, 'L': 20.70833333333333, 'X': 21.08333333333333, 'P': 15.041666666666671}
- relative_pair_error_reduction_X_to_U: 0.7569169960474308
- relative_reduction_at_least_25pct: True
- wiring_ci_excludes_0: False
- wiring_share: 0.020618556701031215
- wiring_share_informative: True
- wiring_share_at_least_two_thirds: False
- null_shape_closure_under_5_and_ci_inside_pm10: False
- support_criteria_all_met_this_model: False

## All splits (exact match %, mean over seeds [min, max])

| Split | U | L | X | P |
|---|---|---|---|---|
| atomic | 99.9 [98.9, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| iid | 99.7 [98.7, 100.0] | 100.0 [99.7, 100.0] | 99.9 [99.7, 100.0] | 100.0 [100.0, 100.0] |
| pair | 94.9 [82.0, 100.0] | 79.3 [60.7, 93.3] | 78.9 [64.3, 91.3] | 85.0 [63.3, 99.3] |
| pair_d2 | 95.9 [85.3, 100.0] | 82.8 [67.3, 93.3] | 82.1 [62.7, 94.7] | 85.0 [64.7, 100.0] |
| atomic_only | 35.6 [18.3, 40.0] | 34.2 [27.2, 38.3] | 29.6 [25.0, 35.6] | 38.0 [30.0, 51.1] |
| depth | 94.6 [75.0, 99.0] | 96.8 [94.0, 98.8] | 81.1 [61.4, 97.6] | 98.9 [94.2, 100.0] |
| depth_pair | 89.5 [65.2, 98.2] | 73.4 [57.4, 88.0] | 58.1 [36.0, 82.6] | 81.6 [59.2, 99.0] |
| pair, held-out pair at step 1>2 | 94.2 [82.7, 100.0] | 80.0 [61.3, 93.3] | 81.1 [66.7, 92.7] | 88.2 [72.0, 100.0] |
| pair, held-out pair at step 2>3 | 95.5 [81.3, 100.0] | 78.6 [60.0, 93.3] | 76.8 [62.0, 90.7] | 81.7 [54.7, 99.3] |
| atomic_only depth 2 | 44.8 [23.6, 50.0] | 44.8 [40.3, 48.6] | 38.0 [29.2, 44.4] | 47.0 [38.9, 55.6] |
| atomic_only depth 3 | 29.4 [14.8, 33.3] | 27.1 [18.5, 32.4] | 24.0 [18.5, 31.5] | 31.9 [21.3, 48.1] |
| depth depth 4 | 99.5 [98.0, 100.0] | 99.2 [95.0, 100.0] | 99.4 [96.0, 100.0] | 100.0 [100.0, 100.0] |
| depth depth 5 | 98.5 [93.0, 100.0] | 99.6 [98.0, 100.0] | 95.9 [88.0, 100.0] | 99.4 [98.0, 100.0] |
| depth depth 6 | 95.2 [76.0, 100.0] | 98.4 [96.0, 100.0] | 82.4 [57.0, 99.0] | 99.1 [97.0, 100.0] |
| depth depth 7 | 92.0 [62.0, 98.0] | 95.6 [91.0, 98.0] | 71.2 [36.0, 99.0] | 98.4 [92.0, 100.0] |
| depth depth 8 | 87.6 [44.0, 99.0] | 91.0 [84.0, 97.0] | 56.6 [22.0, 94.0] | 97.6 [83.0, 100.0] |
| depth_pair depth 4 | 94.6 [81.0, 100.0] | 76.6 [58.0, 93.0] | 76.1 [55.0, 93.0] | 82.4 [57.0, 99.0] |
| depth_pair depth 5 | 93.6 [79.0, 100.0] | 76.9 [62.0, 92.0] | 67.1 [48.0, 85.0] | 81.5 [63.0, 100.0] |
| depth_pair depth 6 | 90.2 [60.0, 100.0] | 75.9 [56.0, 89.0] | 60.5 [36.0, 85.0] | 82.6 [63.0, 99.0] |
| depth_pair depth 7 | 88.2 [57.0, 98.0] | 72.5 [53.0, 90.0] | 48.8 [19.0, 77.0] | 82.0 [58.0, 99.0] |
| depth_pair depth 8 | 80.8 [36.0, 97.0] | 65.0 [42.0, 88.0] | 38.1 [7.0, 77.0] | 79.6 [47.0, 98.0] |

## Execution match % (mean over seeds)

| Split | U | L | X | P |
|---|---|---|---|---|
| atomic | 99.9 | 100.0 | 100.0 | 100.0 |
| iid | 99.7 | 100.0 | 99.9 | 100.0 |
| pair | 94.9 | 79.5 | 79.2 | 85.0 |
| pair_d2 | 95.9 | 82.8 | 82.1 | 85.0 |
| atomic_only | 36.3 | 35.1 | 30.7 | 38.8 |
| depth | 95.0 | 97.0 | 81.7 | 99.2 |
| depth_pair | 90.1 | 74.4 | 59.0 | 82.2 |

## First-error class of failed items, pooled over seeds

- atomic U: 1/720 failed; {'wrong_primitive': 1}
- iid U: 7/2400 failed; {'wrong_primitive': 7}
- iid L: 1/2400 failed; {'wrong_primitive': 1}
- iid X: 2/2400 failed; {'wrong_primitive': 1, 'wrong_length': 1}
- pair U: 123/2400 failed; {'wrong_primitive': 122, 'wrong_order': 1}; position {'at junction step': 122, 'after junction': 1}; trained successor of the previous primitive at the held-out junction: 79
- pair L: 497/2400 failed; {'wrong_primitive': 493, 'wrong_length': 2, 'unparseable': 2}; position {'at junction step': 493, 'after junction': 3, 'before junction': 1}; trained successor of the previous primitive at the held-out junction: 388
- pair X: 506/2400 failed; {'wrong_primitive': 484, 'wrong_return_field': 14, 'unparseable': 3, 'wrong_prev_out_trained_pred': 2, 'wrong_prev_out_own': 1, 'wrong_prev_out_other': 1, 'wrong_in_field': 1}; position {'at junction step': 487, 'after junction': 18, 'before junction': 1}; trained successor of the previous primitive at the held-out junction: 356
- pair P: 361/2400 failed; {'wrong_primitive': 358, 'wrong_order': 2, 'unparseable': 1}; position {'at junction step': 361}; trained successor of the previous primitive at the held-out junction: 321
- pair_d2 U: 49/1200 failed; {'wrong_primitive': 46, 'wrong_length': 3}; position {'at junction step': 49}; trained successor of the previous primitive at the held-out junction: 31
- pair_d2 L: 206/1200 failed; {'wrong_primitive': 204, 'wrong_length': 2}; position {'at junction step': 206}; trained successor of the previous primitive at the held-out junction: 156
- pair_d2 X: 215/1200 failed; {'wrong_primitive': 209, 'wrong_return_field': 3, 'wrong_length': 2, 'unparseable': 1}; position {'at junction step': 212, 'after junction': 3}; trained successor of the previous primitive at the held-out junction: 152
- pair_d2 P: 180/1200 failed; {'wrong_primitive': 179, 'unparseable': 1}; position {'at junction step': 180}; trained successor of the previous primitive at the held-out junction: 156
- atomic_only U: 928/1440 failed; {'wrong_primitive': 916, 'wrong_length': 8, 'unparseable': 4}
- atomic_only L: 948/1440 failed; {'wrong_primitive': 936, 'unparseable': 9, 'wrong_length': 3}
- atomic_only X: 1014/1440 failed; {'wrong_primitive': 925, 'wrong_length': 31, 'wrong_prev_out_other': 26, 'wrong_prev_out_own': 14, 'unparseable': 10, 'wrong_prev_out_trained_pred': 8}
- atomic_only P: 893/1440 failed; {'wrong_primitive': 846, 'unparseable': 38, 'wrong_length': 7, 'wrong_order': 2}
- depth U: 217/4000 failed; {'wrong_length': 159, 'wrong_primitive': 58}
- depth L: 129/4000 failed; {'wrong_length': 67, 'wrong_primitive': 61, 'unparseable': 1}
- depth X: 756/4000 failed; {'wrong_prev_out_own': 378, 'wrong_prev_out_other': 122, 'wrong_length': 117, 'wrong_primitive': 99, 'wrong_prev_out_trained_pred': 31, 'wrong_return_field': 6, 'unparseable': 3}
- depth P: 44/4000 failed; {'wrong_length': 30, 'wrong_primitive': 14}
- depth_pair U: 420/4000 failed; {'wrong_primitive': 275, 'wrong_length': 143, 'unparseable': 1, 'wrong_order': 1}; position {'at junction step': 256, 'after junction': 150, 'before junction': 14}; trained successor of the previous primitive at the held-out junction: 103
- depth_pair L: 1065/4000 failed; {'wrong_primitive': 998, 'wrong_length': 59, 'wrong_own_out_field': 4, 'unparseable': 3, 'wrong_order': 1}; position {'at junction step': 990, 'after junction': 62, 'before junction': 13}; trained successor of the previous primitive at the held-out junction: 706
- depth_pair X: 1675/4000 failed; {'wrong_primitive': 984, 'wrong_prev_out_own': 316, 'wrong_prev_out_other': 187, 'wrong_length': 107, 'wrong_prev_out_trained_pred': 49, 'wrong_return_field': 25, 'wrong_in_field': 3, 'wrong_order': 2, 'unparseable': 2}; position {'at junction step': 1078, 'after junction': 504, 'before junction': 93}; trained successor of the previous primitive at the held-out junction: 591
- depth_pair P: 735/4000 failed; {'wrong_primitive': 709, 'wrong_length': 17, 'unparseable': 6, 'wrong_order': 3}; position {'at junction step': 708, 'before junction': 5, 'after junction': 22}; trained successor of the previous primitive at the held-out junction: 586

## Exploratory: chains that revisit a primitive (A>B>A)

- iid.U: revisit: 94.7% of 133 items (12 chains); no_revisit: 100.0% of 2267 items (204 chains)
- iid.L: revisit: 100.0% of 133 items (12 chains); no_revisit: 100.0% of 2267 items (204 chains)
- iid.X: revisit: 100.0% of 133 items (12 chains); no_revisit: 99.9% of 2267 items (204 chains)
- iid.P: revisit: 100.0% of 133 items (12 chains); no_revisit: 100.0% of 2267 items (204 chains)
- pair.U: revisit: 90.5% of 74 items (74 chains); no_revisit: 95.0% of 2326 items (2326 chains)
- pair.L: revisit: 82.4% of 74 items (74 chains); no_revisit: 79.2% of 2326 items (2326 chains)
- pair.X: revisit: 71.6% of 74 items (74 chains); no_revisit: 79.1% of 2326 items (2326 chains)
- pair.P: revisit: 83.8% of 74 items (74 chains); no_revisit: 85.0% of 2326 items (2326 chains)

## Exact match by eval step (mean over seeds, %)

| Split.arm | 0 | 160 | 320 | 480 | 640 | 800 |
|---|---|---|---|---|---|---|
| atomic.U | 0.0 | 99.9 | 100.0 | 100.0 | 100.0 | 99.9 |
| atomic.L | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| atomic.X | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| atomic.P | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| iid.U | 0.0 | 99.6 | 99.7 | 99.8 | 99.8 | 99.7 |
| iid.L | 0.0 | 99.6 | 99.9 | 99.9 | 99.7 | 100.0 |
| iid.X | 0.0 | 99.5 | 99.7 | 99.8 | 99.9 | 99.9 |
| iid.P | 0.0 | 99.8 | 100.0 | 100.0 | 100.0 | 100.0 |
| pair.U | 0.0 | 93.6 | 94.2 | 95.0 | 95.0 | 94.9 |
| pair.L | 0.0 | 77.4 | 78.5 | 78.4 | 79.2 | 79.3 |
| pair.X | 0.0 | 76.1 | 77.7 | 78.6 | 78.2 | 78.9 |
| pair.P | 0.0 | 82.9 | 84.7 | 84.6 | 84.2 | 85.0 |
| pair_d2.U | 0.0 | 95.1 | 95.9 | 96.1 | 95.8 | 95.9 |
| pair_d2.L | 0.0 | 81.6 | 82.6 | 82.9 | 82.1 | 82.8 |
| pair_d2.X | 0.0 | 79.9 | 80.8 | 82.5 | 81.0 | 82.1 |
| pair_d2.P | 0.0 | 83.7 | 84.2 | 84.8 | 84.2 | 85.0 |
| atomic_only.U | 0.0 | 35.5 | 35.6 | 36.0 | 35.8 | 35.6 |
| atomic_only.L | 0.0 | 31.8 | 32.5 | 33.3 | 33.3 | 34.2 |
| atomic_only.X | 0.0 | 26.1 | 27.2 | 28.8 | 29.7 | 29.6 |
| atomic_only.P | 0.0 | 36.0 | 38.1 | 38.3 | 37.6 | 38.0 |
| depth.U | 0.0 | 94.2 | 94.2 | 94.7 | 94.8 | 94.6 |
| depth.L | 0.0 | 95.5 | 96.3 | 96.5 | 96.7 | 96.8 |
| depth.X | 0.0 | 77.8 | 79.9 | 80.9 | 81.0 | 81.1 |
| depth.P | 0.0 | 97.7 | 98.9 | 99.0 | 98.9 | 98.9 |
| depth_pair.U | 0.0 | 88.3 | 89.2 | 89.8 | 89.8 | 89.5 |
| depth_pair.L | 0.0 | 71.5 | 73.1 | 72.4 | 73.4 | 73.4 |
| depth_pair.X | 0.0 | 54.5 | 56.9 | 57.4 | 58.3 | 58.1 |
| depth_pair.P | 0.0 | 79.1 | 81.0 | 81.4 | 81.2 | 81.6 |

Train loss, last epoch mean, by arm (mean over seeds): U 0.0000, L 0.0000, X 0.0000, P 0.0000

Not done: mixed logistic model with average marginal effects (statsmodels is not installed in .venv; nothing is installed while queues depend on package parity); continuous teacher-forced outcomes from eval .npz; probes/final.npz
