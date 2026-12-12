# scratch, k2, main batch: 20 seeds x 4 arms (main_rp_scratch)

Integrity problems: none
Config keys that vary across runs: {'attempt_dir': 79, 'arm': 60, 'seed': 76}
tf/gen disagreements at the final eval, all runs: 0; outputs without an end token: 0

## Gate (exact match; atomic on the 27 composed primitives, and IID)

| Arm | atomic mean | atomic min seed | IID mean | IID min seed | atomic-only depth-1 gate failed on seeds |
|---|---|---|---|---|---|
| U | 99.88 | 98.77 | 99.82 | 98.00 | none |
| L | 99.88 | 98.77 | 99.65 | 97.33 | none |
| X | 99.81 | 98.77 | 99.63 | 97.33 | none |
| P | 99.69 | 98.77 | 98.83 | 92.33 | none |

Gate at 95% on arm means: PASS; on every single seed: FAIL

## Per seed: IID, Pair and gap (exact match, %)

| Seed | U IID | U Pair | U gap | L IID | L Pair | L gap | X IID | X Pair | X gap | P IID | P Pair | P gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 99.7 | 97.0 | +2.7 | 99.7 | 95.3 | +4.3 | 99.7 | 94.0 | +5.7 | 100.0 | 87.7 | +12.3 |
| 1 | 100.0 | 98.3 | +1.7 | 100.0 | 96.3 | +3.7 | 100.0 | 100.0 | +0.0 | 99.7 | 83.0 | +16.7 |
| 2 | 99.3 | 98.7 | +0.7 | 100.0 | 98.3 | +1.7 | 100.0 | 97.3 | +2.7 | 94.0 | 73.3 | +20.7 |
| 3 | 100.0 | 98.3 | +1.7 | 99.3 | 91.0 | +8.3 | 100.0 | 97.7 | +2.3 | 100.0 | 84.0 | +16.0 |
| 4 | 100.0 | 97.7 | +2.3 | 100.0 | 94.7 | +5.3 | 98.7 | 96.7 | +2.0 | 100.0 | 83.0 | +17.0 |
| 5 | 100.0 | 98.3 | +1.7 | 97.3 | 92.7 | +4.7 | 100.0 | 99.0 | +1.0 | 100.0 | 85.7 | +14.3 |
| 6 | 100.0 | 95.3 | +4.7 | 100.0 | 92.3 | +7.7 | 99.7 | 93.0 | +6.7 | 99.3 | 76.0 | +23.3 |
| 7 | 100.0 | 98.7 | +1.3 | 100.0 | 99.7 | +0.3 | 100.0 | 93.7 | +6.3 | 100.0 | 96.7 | +3.3 |
| 8 | 98.0 | 99.0 | -1.0 | 98.7 | 99.0 | -0.3 | 97.3 | 99.0 | -1.7 | 98.7 | 62.0 | +36.7 |
| 9 | 99.7 | 99.7 | +0.0 | 100.0 | 97.7 | +2.3 | 100.0 | 100.0 | +0.0 | 92.3 | 48.7 | +43.7 |
| 10 | 100.0 | 100.0 | +0.0 | 100.0 | 96.3 | +3.7 | 100.0 | 99.0 | +1.0 | 100.0 | 93.0 | +7.0 |
| 11 | 100.0 | 99.7 | +0.3 | 100.0 | 97.7 | +2.3 | 100.0 | 99.7 | +0.3 | 99.3 | 66.3 | +33.0 |
| 12 | 100.0 | 99.7 | +0.3 | 100.0 | 94.3 | +5.7 | 100.0 | 100.0 | +0.0 | 100.0 | 89.7 | +10.3 |
| 13 | 100.0 | 99.7 | +0.3 | 100.0 | 98.7 | +1.3 | 100.0 | 99.3 | +0.7 | 100.0 | 88.0 | +12.0 |
| 14 | 100.0 | 99.7 | +0.3 | 100.0 | 94.3 | +5.7 | 100.0 | 98.7 | +1.3 | 100.0 | 89.0 | +11.0 |
| 15 | 99.7 | 98.0 | +1.7 | 98.0 | 95.7 | +2.3 | 97.3 | 98.0 | -0.7 | 97.0 | 77.7 | +19.3 |
| 16 | 100.0 | 95.3 | +4.7 | 100.0 | 98.0 | +2.0 | 100.0 | 99.0 | +1.0 | 99.7 | 76.7 | +23.0 |
| 17 | 100.0 | 100.0 | +0.0 | 100.0 | 98.3 | +1.7 | 100.0 | 99.7 | +0.3 | 96.7 | 57.0 | +39.7 |
| 18 | 100.0 | 99.0 | +1.0 | 100.0 | 99.7 | +0.3 | 100.0 | 99.3 | +0.7 | 100.0 | 75.0 | +25.0 |
| 19 | 100.0 | 98.0 | +2.0 | 100.0 | 99.7 | +0.3 | 100.0 | 98.3 | +1.7 | 100.0 | 89.3 | +10.7 |
| mean | 99.8 | 98.5 | +1.3 | 99.7 | 96.5 | +3.2 | 99.6 | 98.1 | +1.6 | 98.8 | 79.1 | +19.8 |

## Contrasts (percentage points; mean [95% t-interval over seeds], exact sign-flip p, seed signs)

| Contrast | exact program match | teacher-forced exact | execution match | program bootstrap 95% (exact) |
|---|---|---|---|---|
| closure (gap X - gap U) | +0.25 [-0.63, +1.13] p=0.592 (+9/-9/0:2) | +0.25 [-0.63, +1.13] p=0.592 (+9/-9/0:2) | +0.23 [-0.63, +1.10] p=0.611 (+9/-9/0:2) | [-0.19, +0.70] |
| wiring (gap X - gap L) | -1.60 [-2.90, -0.30] p=0.021 (+5/-15/0:0) | -1.60 [-2.90, -0.30] p=0.021 (+5/-15/0:0) | -1.63 [-2.92, -0.34] p=0.018 (+5/-15/0:0) | [-2.15, -1.07] |
| vocabulary (gap L - gap U) | +1.85 [+0.74, +2.96] p=0.003 (+16/-4/0:0) | +1.85 [+0.74, +2.96] p=0.003 (+16/-4/0:0) | +1.87 [+0.75, +2.98] p=0.003 (+16/-4/0:0) | [+1.32, +2.40] |
| brevity (gap P - gap U) | +18.43 [+13.04, +23.82] p=0.000 (+20/-0/0:0) | +18.43 [+13.04, +23.82] p=0.000 (+20/-0/0:0) | +18.27 [+12.96, +23.57] p=0.000 (+20/-0/0:0) | [+17.19, +19.60] |

Per-seed differences (exact): closure (gap X - gap U): [3.0, -1.667, 2.0, 0.667, -0.333, -0.667, 2.0, 5.0, -0.667, 0.0, 1.0, 0.0, -0.333, 0.333, 1.0, -2.333, -3.667, 0.333, -0.333, -0.333]; wiring (gap X - gap L): [1.333, -3.667, 1.0, -6.0, -3.333, -3.667, -1.0, 6.0, -1.333, -2.333, -2.667, -2.0, -5.667, -0.667, -4.333, -3.0, -1.0, -1.333, 0.333, 1.333]; vocabulary (gap L - gap U): [1.667, 2.0, 1.0, 6.667, 3.0, 3.0, 3.0, -1.0, 0.667, 2.333, 3.667, 2.0, 5.333, 1.0, 5.333, 0.667, -2.667, 1.667, -0.667, -1.667]; brevity (gap P - gap U): [9.667, 15.0, 20.0, 14.333, 14.667, 12.667, 18.667, 2.0, 37.667, 43.667, 7.0, 32.667, 10.0, 11.667, 10.667, 17.667, 18.333, 39.667, 24.0, 8.667]

## Per-model criteria (exact match)

- closure_at_least_10_and_ci_excludes_0: False
- pair_error_pct: {'U': 1.5, 'L': 3.5166666666666657, 'X': 1.9333333333333371, 'P': 20.916666666666657}
- relative_pair_error_reduction_X_to_U: 0.2241379310344843
- relative_reduction_at_least_25pct: False
- wiring_ci_excludes_0: True
- wiring_share: -6.399999999999954
- wiring_share_informative: False
- wiring_share_at_least_two_thirds: False
- null_shape_closure_under_5_and_ci_inside_pm10: True
- support_criteria_all_met_this_model: False

## All splits (exact match %, mean over seeds [min, max])

| Split | U | L | X | P |
|---|---|---|---|---|
| atomic | 99.9 [98.9, 100.0] | 99.9 [98.9, 100.0] | 99.8 [98.9, 100.0] | 99.7 [98.9, 100.0] |
| iid | 99.8 [98.0, 100.0] | 99.6 [97.3, 100.0] | 99.6 [97.3, 100.0] | 98.8 [92.3, 100.0] |
| pair | 98.5 [95.3, 100.0] | 96.5 [91.0, 99.7] | 98.1 [93.0, 100.0] | 79.1 [48.7, 96.7] |
| pair_d2 | 98.6 [92.7, 100.0] | 95.5 [88.0, 100.0] | 98.4 [91.3, 100.0] | 71.2 [32.0, 96.0] |
| atomic_only | 38.0 [27.2, 61.1] | 35.6 [16.7, 46.7] | 36.4 [19.4, 46.1] | 21.3 [10.0, 40.0] |
| depth | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 2.0 [0.0, 8.0] |
| depth_pair | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1.0 [0.0, 4.6] |
| pair, held-out pair at step 1>2 | 99.3 [97.3, 100.0] | 97.2 [92.7, 100.0] | 98.6 [94.0, 100.0] | 85.5 [67.3, 99.3] |
| pair, held-out pair at step 2>3 | 97.7 [91.3, 100.0] | 95.7 [89.3, 100.0] | 97.5 [92.0, 100.0] | 72.6 [30.0, 94.0] |
| atomic_only depth 2 | 49.2 [33.3, 68.1] | 49.0 [30.6, 62.5] | 49.6 [30.6, 61.1] | 23.2 [5.6, 48.6] |
| atomic_only depth 3 | 30.6 [19.4, 56.5] | 26.7 [7.4, 40.7] | 27.6 [12.0, 39.8] | 20.0 [8.3, 37.0] |
| depth depth 4 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 9.3 [0.0, 38.0] |
| depth depth 5 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.3 [0.0, 3.0] |
| depth depth 6 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.1 [0.0, 1.0] |
| depth depth 7 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| depth depth 8 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| depth_pair depth 4 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 5.0 [0.0, 22.0] |
| depth_pair depth 5 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.1 [0.0, 1.0] |
| depth_pair depth 6 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| depth_pair depth 7 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| depth_pair depth 8 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |

## Execution match % (mean over seeds)

| Split | U | L | X | P |
|---|---|---|---|---|
| atomic | 99.9 | 99.9 | 99.8 | 99.7 |
| iid | 99.8 | 99.6 | 99.6 | 98.8 |
| pair | 98.5 | 96.5 | 98.1 | 79.3 |
| pair_d2 | 98.6 | 95.5 | 98.4 | 71.4 |
| atomic_only | 38.6 | 36.2 | 37.1 | 22.1 |
| depth | 1.9 | 1.8 | 1.9 | 4.1 |
| depth_pair | 1.6 | 1.6 | 1.6 | 2.7 |

## First-error class of failed items, pooled over seeds

- atomic U: 2/1800 failed; {'wrong_primitive': 2}
- atomic L: 2/1800 failed; {'wrong_primitive': 2}
- atomic X: 3/1800 failed; {'wrong_primitive': 3}
- atomic P: 5/1800 failed; {'wrong_primitive': 5}
- iid U: 11/6000 failed; {'wrong_primitive': 11}
- iid L: 21/6000 failed; {'wrong_primitive': 19, 'wrong_length': 2}
- iid X: 22/6000 failed; {'wrong_primitive': 22}
- iid P: 70/6000 failed; {'wrong_primitive': 62, 'wrong_length': 4, 'wrong_order': 4}
- pair U: 90/6000 failed; {'wrong_primitive': 90}; position {'before junction': 15, 'at junction step': 75}; trained successor of the previous primitive at the held-out junction: 52
- pair L: 211/6000 failed; {'wrong_primitive': 206, 'wrong_length': 4, 'wrong_order': 1}; position {'at junction step': 199, 'before junction': 9, 'after junction': 3}; trained successor of the previous primitive at the held-out junction: 152
- pair X: 116/6000 failed; {'wrong_primitive': 114, 'wrong_length': 2}; position {'before junction': 13, 'at junction step': 103}; trained successor of the previous primitive at the held-out junction: 69
- pair P: 1255/6000 failed; {'wrong_primitive': 1237, 'wrong_order': 18}; position {'at junction step': 1212, 'before junction': 42, 'after junction': 1}; trained successor of the previous primitive at the held-out junction: 1006
- pair_d2 U: 42/3000 failed; {'wrong_primitive': 42}; position {'at junction step': 42}; trained successor of the previous primitive at the held-out junction: 30
- pair_d2 L: 136/3000 failed; {'wrong_primitive': 136}; position {'at junction step': 136}; trained successor of the previous primitive at the held-out junction: 121
- pair_d2 X: 48/3000 failed; {'wrong_primitive': 48}; position {'at junction step': 48}; trained successor of the previous primitive at the held-out junction: 38
- pair_d2 P: 863/3000 failed; {'wrong_primitive': 862, 'wrong_length': 1}; position {'at junction step': 859, 'before junction': 3, 'after junction': 1}; trained successor of the previous primitive at the held-out junction: 757
- atomic_only U: 2231/3600 failed; {'wrong_primitive': 2220, 'wrong_order': 9, 'wrong_length': 2}
- atomic_only L: 2318/3600 failed; {'wrong_primitive': 2306, 'wrong_length': 7, 'wrong_order': 5}
- atomic_only X: 2289/3600 failed; {'wrong_primitive': 2237, 'unparseable': 51, 'wrong_length': 1}
- atomic_only P: 2833/3600 failed; {'wrong_primitive': 2598, 'wrong_length': 229, 'unparseable': 4, 'wrong_order': 2}
- depth U: 10000/10000 failed; {'wrong_primitive': 9524, 'unparseable': 330, 'wrong_length': 146}
- depth L: 10000/10000 failed; {'wrong_primitive': 9133, 'unparseable': 640, 'wrong_length': 227}
- depth X: 10000/10000 failed; {'wrong_primitive': 8638, 'unparseable': 1231, 'wrong_length': 126, 'wrong_reference': 3, 'wrong_order': 2}
- depth P: 9804/10000 failed; {'wrong_primitive': 7879, 'wrong_length': 1791, 'unparseable': 123, 'wrong_order': 11}
- depth_pair U: 10000/10000 failed; {'wrong_primitive': 9588, 'unparseable': 303, 'wrong_length': 109}; position {'at junction step': 2144, 'before junction': 7468, 'after junction': 388}; trained successor of the previous primitive at the held-out junction: 234
- depth_pair L: 10000/10000 failed; {'wrong_primitive': 9202, 'unparseable': 644, 'wrong_length': 154}; position {'at junction step': 2114, 'before junction': 7450, 'after junction': 436}; trained successor of the previous primitive at the held-out junction: 267
- depth_pair X: 10000/10000 failed; {'wrong_primitive': 8697, 'unparseable': 1219, 'wrong_length': 81, 'wrong_reference': 2, 'wrong_order': 1}; position {'at junction step': 2223, 'before junction': 7104, 'after junction': 673}; trained successor of the previous primitive at the held-out junction: 274
- depth_pair P: 9899/10000 failed; {'wrong_primitive': 8859, 'wrong_length': 898, 'unparseable': 132, 'wrong_order': 10}; position {'at junction step': 3280, 'before junction': 6325, 'after junction': 294}; trained successor of the previous primitive at the held-out junction: 1126

## Exploratory: chains that revisit a primitive (A>B>A)

- iid.U: revisit: 100.0% of 255 items (23 chains); no_revisit: 99.8% of 5745 items (517 chains)
- iid.L: revisit: 100.0% of 255 items (23 chains); no_revisit: 99.6% of 5745 items (517 chains)
- iid.X: revisit: 100.0% of 255 items (23 chains); no_revisit: 99.6% of 5745 items (517 chains)
- iid.P: revisit: 100.0% of 255 items (23 chains); no_revisit: 98.8% of 5745 items (517 chains)
- pair.U: revisit: 97.9% of 188 items (188 chains); no_revisit: 98.5% of 5812 items (5812 chains)
- pair.L: revisit: 96.3% of 188 items (188 chains); no_revisit: 96.5% of 5812 items (5812 chains)
- pair.X: revisit: 96.8% of 188 items (188 chains); no_revisit: 98.1% of 5812 items (5812 chains)
- pair.P: revisit: 77.1% of 188 items (188 chains); no_revisit: 79.1% of 5812 items (5812 chains)

## Exact match by eval step (mean over seeds, %)

| Split.arm | 0 | 480 | 960 | 1440 | 1920 | 2400 |
|---|---|---|---|---|---|---|
| atomic.U | 0.0 | 99.6 | 99.7 | 99.8 | 99.8 | 99.9 |
| atomic.L | 0.0 | 99.6 | 99.8 | 99.9 | 99.9 | 99.9 |
| atomic.X | 0.0 | 99.5 | 99.7 | 99.8 | 99.8 | 99.8 |
| atomic.P | 0.0 | 98.7 | 99.7 | 99.7 | 99.7 | 99.7 |
| iid.U | 0.0 | 99.6 | 99.8 | 99.8 | 99.8 | 99.8 |
| iid.L | 0.0 | 99.3 | 99.6 | 99.6 | 99.6 | 99.6 |
| iid.X | 0.0 | 99.4 | 99.6 | 99.6 | 99.6 | 99.6 |
| iid.P | 0.0 | 93.4 | 98.4 | 98.8 | 98.8 | 98.8 |
| pair.U | 0.0 | 96.2 | 98.0 | 98.3 | 98.4 | 98.5 |
| pair.L | 0.0 | 90.9 | 95.1 | 96.0 | 96.4 | 96.5 |
| pair.X | 0.0 | 95.4 | 97.5 | 97.8 | 98.0 | 98.1 |
| pair.P | 0.0 | 64.0 | 76.2 | 78.2 | 78.9 | 79.1 |
| pair_d2.U | 0.0 | 94.9 | 98.1 | 98.4 | 98.5 | 98.6 |
| pair_d2.L | 0.0 | 87.1 | 93.7 | 94.9 | 95.4 | 95.5 |
| pair_d2.X | 0.0 | 94.0 | 97.8 | 98.3 | 98.3 | 98.4 |
| pair_d2.P | 0.0 | 60.0 | 68.3 | 70.2 | 71.2 | 71.2 |
| atomic_only.U | 0.0 | 35.9 | 37.1 | 37.7 | 37.8 | 38.0 |
| atomic_only.L | 0.0 | 32.1 | 34.7 | 35.3 | 35.5 | 35.6 |
| atomic_only.X | 0.0 | 32.2 | 34.8 | 35.7 | 36.3 | 36.4 |
| atomic_only.P | 0.0 | 18.1 | 20.7 | 21.1 | 21.2 | 21.3 |
| depth.U | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| depth.L | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| depth.X | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| depth.P | 0.0 | 2.0 | 1.7 | 1.9 | 1.9 | 2.0 |
| depth_pair.U | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| depth_pair.L | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| depth_pair.X | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| depth_pair.P | 0.0 | 0.7 | 0.8 | 0.9 | 1.0 | 1.0 |

Train loss, last epoch mean, by arm (mean over seeds): U 0.0002, L 0.0003, X 0.0003, P 0.0002

Not done: mixed logistic model with average marginal effects (statsmodels is not installed in .venv; nothing is installed while queues depend on package parity); continuous teacher-forced outcomes from eval .npz; probes/final.npz
