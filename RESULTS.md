# Results and corrections

**15 December 2026 · Four pretrained families and one control · 208 completed runs · Coverage k2**

[Research note](README.md) · [Pre-specified rule](docs/PLAN.md?plain=1#L231-L267) · [Offline check](docs/REPRODUCING.md) · [Report at unblinding](analysis/results/decision_20261212/REPORT.md) · [Inkling comparisons](#inkling-2-mini)

**Inconclusive.** No pretrained family met all the support criteria. Qwen and Gemma met the null criteria.
SmolLM3's interval extended to +10.172 points. Inkling's closure was +16.167 points, with an
estimated wiring share of only 2.1%. The decision is the same under either reading of the gate.

Batch A comprised the first 176 runs, including scratch. [Inkling](#inkling-2-mini) added 32 under a
[separate reporting plan](docs/INKLING.md). The original decision, probe write-up, comparison scripts and
dated results remain available as historical records.

## Primary estimates

An arm's gap is IID exact match minus Pair exact match, in percentage points. Each family has 300 prompts per
split, arm and world. A world is an independently generated copy of the task and the unit of replication ([research
note §2](README.md#2-design)). The contrasts subtract gaps **within** the same world. Each row below is a mean
across worlds.

| Family | Worlds | U · uniform | L · local | X · crossing | P · pipe |
|:---|---:|---:|---:|---:|---:|
| Qwen | 8 | 0.333 | 18.250 | 1.875 | 6.125 |
| Gemma | 8 | 3.250 | 10.000 | 7.375 | 3.958 |
| SmolLM3 | 8 | 1.333 | 8.833 | 5.625 | 15.542 |
| Inkling | 8 | 4.833 | 20.667 | 21.000 | 15.042 |
| Scratch | 20 | 1.317 | 3.167 | 1.567 | 19.750 |

The last column in the next table counts positive, negative and exactly tied worlds from integer success
counts. The 95% intervals use the paired world sample standard deviation and the t quantile with 7 or 19
degrees of freedom. The two-sided sign-flip test includes ties in the tails. Values are rounded for display.
The tests and intervals use the unrounded differences.

| Contrast | Family | Mean [95% interval] | Exact p | + / − / tie |
|:---|:---|---:|---:|---:|
| **Closure · X − U** | Qwen | +1.542 [−1.419, +4.502] | .2891 | 6 / 2 / 0 |
| | Gemma | +4.125 [−1.422, +9.672] | .0625 | 5 / 1 / 2 |
| | SmolLM3 | +4.292 [−1.589, +10.172] | .0938 | 6 / 2 / 0 |
| | Inkling | +16.167 [+6.296, +26.037] | .0078 | 8 / 0 / 0 |
| | Scratch | +0.250 [−0.625, +1.125] | .5919 | 9 / 9 / 2 |
| Wiring · X − L | Qwen | −16.375 [−28.140, −4.610] | .0078 | 0 / 8 / 0 |
| | Gemma | −2.625 [−11.144, +5.894] | .6094 | 4 / 4 / 0 |
| | SmolLM3 | −3.208 [−15.294, +8.877] | .6719 | 4 / 4 / 0 |
| | Inkling | +0.333 [−10.969, +11.635] | .9609 | 5 / 3 / 0 |
| | Scratch | −1.600 [−2.897, −0.303] | .0205 | 5 / 15 / 0 |
| Vocabulary · L − U | Qwen | +17.917 [+5.159, +30.675] | .0078 | 8 / 0 / 0 |
| | Gemma | +6.750 [−3.091, +16.591] | .1875 | 5 / 3 / 0 |
| | SmolLM3 | +7.500 [−2.387, +17.387] | .0313 | 6 / 0 / 2 |
| | Inkling | +15.833 [+3.943, +27.724] | .0234 | 7 / 1 / 0 |
| | Scratch | +1.850 [+0.742, +2.958] | .0027 | 16 / 4 / 0 |
| Brevity · P − U | Qwen | +5.792 [+1.276, +10.307] | .0313 | 7 / 1 / 0 |
| | Gemma | +0.708 [−6.130, +7.546] | .7344 | 4 / 4 / 0 |
| | SmolLM3 | +14.208 [+3.476, +24.940] | .0234 | 7 / 1 / 0 |
| | Inkling | +10.208 [−3.439, +23.856] | .0938 | 6 / 2 / 0 |
| | Scratch | +18.433 [+13.043, +23.824] | .000002 | 20 / 0 / 0 |

**Interpretation.** U had the smallest mean gap in every family. In Batch A, L's gap exceeded X's on
average. The wiring intervals lay below zero for Qwen and scratch. The
[original decision](analysis/results/decision_20261212/decision.json) assigned no vocabulary label because
none of those families cleared the closure threshold. Inkling did. Its wiring share, 0.333 / 16.167, is below
one-third, which places it in [PLAN's vocabulary-load category](docs/PLAN.md?plain=1#L242-L251). That label
is a ratio of two point estimates, and the wiring interval runs from −10.97 to +11.64 points. L also changes
more than the field's position: the text before the next name and the return syntax differ too.

**Sensitivity.** The teacher-forced and execution-match estimates were within 0.21 points of the primary
contrasts in all five families. In Inkling, execution match gave +15.958 for closure and +0.250 for wiring.
The [per-world log-odds analysis](analysis/results/decision_20261212/logit_check.txt) preserves 14 of 16 Batch A signs.
The two reversals are Gemma P − U and scratch X − U. Neither check rules out ceiling effects: Qwen U and P
each scored 2,400/2,400 on IID.

**Post hoc pooling within Batch A.** Here the three pretrained effects are averaged within each of the eight
shared worlds before computing uncertainty. Closure is +3.319 [+0.797, +5.842] points and P − U is +6.903 [+1.375, +12.431]. These estimates
describe the selected families. They do not replace the rule requiring three qualifying models.

## Name errors under a correct prefix

The model is given the correct program up to each operation name. A name counts as wrong if greedy decoding
misses at least one of its subtokens. Each world and arm has 300 held-out junctions on Pair and 600 trained
junctions on IID, and the name error gap is 100 times the difference between the two error rates. The
whole-program measure uses free generation instead. The two overlap, because a generated program matches the
correct one up to its first mistake.

| Family | P − U whole-program gap | P − U name error gap |
|:---|---:|---:|
| Qwen | +5.792 | +5.833 |
| Gemma | +0.708 | +0.521 |
| SmolLM3 | +14.208 | +13.958 |
| Inkling | +10.208 | +10.104 |
| Scratch | +18.433 | +18.700 |

Across Qwen, Gemma and SmolLM3, the post hoc name estimate is +6.771 [+1.276, +12.266] points, paired by
world. [Per-world counts](analysis/review/name_counts.csv) ·
[Independent summary](analysis/results/independent_audit_20261212/architecture/summary.csv).

## Field errors

*Exploratory.* This section uses all 72 two- and three-call programs per world in which an atomic-only
operation comes first. Accuracy is whole-program exact match. The last column gives the X failures whose first
error, as classified by the scorer, is a field or reference error, out of all X failures.

| Family | U | L | X | P | X field-first / failed |
|:---|---:|---:|---:|---:|---:|
| Qwen | 97.9% | 89.1% | 83.3% | 89.8% | 63 / 96 |
| Gemma | 90.5% | 91.3% | 51.4% | 76.0% | 212 / 280 |
| SmolLM3 | 94.1% | 96.5% | 82.8% | 83.5% | 53 / 99 |
| Inkling | 86.6% | 85.4% | 73.6% | 87.0% | 48 / 152 |
| Scratch | 81.6% | 81.7% | 77.8% | 49.3% | 0 / 319 |

Across the three pretrained families in Batch A, U had 1,627 exact programs, L 1,595 and X 1,253 out of 1,728 each. The paired U − X
difference was +21.6 [+9.8, +33.5] points. The L − X difference was +19.8 [+9.2, +30.4]. These are secondary
**accuracy** differences. The primary test uses **gaps** on a different split.

Of the 328 field-first failures in those three X arms, **325** involved the previous output immediately after the
first operation. Gemma had three input-field errors. Scratch had 278 wrong-primitive and 41 unparseable first
errors. Its small continuous field-loss contrast remained positive. The
[secondary counts](analysis/results/decision_20261212/secondary_cuts.json) and
[per-world totals](analysis/review/first_by_world.csv) keep those categories separate.

The stricter [one-word comparison](README.md#5-a-field-in-a-new-role) fixes depth at three and requires every
other word to be correct. Batch A's pretrained models contributed 160/864 versus 1/3,600. Inkling added
25/288 versus 1/1,200 on the same prompts. [Review the later cases](analysis/review/inkling/README.md). The
[field-loss comparison](analysis/review/README.md#matching-a-field) uses the correct prefix regardless of the
generated answer. Its standalone and first-use contexts match within primitive and wording. The Pair reference
uses a different primitive set.

## Readouts and predictions

The [prediction record](analysis/PREDICTIONS_from_qwen.md) gives the thresholds, and the
[scoring code](analysis/score_predictions.py) records the readings. P1 compares **whole programs** with the
atomic-only operation first versus later. In Gemma P the advantage was 13.66 points and positive in five
worlds. The rule required at least 30 points and seven worlds. P2 and P4 passed in Gemma and SmolLM3. Scratch
was scored only on P1, P3, P5, P7 and P8.

P3 conditions on a wrong **name** at the unseen Pair junction. The share that followed a trained edge ranged
from 45% to 91% across eligible arms. For Qwen X the numerator was 40 and the denominator was 53. Of 63 failed
programs, ten therefore fall outside that denominator. Two trained successors out of 26 operations describes
the training graph. It is not a chance rate for errors, which would need a model of how errors are distributed.

For P6, a readout had to recover the requested name on at least 60% of the missed positions at the specified
layer and score lower at the final layer in every eligible arm. The threshold for eligibility was 50 missed
positions. No U arm qualified. Gemma P had only 32. Scratch is descriptive only.

| Family and arm | Fixed layer | Right there | Right at final layer | Arm meets P6 |
|:---|---:|---:|---:|:---|
| Qwen L, discovery | 18 | 140 / 163 | 91 / 163 | Yes |
| Gemma L | 26 | 57 / 86 | 52 / 86 | Yes |
| Gemma X | 26 | 33 / 68 | 27 / 68 | No |
| SmolLM3 L | 27 | 39 / 69 | 38 / 69 | No |
| SmolLM3 P | 27 | 64 / 131 | 64 / 131 | No |

The fixed layer is `round(0.75 × last saved index)`. SmolLM3's index is 36. Earlier sampling at even indices
would leave a tie between 26 and 28. The
[reading fixed before opening this family](docs/STAGE0.md?plain=1#L584-L594) included layer 27. At 26, L
recovered 48/69 and P 92/131, which would pass. This is a sensitivity check. The recorded score remains a miss.

The [paired Qwen L table](README.md#6-what-a-probe-can-recover) compares separately fitted classifiers. The
earlier-to-final decrease was larger on model errors than successes in seven worlds and tied in one. Two worlds
supplied only two errors each. In 12 of the 163 errors the requested class was absent from the fitting labels.
A change in classifier accuracy does not establish deletion of information.

## Process and corrections

**What was visible.** The pilot inspection covered X at k2 on seeds 900–902 and P on seed 900, as
[disclosed in the plan](docs/PLAN.md?plain=1#L454-L455). The calibration selector read Atomic and IID. Console
output also exposed non-gate scores for [Gemma U 903](docs/STAGE0.md?plain=1#L250-L253) and
[Qwen U 903](docs/STAGE0.md?plain=1#L566-L567). The notebook records both as unused. Qwen's main scores were
opened first. The later scoring readings were fixed before opening the remaining Batch A results.

**Gate sensitivity.** All five families passed the 95% arm-mean gate. Applying it to every run would
exclude Gemma because of X world 5 (IID 277/300, with 22 of 23 errors on two chains). Scratch P worlds 2
and 9 also fell short (282/300 and 277/300). Under that reading two pretrained families qualified before
Inkling and three afterwards. The verdict is inconclusive in both cases. All 208 runs passed the separate
nine-item gate.

**Platform change.**
[SmolLM3 failed bitwise equality and Gemma exceeded the 0.001 loss tolerance](docs/STAGE0.md?plain=1#L416-L437)
at steps 2–3, despite passing launch gates. I accepted this deviation and stopped the repeat calibrations. All
main runs for each family stayed together on one platform. The
[transfer check](analysis/results/independent_audit_20261212/pod_manifest_summary.json) covered 26,852 files
and 157,119,452,588 bytes.

**Unusable fit.** Both [mixed logistic fits on Qwen](analysis/results/mixed_logit_20261212/) were degenerate in
the presence of perfect cells. Their estimated marginal effects are excluded. The per-world log-odds analysis
is a different sensitivity check.

**One exact tie.** Six discrepancies among
[16,831 checks](analysis/results/independent_audit_20261212/compare_summary.json) come from the same negative
and tied counts in three places. In Gemma world 6, X had 298 IID and 292 Pair successes. U had 300 and 294.
Each gap is exactly 6/300. The difference in counts is

```math
(298-292)-(300-294)=0.
```

A tiny negative floating-point residual was classified before rounding. The displayed negative zero in the
[earlier audit description](analysis/results/independent_audit_20261212/README.md) obscures that detail. Signed
zero itself compares equal to zero. The corrected sign counts are **5 positive, 1 negative, 2 tied**. The
[six entries](analysis/results/independent_audit_20261212/compare_differences.json) change no mean, interval,
sign-flip p-value or decision.

**One token discrepancy.** The
[raw-output audit](analysis/results/independent_audit_20261212/rescore_summary.json) checked 355,520 final
generations. In Gemma P world 2, `depth-0236` omitted a leading space. Token identity failed, but the
normalized program matched. This was outside the primary split. The
[normalized-score discrepancy list](analysis/results/independent_audit_20261212/rescore_discrepancies.json) is
empty.

## Inkling 2 Mini

**32 runs · 8 worlds × 4 arms · 2,000 base rows · finished 14 December 2026**

[Per-run table](analysis/results/main_inkling_20261214-160927/per_run.jsonl) · [Per-model report](analysis/results/main_inkling_20261214-160927/report.md) · [Frozen comparison output](analysis/results/inkling_main_20261215/inkling_compare.json) · [Post hoc checks](analysis/results/inkling_posthoc_20261215c/posthoc.json)

### Gate and arms

| Arm | Atomic mean | IID mean | IID lowest world | Pair mean | Gap · IID − Pair |
|:---|---:|---:|---:|---:|---:|
| U | 99.85 | 99.71 | 98.67 | 94.88 | 4.833 |
| L | 100.00 | 99.96 | 99.67 | 79.29 | 20.667 |
| X | 100.00 | 99.92 | 99.67 | 78.92 | 21.000 |
| P | 100.00 | 100.00 | 100.00 | 84.96 | 15.042 |

Atomic uses 81 items per arm and world for the 27 composed operations. All four arms passed even at the
individual-run level. The lowest Atomic run was 80/81. The separate gate on the other nine Atomic items
passed in every run.

Pair errors fell from 506 in X to 123 in U, a relative reduction of 75.7%. The
[primary table](#primary-estimates) gives all four contrasts. Inkling cleared the closure and relative-error
thresholds. Its wiring interval included zero and its estimated share was below two-thirds. This leaves
zero of four families meeting every support criterion.

### Pre-specified comparison with the three-family mean

The [frozen comparison](analysis/inkling_compare.py) uses the average of Qwen, Gemma and SmolLM3 within
each world. Each estimate below uses eight worlds. Intervals are 95% t intervals. The two-sided sign-flip
p and sign counts in the last two columns apply to **Inkling minus that mean**. The measurements were
developed after seeing Batch A and remain exploratory.

| Measure | Inkling | Three-family mean | Inkling − mean | Exact p | + / − / tie |
|:---|---:|---:|---:|---:|---:|
| Q1 · Pipe name penalty, points | +10.10 [−3.68, +23.89] | +6.77 [+1.28, +12.27] | +3.33 [−8.50, +15.16] | .5391 | 4 / 4 / 0 |
| Q2 · Field cost, nats | +0.28 [+0.04, +0.52] | +1.36 [+0.65, +2.08] | −1.08 [−1.89, −0.27] | .0156 | 1 / 7 / 0 |
| Q2 · Three calls only, nats | +0.30 [+0.05, +0.55] | +1.40 [+0.65, +2.15] | −1.10 [−1.96, −0.23] | .0156 | 1 / 7 / 0 |

**Q1 missed.** Inkling's penalty was smaller in four worlds, short of the five required. Its own penalty
was positive in six and negative in two (p = .1016). **Q2 met.** Within Inkling the adjusted cost was
positive in all eight worlds (p = .0078), including under the three-call restriction. See the
[world pairs](README.md#two-predictions-across-eight-shared-worlds). The
[advance outcome table](analysis/INKLING_OUTCOMES.md) labels Q1 “comparable” and Q2 “reduced”. A Q1 interval
that includes zero leaves a wide range of differences unresolved.

<details>
<summary>Q1 · Absolute next-name errors and the whole-program comparison</summary>

An error means at least one wrong subtoken under the target prefix. The denominators count name positions.
The comparison column averages three error percentages within each world. Differences and intervals are in
points. The additional summaries here are computed from [per-world counts](analysis/review/inkling/by_world.csv).

| Arm and split | Inkling errors | Inkling % | Three-family % | Inkling − mean [95% interval] | Exact p | + / − / tie |
|:---|---:|---:|---:|---:|---:|---:|
| U · IID | 7 / 4,800 | 0.146 | 0.097 | +0.0486 [−0.0928, +0.1900] | .5000 | 2 / 2 / 4 |
| U · Pair | 122 / 2,400 | 5.083 | 1.792 | +3.29 [−1.74, +8.32] | .2109 | 5 / 3 / 0 |
| P · IID | 0 / 4,800 | 0.000 | 0.035 | −0.0347 [−0.0693, −0.0002] | .1250 | 0 / 4 / 4 |
| P · Pair | 361 / 2,400 | 15.042 | 8.500 | +6.54 [−2.82, +15.90] | .1484 | 5 / 3 / 0 |

The whole-program P − U contrast was +10.208 points in Inkling and +6.903 across the three comparators.
The paired difference was **+3.31 [−8.57, +15.18]** points (4 positive, 4 negative, p = .5469).
The free-generation [trained-successor counts](#trained-successors) use a different denominator.

</details>

<details>
<summary>Q2 · Absolute matched losses, greedy errors and first errors</summary>

Each entry averages the [same field tokens](analysis/review/inkling/fields.csv.gz) on a correct prefix,
once as a standalone return and once in a chain. Both losses are in nats. Rows use 72 atomic-only-first
or 150 ordinary Pair prompts per world. “Greedy” counts a wrong subtoken at that field under the correct
prefix. “Generated” counts that field as the first classified error in the free response. Each denominator
includes all selected prompts.

| Inkling arm and first junction | Standalone | In chain | Greedy | Generated |
|:---|---:|---:|---:|---:|
| X · Atomic-only | 0.00000384 | 0.285206 | 54 / 576 | 48 / 576 |
| X · Pair | 0.00002138 | 0.002696 | 1 / 1,200 | 1 / 1,200 |
| L · Atomic-only | 0.00000301 | 0.00003135 | 0 / 576 | 0 / 576 |
| L · Pair | 0.00000755 | 0.00000574 | 0 / 1,200 | 0 / 1,200 |

For atomic-only first, whole-program exact counts out of 576 were 499 (U), 492 (L), 424 (X) and 501 (P).
The 48 X field errors made up 48 of 152 failed programs. The other first errors were a wrong operation
(91), too few calls (8) or a failed parse (5).

</details>

### Post hoc, model by model

After unblinding, the [additional checks](analysis/inkling_posthoc.py) paired Inkling separately with each
model. The Q2 greedy measure applies the same X − L and atomic-only − Pair differences to field error
percentages under the correct prefix. The loss measure also subtracts the matched standalone loss.
Base training sizes differ across these comparisons.

| Inkling minus | Q2 loss, nats | Q2 greedy, points | Q1, points | Closure, points |
|:---|---:|---:|---:|---:|
| Qwen · 2,000 rows | −0.13 [−0.64, +0.39] | −1.8 [−18.0, +14.3] | +4.3 [−7.4, +16.0] | +14.6 [+6.5, +22.8] |
| SmolLM3 · 1,000 rows | −0.05 [−0.46, +0.36] | −0.1 [−12.9, +12.7] | −3.9 [−16.7, +9.0] | +11.9 [+2.1, +21.7] |
| Gemma · 500 rows | −3.07 [−5.16, −0.98] | −32.3 [−52.8, −11.8] | +9.6 [−4.8, +24.0] | +12.0 [+3.2, +20.9] |

Only the Gemma comparison puts both field intervals below zero. The other two leave substantial differences
in either direction open. Qwen used the same training examples as Inkling. The table below gives Pair exact
match in percent, followed by their paired differences in points.

| Arm | Inkling | Qwen | Gemma | SmolLM3 | Inkling − Qwen | + / − / tie |
|:---|---:|---:|---:|---:|---:|---:|
| U | 94.9 | 99.7 | 96.4 | 98.4 | −4.8 [−10.0, +0.4] | 1 / 6 / 1 |
| L | 79.3 | 81.7 | 89.6 | 91.2 | −2.4 [−15.8, +11.0] | 3 / 5 / 0 |
| X | 78.9 | 97.4 | 91.4 | 94.1 | **−18.5 [−24.7, −12.2]** | 0 / 8 / 0 |
| P | 85.0 | 93.9 | 95.9 | 84.3 | −8.9 [−18.8, +0.9] | 1 / 6 / 1 |

### Trained successors

Among parsed **free generations** on Pair, require the earlier operation names to be correct. Count a wrong
name in the requested slot even when it falls outside the operation vocabulary. The numerator counts
substitutes that followed the preceding operation in training. The denominator sums wrong names across
worlds. A parse failure or a program that ends before the slot cannot supply a substitute.

| Arm · trained / wrong | Inkling | Qwen | Gemma | SmolLM3 |
|:---|---:|---:|---:|---:|
| U | 79 / 122 | 6 / 7 | 41 / 84 | 24 / 36 |
| L | 388 / 490 | 397 / 438 | 141 / 242 | 152 / 210 |
| X | 355 / 483 | 40 / 53 | 80 / 173 | 76 / 131 |
| P | 321 / 360 | 133 / 147 | 53 / 96 | 333 / 375 |

**Correction to check D.** The [original post hoc script](analysis/inkling_posthoc.py) dropped unfamiliar
words before locating the requested call. This could move a later name into its place. The
[slot-based recount](analysis/review/inkling/README.md#two-ways-to-count-a-wrong-name) preserves unfamiliar
names and excludes unparsed answers. For Inkling X this changes 356/480 to 355/483. Qwen X remains 40/53.
The original Qwen prediction scorecard is unchanged.

The planned world-by-world comparison of conditional shares cannot use all eight worlds. All four families
made at least one eligible error together in **zero** worlds for U and **five** for P. The P differences
in worlds 0, 2, 4, 6 and 7 were +8.2, −17.3, +38.9, +31.1 and +13.3 points, respectively. Some denominators
are as small as one. Missing shares are undefined. The pooled counts above describe the observed mistakes
and give greater weight to worlds with more mistakes.

### Length

**Q3.** The [frozen comparison](analysis/results/inkling_main_20261215/inkling_compare.json) gives exact
counts and first errors by family, arm, world and depth. All adjacent pairs on Depth appeared in training.
The [curves](README.md#q3--what-happens-as-programs-get-longer) show accuracy at every length. Below are
eight-call exact counts and the leading class of first error, each out of 800. A short or long program
parsed with fewer or more calls than requested. “Operation” includes wrong order.

| Eight calls · exact / leading error | Inkling | Qwen | Gemma | SmolLM3 |
|:---|---:|---:|---:|---:|
| U | 701 / short 70 | 177 / operation 327 | 22 / operation 459 | 256 / operation 325 |
| L | 728 / operation 36 | 17 / short 484 | 35 / operation 605 | 139 / operation 462 |
| X | 453 / field 248 | 96 / operation 376 | 19 / operation 516 | 16 / operation 412 |
| P | 781 / long 12 | 415 / operation 306 | 28 / operation 680 | 424 / operation 201 |

<details>
<summary>Inkling first errors at all five lengths</summary>

Each row partitions 800 prompts. Field includes reference errors. A failed parse is counted separately
even if a fragment resembles a shorter program.

| Arm | Calls | Exact | Short | Long | Operation | Field | Unparsed |
|:---|---:|---:|---:|---:|---:|---:|---:|
| U | 4 | 796 | 3 | 0 | 1 | 0 | 0 |
| U | 5 | 788 | 10 | 0 | 2 | 0 | 0 |
| U | 6 | 762 | 29 | 0 | 9 | 0 | 0 |
| U | 7 | 736 | 42 | 2 | 20 | 0 | 0 |
| U | 8 | 701 | 70 | 3 | 26 | 0 | 0 |
| L | 4 | 794 | 1 | 0 | 5 | 0 | 0 |
| L | 5 | 797 | 1 | 0 | 2 | 0 | 0 |
| L | 6 | 787 | 7 | 0 | 6 | 0 | 0 |
| L | 7 | 765 | 18 | 5 | 12 | 0 | 0 |
| L | 8 | 728 | 15 | 20 | 36 | 0 | 1 |
| X | 4 | 795 | 0 | 0 | 0 | 5 | 0 |
| X | 5 | 767 | 7 | 0 | 1 | 25 | 0 |
| X | 6 | 659 | 31 | 0 | 16 | 93 | 1 |
| X | 7 | 570 | 35 | 0 | 29 | 166 | 0 |
| X | 8 | 453 | 44 | 0 | 53 | 248 | 2 |
| P | 4 | 800 | 0 | 0 | 0 | 0 | 0 |
| P | 5 | 795 | 0 | 3 | 2 | 0 | 0 |
| P | 6 | 793 | 1 | 3 | 3 | 0 | 0 |
| P | 7 | 787 | 2 | 9 | 2 | 0 | 0 |
| P | 8 | 781 | 0 | 12 | 7 | 0 | 0 |

</details>

<details>
<summary>Adjacent changes for U and P, in points</summary>

Each change subtracts the shorter length's accuracy from the longer length's in the same world. Positive
values in the difference column indicate a smaller decline, or greater increase, in Inkling. These summaries
apply the [reporting note](docs/INKLING.md#what-to-report) to the frozen counts. The final two columns apply
to the paired difference. Intervals and p-values are descriptive, without multiplicity adjustment.

| Arm · calls | Inkling change | Three-family change | Inkling − mean | Exact p | + / − / tie |
|:---|---:|---:|---:|---:|---:|
| U · 4 → 5 | −1.00 [−3.05, +1.05] | −14.79 [−23.15, −6.43] | +13.79 [+5.58, +22.00] | .0156 | 7 / 1 / 0 |
| U · 5 → 6 | −3.25 [−8.10, +1.60] | −8.29 [−14.91, −1.67] | +5.04 [−1.13, +11.21] | .0547 | 6 / 2 / 0 |
| U · 6 → 7 | −3.25 [−7.48, +0.98] | −16.12 [−24.32, −7.93] | +12.88 [+5.95, +19.80] | .0078 | 8 / 0 / 0 |
| U · 7 → 8 | −4.38 [−9.92, +1.17] | −18.38 [−24.30, −12.45] | +14.00 [+7.95, +20.05] | .0078 | 8 / 0 / 0 |
| P · 4 → 5 | −0.625 [−1.247, −0.003] | −13.54 [−18.91, −8.18] | +12.92 [+7.41, +18.42] | .0078 | 8 / 0 / 0 |
| P · 5 → 6 | −0.25 [−1.22, +0.72] | −14.00 [−23.34, −4.66] | +13.75 [+4.45, +23.05] | .0234 | 7 / 1 / 0 |
| P · 6 → 7 | −0.75 [−2.35, +0.85] | −8.38 [−14.62, −2.13] | +7.62 [+0.44, +14.81] | .0391 | 7 / 1 / 0 |
| P · 7 → 8 | −0.75 [−3.57, +2.07] | −15.83 [−22.16, −9.51] | +15.08 [+8.44, +21.72] | .0078 | 8 / 0 / 0 |

</details>

### Eight calls with and without a new junction

*Post hoc.* The [per-run tables](#evidence-index) also give Depth + Pair, which holds out one adjacent
pair. Both splits contain 100 eight-call programs per world. They use different prompts. The paired
difference is Depth minus Depth + Pair, in points.

| Inkling | Depth exact | Depth + Pair exact | Difference [95% interval] | Exact p | + / − / tie |
|:---|---:|---:|---:|---:|---:|
| U | 701 / 800 | 646 / 800 | +6.88 [−1.74, +15.49] | .0469 | 7 / 1 / 0 |
| L | 728 / 800 | 520 / 800 | +26.00 [+13.46, +38.54] | .0078 | 8 / 0 / 0 |
| X | 453 / 800 | 305 / 800 | +18.50 [+10.14, +26.86] | .0078 | 8 / 0 / 0 |
| P | 781 / 800 | 637 / 800 | +18.00 [+7.08, +28.92] | .0078 | 8 / 0 / 0 |

On Depth alone, **L − X exact accuracy** was +34.38 [+12.73, +56.02] points, positive in eight worlds
(p = .0078). The [800 X answers](analysis/review/inkling/depth8_X.csv.gz) include 167 first errors
where the model wrote the current operation's output in the previous-output slot. Counts by world from 0
through 7 were 0, 42, 0, 41, 47, 1, 17 and 19. In 49 cases this was the sole changed word. These are
selected observations from the length analysis. They measure a different quantity from the primary
three-call difference of gaps.

**Generation limits.** The longest Depth targets used 99 tokens for the three original pretrained models
and 102 for Inkling. The limits were 128 and 132 respectively, including Inkling's four framing tokens.
On Depth, Gemma reached the limit without a stop on 329 U, 113 L and 82 X answers. SmolLM3 did so on
37 L and 2 X answers. Neither Qwen nor Inkling did. Depth + Pair added 506 Gemma, 47 SmolLM3 and one
Inkling case. All [1,117 capped replies](analysis/review/inkling/limits.csv.gz) already exceeded the target
by at least 22 whitespace-separated words. Appending text could not repair exact match. They were scored
as unparseable. Their error classes with a higher limit are unknown.

### Answers and headers

The frozen Q1 and Q2 comparison kept only answers whose first two tokens were the expected header, and every
answer qualified. The
[reply audit](analysis/review/inkling/README.md#which-message-is-scored) separately checked the full saved
token sequences with the native Inkling renderer. Counts include all seven splits. The service trainer
can restore a final stop token when recording the answer.

| Saved reply | Count | Final-message check |
|:---|---:|:---|
| One complete text message | 64,635 | Same text as scored |
| Two complete text messages | 4 | All P, atomic-only, world 7. Last message alone changes the first error from unparseable to wrong operation. All four still fail. |
| Incomplete at the limit | 1 | P, Depth + Pair, world 0, five calls. No complete final message. The original score is a failure. |

All 64,640 sequences have the expected header. None has a thinking marker. The 32 runs contribute 9,600 IID,
9,600 Pair, 5,760 atomic-only, 2,880 standalone and 16,000 Depth answers. All of those replies have a complete
text parse. Restricting to complete replies without a thinking channel leaves **every Q1, Q2 and Q3 estimate
unchanged**. See [counts by cell](analysis/review/inkling/messages.csv) and the
[five exceptions](analysis/review/inkling/exceptions.json).

The stronger restriction to replies without *any visible reasoning in the text* remains unverified. The
vocabulary screen flagged 336 answers. Four contained only message markers outside the vocabulary. Of the
rest, 308 contained one unfamiliar word, 23 contained two and one contained four. The separate check H
found two hits on a short list of English words. It missed words attached to punctuation, including `|This`
in P world 6, `depthpair-0364`, and `;This` in X world 6, `depth-0412`. These word searches cannot count
all prose or classify reasoning. The [reporting note](docs/INKLING.md#two-populations-need-two-checks)
explains the distinction.

### Departures

- The pipelined trainer's check required identical final random states. Python's global random state
  differed even between repeats of the old trainer. The notebook attributes the variation to SDK activity.
  The training random states agreed. The exception was accepted before the main runs.
- A Windows restart interrupted U world 2 at step 322. A new attempt began at step zero. The partial
  attempt remains in the archive. All 32 completed runs reached step 800.
- The [main report](analysis/results/main_inkling_20261214-160927/report.md) flags `tinker_info` and
  `tinker_run_id`. Comparing all 32 configs, the only additional differences beyond arm, seed and
  attempt directory were `tinker_info.model_id` and `tinker_run_id`. The
  [extractor](analysis/extract_inkling.py) checks the remaining settings for equality.
- The first [post hoc output](analysis/results/inkling_posthoc_20261215/posthoc.json) recorded a path
  where the comparison script hash belonged. [Revision b](analysis/results/inkling_posthoc_20261215b/posthoc.json)
  records the hash. [Revision c](analysis/results/inkling_posthoc_20261215c/posthoc.json) adds the length
  and word screens. The offline verifier checks that all earlier shared analyses agree.

## Evidence index

| Family | Per-run table | Exploration | Scored predictions |
|:---|:---|:---|:---|
| Qwen | [32 runs](analysis/results/main_qwen_gc_20261211-031733/per_run.jsonl) | [Original findings](analysis/results/explore_qwen_20261211/FINDINGS.md) | [Discovery recheck](analysis/results/recheck_qwen_20261212/predictions_qwen.json) |
| Gemma | [32 runs](analysis/results/main_rp_gemma_20261211-181122/per_run.jsonl) | [Cuts](analysis/results/explore_gemma_20261212/cuts.txt) | [2 of 9](analysis/results/explore_gemma_20261212/predictions.json) |
| SmolLM3 | [32 runs](analysis/results/main_rp_smollm3_20261211-181132/per_run.jsonl) | [Cuts](analysis/results/explore_smollm3_20261212/cuts.txt) | [4 of 9](analysis/results/explore_smollm3_20261212/predictions.json) |
| Scratch | [80 runs](analysis/results/main_rp_scratch_20261211-181212/per_run.jsonl) | [Cuts](analysis/results/explore_scratch_20261212/cuts.txt) | [2 of 5 scored](analysis/results/explore_scratch_20261212/predictions.json) |
| Inkling | [32 runs](analysis/results/main_inkling_20261214-160927/per_run.jsonl) | [Post hoc checks](analysis/results/inkling_posthoc_20261215c/posthoc.json) | [Frozen comparison](analysis/results/inkling_main_20261215/inkling_compare.json) |

[Release data dictionary](analysis/review/README.md) · [Archive transformations](docs/provenance/README.md) · [Original decision table](analysis/results/decision_20261212/decision.txt) · [Secondary splits](analysis/results/decision_20261212/secondary_cuts.txt) · [Pooled comparisons](analysis/results/decision_20261212/cross_model.txt)
