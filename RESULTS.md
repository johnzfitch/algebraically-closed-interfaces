# Batch A results and corrections

**12 December 2026 · Four families · 176 runs · Coverage k2**

[Research note](README.md) · [Pre-specified rule](docs/PLAN.md?plain=1#L231-L267) · [Offline check](docs/REPRODUCING.md) · [Report at unblinding](analysis/results/decision_20261212/REPORT.md)

**Inconclusive.** All three pretrained families had positive closure estimates below five percentage points.
All three intervals covered zero. Qwen and Gemma met the null conditions. SmolLM3's upper endpoint was +10.172.
No family met the ten-point support threshold. A fourth family cannot bring the support count to three or
remove SmolLM3 from the null test.

This is the current reading of Batch A. The earlier report, probe write-up and audit summaries remain as dated
records. The clarifications below preserve the original estimates and verdict. [Inkling](docs/INKLING.md) has a
separate reporting plan.

## Primary estimates

An arm's gap is IID exact match minus Pair exact match, in percentage points. Each family has 300 prompts per
split, arm and world. The contrasts subtract gaps **within** the same world. Each row below is a mean across
worlds.

| Family | Worlds | U · uniform | L · local | X · crossing | P · pipe |
|:---|---:|---:|---:|---:|---:|
| Qwen | 8 | 0.333 | 18.250 | 1.875 | 6.125 |
| Gemma | 8 | 3.250 | 10.000 | 7.375 | 3.958 |
| SmolLM3 | 8 | 1.333 | 8.833 | 5.625 | 15.542 |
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
| | Scratch | +0.250 [−0.625, +1.125] | .5919 | 9 / 9 / 2 |
| Wiring · X − L | Qwen | −16.375 [−28.140, −4.610] | .0078 | 0 / 8 / 0 |
| | Gemma | −2.625 [−11.144, +5.894] | .6094 | 4 / 4 / 0 |
| | SmolLM3 | −3.208 [−15.294, +8.877] | .6719 | 4 / 4 / 0 |
| | Scratch | −1.600 [−2.897, −0.303] | .0205 | 5 / 15 / 0 |
| Vocabulary · L − U | Qwen | +17.917 [+5.159, +30.675] | .0078 | 8 / 0 / 0 |
| | Gemma | +6.750 [−3.091, +16.591] | .1875 | 5 / 3 / 0 |
| | SmolLM3 | +7.500 [−2.387, +17.387] | .0313 | 6 / 0 / 2 |
| | Scratch | +1.850 [+0.742, +2.958] | .0027 | 16 / 4 / 0 |
| Brevity · P − U | Qwen | +5.792 [+1.276, +10.307] | .0313 | 7 / 1 / 0 |
| | Gemma | +0.708 [−6.130, +7.546] | .7344 | 4 / 4 / 0 |
| | SmolLM3 | +14.208 [+3.476, +24.940] | .0234 | 7 / 1 / 0 |
| | Scratch | +18.433 [+13.043, +23.824] | .000002 | 20 / 0 / 0 |

**Interpretation.** U had the smallest mean gap in each family. L's larger mean gap than X runs against the
hypothesized cost of crossing a junction. The wiring intervals lie below zero for Qwen and scratch. The design
cannot assign the cost to field vocabulary alone. L also moves a field, changes the prefix before the next
primitive and changes the return syntax. The
[decision output](analysis/results/decision_20261212/decision.json) gives no family the vocabulary attribution
because none clears the closure threshold.

**Sensitivity.** Teacher-forced and execution-match contrasts were within 0.21 points of the primary contrasts.
The [per-world log-odds analysis](analysis/results/decision_20261212/logit_check.txt) preserves 14 of 16 signs.
The two reversals are Gemma P − U and scratch X − U. Neither comparison rules out ceiling effects. Qwen U and P
each achieved 2,400/2,400 on IID.

**Post hoc pooling.** Average the three pretrained effects in each of the eight shared worlds before computing
uncertainty. Closure is +3.319 [+0.797, +5.842] points and P − U is +6.903 [+1.375, +12.431]. These estimates
describe the selected families. They do not replace the rule requiring three qualifying models.

## Name errors under a correct prefix

Count a name as wrong if at least one subtoken fails the greedy target check. There are 300 held-out junctions
on Pair and 600 trained junctions on IID per world and arm. The name error gap is 100 times the difference
between these two error rates. The whole-program measure uses free generation. The two quantities overlap
because the generated prefix is correct up to the first mistake.

| Family | P − U whole-program gap | P − U name error gap |
|:---|---:|---:|
| Qwen | +5.792 | +5.833 |
| Gemma | +0.708 | +0.521 |
| SmolLM3 | +14.208 | +13.958 |
| Scratch | +18.433 | +18.700 |

Across the three pretrained families, the post hoc name estimate is +6.771 [+1.276, +12.266] points, paired by
world. [Per-world counts](analysis/review/name_counts.csv) ·
[Independent summary](analysis/results/independent_audit_20261212/architecture/summary.csv).

## Field errors

*Exploratory.* Use all 72 two- and three-call programs per world where an atomic-only operation appears first.
Accuracy is whole-program exact match. The last column counts failures where the scorer's first classified
error is a field or reference error, divided by all X failures.

| Family | U | L | X | P | X field-first / failed |
|:---|---:|---:|---:|---:|---:|
| Qwen | 97.9% | 89.1% | 83.3% | 89.8% | 63 / 96 |
| Gemma | 90.5% | 91.3% | 51.4% | 76.0% | 212 / 280 |
| SmolLM3 | 94.1% | 96.5% | 82.8% | 83.5% | 53 / 99 |
| Scratch | 81.6% | 81.7% | 77.8% | 49.3% | 0 / 319 |

Across pretrained runs U had 1,627 exact programs, L 1,595 and X 1,253 out of 1,728 each. The paired U − X
difference was +21.6 [+9.8, +33.5] points. The L − X difference was +19.8 [+9.2, +30.4]. These are secondary
**accuracy** differences. The primary test uses **gaps** on a different split.

Of the 328 field-first failures in pretrained X, **325** involved the previous output immediately after the
first operation. Gemma had three input-field errors. Scratch had 278 wrong-primitive and 41 unparseable first
errors. Its small continuous field-loss contrast remained positive. The
[secondary counts](analysis/results/decision_20261212/secondary_cuts.json) and
[per-world totals](analysis/review/first_by_world.csv) keep those categories separate.

The stricter [one-word comparison](README.md#5-a-field-in-a-new-role) fixes depth at three and requires every
other word to be correct. It counts 160/864 versus 1/3,600 X answers. The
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
programs, ten therefore fall outside that denominator. Two edges out of 26 is a graph density. A chance
baseline for an error would also need a model of the error distribution.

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

**Gate sensitivity.** The arm-mean reading of 95% passed in all four families. Applying the threshold to each
run excludes Gemma because of X world 5 (IID 277/300, with 22 of 23 errors on two chains). Scratch P worlds 2
and 9 also fall short (282/300 and 277/300). That leaves only two eligible pretrained families in Batch A, also
inconclusive. All runs passed the separate nine-item gate.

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

## Evidence index

| Family | Per-run table | Exploration | Scored predictions |
|:---|:---|:---|:---|
| Qwen | [32 runs](analysis/results/main_qwen_gc_20261211-031733/per_run.jsonl) | [Original findings](analysis/results/explore_qwen_20261211/FINDINGS.md) | [Discovery recheck](analysis/results/recheck_qwen_20261212/predictions_qwen.json) |
| Gemma | [32 runs](analysis/results/main_rp_gemma_20261211-181122/per_run.jsonl) | [Cuts](analysis/results/explore_gemma_20261212/cuts.txt) | [2 of 9](analysis/results/explore_gemma_20261212/predictions.json) |
| SmolLM3 | [32 runs](analysis/results/main_rp_smollm3_20261211-181132/per_run.jsonl) | [Cuts](analysis/results/explore_smollm3_20261212/cuts.txt) | [4 of 9](analysis/results/explore_smollm3_20261212/predictions.json) |
| Scratch | [80 runs](analysis/results/main_rp_scratch_20261211-181212/per_run.jsonl) | [Cuts](analysis/results/explore_scratch_20261212/cuts.txt) | [2 of 5 scored](analysis/results/explore_scratch_20261212/predictions.json) |

[Release data dictionary](analysis/review/README.md) · [Archive transformations](docs/provenance/README.md) · [Original decision table](analysis/results/decision_20261212/decision.txt) · [Secondary splits](analysis/results/decision_20261212/secondary_cuts.txt) · [Pooled comparisons](analysis/results/decision_20261212/cross_model.txt)
