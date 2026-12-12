# Experiment 1, batch A (k2): Qwen, Gemma, SmolLM3 and scratch, main results

Written 2026-12-12 (UTC) by Claude Code at unblinding, from saved files only, and addressed to the study's author.
The public copy differs only in second-person wording. Inkling had not run; it cannot change the verdict (see below).

## Verdict under PLAN.md's rule

**Inconclusive**, and much closer to the null than to support.

- No model supports the hypothesis. The closure effect (gap in X minus gap in U) is +1.5, +4.1 and +4.3 points
  in the three pretrained models. The bar is 10 points with an interval that excludes zero; no interval
  excludes zero.
- It is not the pre-stated null either. Null needs every gated model under 5 points with its interval inside
  ±10. Qwen and Gemma have that shape. SmolLM3's interval ends at +10.17.
- PLAN predicted this outcome before the run ("the null row or below the support bar").
- Inkling cannot change the verdict. Support would need 3 of 4 models over the bar and none of these three
  is. Null needs every gated model inside ±10 and SmolLM3 is not.

| Model | Seeds | Gap U | Gap L | Gap X | Gap P | Closure X − U | Wiring X − L | Vocabulary L − U | Brevity P − U |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-2B (local) | 8 | 0.3 | 18.3 | 1.9 | 6.1 | +1.5 [−1.4, +4.5] p .29 | −16.4 [−28.1, −4.6] p .008 | +17.9 [+5.2, +30.7] p .008 | +5.8 [+1.3, +10.3] p .031 |
| Gemma 4 E2B (Runpod) | 8 | 3.2 | 10.0 | 7.4 | 4.0 | +4.1 [−1.4, +9.7] p .062 | −2.6 [−11.1, +5.9] p .61 | +6.8 [−3.1, +16.6] p .19 | +0.7 [−6.1, +7.5] p .73 |
| SmolLM3-3B (Runpod) | 8 | 1.3 | 8.8 | 5.6 | 15.5 | +4.3 [−1.6, +10.2] p .094 | −3.2 [−15.3, +8.9] p .67 | +7.5 [−2.4, +17.4] p .031 | +14.2 [+3.5, +24.9] p .023 |
| Scratch 7.5M (Runpod; reported separately) | 20 | 1.3 | 3.2 | 1.6 | 19.8 | +0.3 [−0.6, +1.1] p .59 | −1.6 [−2.9, −0.3] p .021 | +1.9 [+0.7, +3.0] p .003 | +18.4 [+13.0, +23.8] p <.001 |

Gap = IID minus Pair exact match, in points. Brackets are 95% t-intervals over seeds; p is the exact sign-flip
test. Teacher-forced exact match and execution match give the same contrasts to within 0.25 points.

| Criterion (per model) | Qwen | Gemma | SmolLM3 |
|---|---|---|---|
| Gate, arm means at least 95% (atomic and IID) | pass | pass | pass |
| Gate, every single seed at least 95% | pass | **fail** | pass |
| Atomic-only depth-1 gate | pass | pass | pass |
| Closure at least 10, interval above zero | no | no | no |
| Pair error, X to U (relative reduction; needs 25%) | 2.6 → 0.3 (87%) | 8.6 → 3.6 (58%) | 5.9 → 1.6 (72%) |
| Wiring interval excludes zero | yes, negative | no | no |
| Null shape (under 5, interval inside ±10) | yes | yes | no |

## Two reading decisions to note

1. **Gate reading.** PLAN does not say whether 95% applies to the arm mean or to every seed. The "arm
   mean" reading was fixed before unblinding; both are reported. They disagree for Gemma: X seed 5 has IID 92.3%. 22 of its 23
   failures are two of the 27 IID chains, both ending in the same trained pair. The verdict is the same either
   way: with Gemma out, fewer than 3 models pass the gate, which PLAN also calls inconclusive. Scratch has the
   same disagreement (P seed 9 at 92.3%, seed 2 at 94.0%).
2. **Platform check.** Gemma and SmolLM3 ran on Runpod after the pre-stated platform check failed as written
   and the author accepted the difference. PLAN requires the report to say so; this is that statement.

## What the arms did on the primary split

- U has the smallest Pair gap in every model. Its Pair error is 0.3 to 3.6%.
- **L is the worst structured arm, not X.** L's gap exceeds X's on the mean in all four models, so the wiring
  effect is negative everywhere (significantly in Qwen and scratch). L has X's vocabulary and no cross-step
  dependency, so PLAN's reading "the cost in X comes from junction wiring" has no support on this split.
- The closure effect is positive in all three pretrained models and small. Pooled over them, with the shared
  world seed as the unit (post hoc), it is +3.3 [+0.8, +5.8], p .031, 7 of 8 seeds positive. That is a third of
  the support bar.
- On the log-odds scale every contrast that is not near zero keeps its sign (`logit_check.txt`).
- The scratch model shows no closure effect at all with 20 seeds (+0.3, interval ±0.9).

## Brevity (secondary, exploratory-confirmatory)

P's gap is larger than U's in Qwen (+5.8), SmolLM3 (+14.2) and scratch (+18.4, all 20 seeds), and not in Gemma
(+0.7). Pooled over the pretrained models: +6.9 [+1.4, +12.4], p .016.

## Secondary splits (exact match %, mean over seeds)

| Split | Model | U | L | X | P |
|---|---|---|---|---|---|
| Pair, depth 2 | Qwen / Gemma / SmolLM3 / scratch | 100.0 / 94.9 / 98.8 / 98.6 | 83.3 / 82.1 / 92.8 / 95.5 | 98.0 / 90.4 / 95.1 / 98.4 | 95.8 / 93.2 / 89.2 / 71.2 |
| Atomic-only | Qwen / Gemma / SmolLM3 / scratch | 56.6 / 55.0 / 55.8 / 38.0 | 39.2 / 41.2 / 45.7 / 35.6 | 40.6 / 22.5 / 34.2 / 36.4 | 59.4 / 67.8 / 51.2 / 21.3 |
| Depth 4–8 | Qwen / Gemma / SmolLM3 / scratch | 69.5 / 22.5 / 56.9 / 0.0 | 31.6 / 28.3 / 49.1 / 0.0 | 39.5 / 28.3 / 27.5 / 0.0 | 83.5 / 32.8 / 70.0 / 2.0 |
| Depth + pair | Qwen / Gemma / SmolLM3 / scratch | 67.5 / 19.8 / 53.6 / 0.0 | 24.6 / 22.4 / 42.5 / 0.0 | 35.3 / 22.4 / 22.4 / 0.0 | 73.3 / 28.4 / 57.2 / 1.0 |

- Depth scores vary enormously by seed (SmolLM3 U: 1.6 to 99.2%).
- The scratch model gets no depth item right in U, L or X: it stops after 3 to 5 steps.
- The 128-token generation budget does not cause any of this: the longest target is 99 tokens. 1,030 Gemma
  outputs and 86 SmolLM3 outputs hit the budget; none is exact, and the ones read by hand are repetition loops.

## The clearest arm difference is not on the primary split (post hoc)

PLAN names the atomic-only split as secondary and states no contrast for it, so this is exploratory.

When the atomic-only primitive is the **first** step, the next step is the first time that primitive is ever a
predecessor. In X that step must name the primitive's own output field; in U and L it need not.

| Atomic-only primitive first, exact % | U | L | X | X failures that are field or wiring errors |
|---|---|---|---|---|
| Qwen | 97.9 | 89.1 | 83.3 | 63 of 96 |
| Gemma | 90.5 | 91.3 | 51.4 | 212 of 280 |
| SmolLM3 | 94.1 | 96.5 | 82.8 | 53 of 99 |
| Pooled pretrained | 94.2 | 92.3 | 72.5 | |
| Scratch | 81.6 | 81.7 | 77.8 | 0 of 319 |

- Pooled: U − X = +21.6 [+9.8, +33.5], 8 of 8 world seeds; L − X = +19.8 [+9.2, +30.4], 7 of 8.
- This is the pattern PLAN's table calls support for junction wiring (U ≈ L, both well above X), and X's
  failures there are wiring errors. It appears where a primitive is new *as a predecessor*, not where a pair of
  familiar primitives is new. It was found after unblinding and on a secondary split, so it is a lead for a
  follow-up and not a result of this experiment.
- Checked in the items: those field errors are all "wrong previous-output field", and they sit at the step
  right after the atomic-only primitive (Qwen 63 of 63, Gemma 209 of 212, SmolLM3 53 of 53). The *name* of that
  next primitive is right 95 to 99% of the time in X once the atomic-only primitive is written correctly, so
  what breaks is the field, not the choice of step.
- It is absent in the scratch model, which makes no field errors at all.
- On the whole atomic-only split and on depth, U − X is also large in the pretrained models (pooled +23.4
  and +17.8, 8 of 8 seeds each), but Gemma's depth result goes the other way (−5.8).

## Predictions written from Qwen before the other models were opened

Thresholds were set so Qwen met all nine. Gemma agrees on 2 of 9, SmolLM3 on 4 of 9 (5 if P6 is read at layer
26, see below), scratch on 2 of the 5 it is read against.

| # | Prediction | Gemma | SmolLM3 | Scratch |
|---|---|---|---|---|
| P1 | Atomic-only primitive written when first, not later | no: holds in U, L, X (8 of 8 seeds); P 5 of 8, +14 points | yes | yes |
| P2 | Later-slot substitutions are same-kind | yes (0.66–0.75) | yes (0.54–0.77) | not read; 0.35–0.51 against 0.20 random |
| P3 | At least 70% of junction failures write a trained successor | no (45–58%) | no (U 65, X 58; L 72, P 89) | no (U 69, X 67; L 76, P 81) |
| P4 | Close wording raises failure | yes | yes | not read; holds |
| P5 | Margin ordering U > X > L | no (4 and 4 of 8 seeds) | no (U > X 7 of 8; X > L 4 of 8) | no (U > X 8 of 20) |
| P6 | Described primitive decodable at 0.75 depth when the model fails | no (L 0.66; X 0.49) | no (L 0.57, P 0.49) | not read |
| P7 | Gap L > gap X in 6 of 8 seeds | no (4 of 8) | no (4 of 8) | yes (15 of 20) |
| P8 | Depth P > U > X, and gap P > gap U | no (U is lowest on depth) | yes | no (depth is 0 in U and X) |
| P9 | Later-fitting runs fail more | no (all four arms negative) | no (X only) | not read |

What this says about the Qwen findings:

- **Holds everywhere:** slot binding (a primitive never trained as a successor mostly cannot be written as one;
  47 to 85 points in every arm of every model except Gemma's pipe arm, 14 points) and the wording effect. Both
  also hold in the scratch model, so neither depends on pretrained knowledge of the words.
- **Weaker than in Qwen:** the trained-successor habit. It is still 45 to 89% of junction failures against
  about 8% by chance, but under the 70% line in most arms.
- **Qwen-specific:** L being worst in nearly every seed, the margin ordering, and the link to fitting speed.
- **P6 in SmolLM3 turns on a tie-break.** PREDICTIONS says "the saved layer nearest 0.75 of the way up" with
  every second layer saved. SmolLM3 has 37 layers, so 0.75 falls on layer 27, between the saved layers 26 and
  28. Layer 27 was fixed before unblinding and added to the run. Decoder right at the failed positions:

  | Layer | L (69 positions) | P (131 positions) |
  |---|---|---|
  | 22 to 24 (peak) | 0.93 to 0.97 | 0.85 to 0.86 |
  | 26 | 0.70 | 0.70 |
  | 27 (the frozen reading) | 0.57 | 0.49 |
  | 28 | 0.57 | 0.50 |
  | 36 (last) | 0.55 | 0.49 |

  At layer 26 the prediction would pass; at 27 it fails, and 27 stands. The underlying pattern (the described
  primitive is decodable mid-network and less so later) is visible in SmolLM3, but the drop comes earlier than
  in Qwen. Gemma has no such tie: 0.75 of its 35 falls at 26.25 and layer 26 was saved; arm X is 0.49 there
  (68 positions) and never above 0.60 at any layer.

## Across models (post hoc)

- Seeds share a world across models. No consistent world effect on Pair error is detectable with 8 worlds:
  Spearman between two models ranges from −0.48 to +0.55. In arm L the three pretrained pairs are all positive
  (+0.24, +0.55, +0.55); most negative values involve the scratch model.
- The same items do fail together more than chance in L and P (L, Qwen and Gemma: 93 items against 65
  expected; Qwen and SmolLM3: 85 against 48), often with the same wrong primitive. In U and X the counts are
  too small to say.

## Checked and clean

- Integrity: no problems in any of the 144 runs unblinded here (Qwen's 32 were checked earlier, also clean) (source hashes, package sets, config keys, test-file hashes,
  row counts, id joins, held-out positions).
- All 32 + 32 + 80 jobs have exactly one finished attempt.
- The exploratory scripts were frozen before unblinding and rechecked on Qwen: the edited cuts and probe
  scripts reproduce Qwen's numbers exactly, and all nine predictions come out "agrees" there.

## Not done

- **Mixed logistic model (PLAN).** Tried on Qwen with two fits; both are degenerate because several cells sit
  at 100% (Qwen U and P IID are 2,400 of 2,400). Kept as a record in `mixed_logit_20261212/`; no number from
  it is used. The per-seed log-odds check answers the question it was meant for.
- Field-name log-probabilities as a continuous outcome (primitive-name log-probabilities are in each
  `cuts.txt`, section 1).
- Hidden-state probes exist only for IID and Pair items at the final step.
- Inkling.

## Files

| What | Where |
|---|---|
| Per-model reports | `analysis/results/main_{qwen_gc_20261211-031733, rp_gemma_20261211-181122, rp_smollm3_20261211-181132, rp_scratch_20261211-181212}/report.md` |
| Decision rule | `decision.txt`, `decision.json` (this folder) |
| Log-odds check, cross-model cuts, secondary splits | `logit_check.txt`, `cross_model.txt`, `secondary_cuts.txt` (this folder) |
| Exploratory cuts, probes, prediction scores | `analysis/results/explore_{gemma, smollm3, scratch}_20261212/{cuts.txt, probes_*.jsonl, predictions.json}` |
| Qwen recheck of the edited scripts | `analysis/results/recheck_qwen_20261212/` |
| What was fixed before unblinding | STAGE0.md, "Analysis frozen before unblinding" |
