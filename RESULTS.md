# Results: batch A (coverage k2)

Four models were trained in four interface arms, 176 runs in all (8 seeds per pretrained model, 20 for the
scratch model). Every number here comes from a script in
`analysis/` reading the saved per-item outputs; the full report, with every caveat, is
[`analysis/results/decision_20261212/REPORT.md`](analysis/results/decision_20261212/REPORT.md). The design and
the decision rule are in [`docs/PLAN.md`](docs/PLAN.md) and were fixed before any main run.

Inkling 2 Mini (a looped mixture-of-experts transformer, trained through Tinker) has passed calibration; its
main batch has not yet run. It cannot change the verdict below, and will be reported separately.

## Verdict under the pre-specified rule: inconclusive, close to null

The **closure effect** is how much larger the generalization gap is in the bespoke-crossing arm (X) than in the
uniform arm (U). The gap is IID accuracy minus held-out-pair accuracy.

| Model | Seeds | Gap U | Gap L | Gap X | Gap P | Closure X − U | Wiring X − L | Vocabulary L − U | Brevity P − U |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-2B-Base | 8 | 0.3 | 18.3 | 1.9 | 6.1 | +1.5 [−1.4, +4.5] | −16.4 [−28.1, −4.6] | +17.9 [+5.2, +30.7] | +5.8 [+1.3, +10.3] |
| Gemma 4 E2B | 8 | 3.2 | 10.0 | 7.4 | 4.0 | +4.1 [−1.4, +9.7] | −2.6 [−11.1, +5.9] | +6.8 [−3.1, +16.6] | +0.7 [−6.1, +7.5] |
| SmolLM3-3B-Base | 8 | 1.3 | 8.8 | 5.6 | 15.5 | +4.3 [−1.6, +10.2] | −3.2 [−15.3, +8.9] | +7.5 [−2.4, +17.4] | +14.2 [+3.5, +24.9] |
| From-scratch 7.5M (exposure control) | 20 | 1.3 | 3.2 | 1.6 | 19.8 | +0.3 [−0.6, +1.1] | −1.6 [−2.9, −0.3] | +1.9 [+0.7, +3.0] | +18.4 [+13.0, +23.8] |

All values are percentage points of exact program match. Brackets are 95% t-intervals over seeds, and each seed
is one paired difference. Exact sign-flip p-values are in the full report.

- **No support.** The rule needs a closure effect of at least 10 points with an interval above zero, in all
  three pretrained models. None comes close.
- **Not the pre-stated null either.** A null needs every model under 5 points with its interval inside ±10.
  Qwen and Gemma qualify; SmolLM3's upper limit is +10.17.
- The plan predicted this outcome before the main run, from a pilot.
- **Gate:** every model passes on arm means (at least 95% on atomic and IID). Gemma has one run under 95%
  (X seed 5, IID 92.3%). The plan did not say whether the gate applies per seed; the verdict is the same under
  either reading.

## What the arms did

- **The closed interface (U) generalizes best in every model.** Its held-out-pair error is 0.3 to 3.6%.
- **On this split, the cost in X is not junction wiring.** The control arm L has X's per-primitive field names but no
  cross-step dependency, and L's gap is larger than X's in every model (on the mean over seeds; the
  difference is significant in Qwen and the scratch model, and within noise in Gemma and SmolLM3). On this split,
  the per-primitive vocabulary accounts for more of the gap than the wiring does.
- **The closure effect is small.** Pooled over the three pretrained models, with the shared world
  seed as the unit (post hoc), it is +3.3 points [+0.8, +5.8], positive in 7 of 8 seeds. That is a third of the
  bar the plan set for "substantial".
- **Brevity hurts.** The bare-pipe arm P, the shortest syntax, has a larger gap than U in Qwen, SmolLM3 and the
  scratch model (all 20 seeds), but not in Gemma. Pooled over the pretrained models: +6.9 [+1.4, +12.4].
- Every contrast that is not near zero keeps its sign on the log-odds scale, so the pattern is not an artifact
  of accuracies near 100% (`logit_check.txt`).

## Where the wiring cost does show up (exploratory)

The atomic-only split holds out three primitives that appear in training only on their own. When one of them is
the *first* step, the next step is the first time that primitive is ever a predecessor. In X, that step has to
name the primitive's output field.

| Atomic-only primitive first, exact match % | U | L | X |
|---|---|---|---|
| Qwen | 97.9 | 89.1 | 83.3 |
| Gemma | 90.5 | 91.3 | 51.4 |
| SmolLM3 | 94.1 | 96.5 | 82.8 |
| Scratch | 81.6 | 81.7 | 77.8 |

- In the pretrained models, U and L are about 20 points above X here (U − X +21.6 [+9.8, +33.5], 8 of 8 seeds).
- This is the pattern the plan describes as support for the wiring account.
- Most of X's failures here (63 of 96 in Qwen, 212 of 280 in Gemma, 53 of 99 in SmolLM3) are a wrong
  *previous-output field*, at exactly that step. The next primitive's *name* is right 95 to 99% of the time.
- So wiring breaks when a primitive is new **as a predecessor**, not when a pair of familiar primitives is new.
- This was found after unblinding, on a secondary split. It is a hypothesis for a follow-up, not a result of
  this experiment.

## Mechanism (exploratory, from the saved log-probabilities and hidden states)

- **Held-out junction failures are a learned successor habit.** At an unseen junction the model usually writes
  a primitive that followed the previous one in training: 45 to 91% of failures, depending on model and arm,
  against about 8% by chance.
  This is more likely when the step's wording is close to a trained successor's.
- **Slot binding.** A primitive never trained as a successor mostly cannot be written as one. Accuracy drops 47
  to 85 points from the first slot to later slots in every model and arm, except Gemma's pipe arm (14 points).
- **Probes.** In Qwen's arm L, a linear probe recovers the described primitive three-quarters of the way up the
  network at 86% of failed held-out positions, and at 56% in the last layer. SmolLM3 shows the same pattern peaking
  earlier (layers 22 to 24); in Gemma it is weaker.
- **Predictions did not replicate.** Nine predictions were written from Qwen's data before the other models
  were opened. Gemma met 2 and SmolLM3 met 4. Slot binding and the wording effect replicate; the rest look
  specific to Qwen. The full table is in the report.

## Process checks

- **Integrity.** All 176 main runs pass the analysis checks: one finished attempt per job, matching source hashes,
  package sets, test files, row counts and id joins.
- **Blinding.** The analysis scripts and reading rules were hash-recorded in `docs/STAGE0.md` before any
  Gemma, SmolLM3 or scratch score was opened. Every later script is labelled post hoc.
- **Transfer from Runpod.** The 157 GB of Runpod output was copied back and verified file by file against a
  sha256 manifest before the volume was deleted.
- **What PLAN asked for and did not get.** PLAN asked for a mixed logistic model. It could not be fitted: several
  cells sit at exactly 100%, and both fitting methods degenerate. That attempt is kept and labelled; its output
  is not used.
