# Qwen3.5-2B-base, k2 main batch: exploratory pass over all saved data (2026-12-11)

Everything here is **post hoc, on one model, after its main scores were opened**. None of it enters PLAN.md's
decision rule. Numbers are from `cuts.txt` (script `analysis/explore_cuts.py`) and `probes_[ULXP].jsonl`
(`analysis/explore_probes.py`), built from the 32 finished runs of `configs/jobs/main_qwen_gc.json` by
`analysis/explore_build.py`. No model or tokenizer was loaded; nothing under `runs/` was changed.

Data read: every eval step's per-item rows and per-token arrays (target log-prob, entropy, top-20 ids and
log-probs, generated ids), `train_steps.jsonl`, `probes/final.npz`, the test items and `world.json`.
Not read: adapters, `final_state.pt`, per-module gradient norms (only the global norm was used).

## 1. A primitive is bound to the slots it was trained in (atomic-only split)

The 3 atomic-only primitives of each seed appear in training only alone, so only as a first step.

| Exact match % | U | L | X | P |
|---|---|---|---|---|
| atomic-only primitive is the first step (depth 2 / depth 3) | 99 / 97 | 93 / 85 | 83 / 83 | 93 / 86 |
| it is a later step (depth 2, pos 1 / depth 3, pos 1 / pos 2) | 38 / 27 / 22 | 10 / 5 / 3 | 19 / 7 / 11 | 40 / 38 / 40 |

- First beats later in every arm in every seed (32 of 32 runs).
- After a correctly written atomic-only first step, the next step is right 97 to 99.8% of the time in every arm.
  So a primitive never seen as a predecessor works as one; a primitive never seen as a successor mostly cannot
  be written as one.
- When it fails in a later slot the model writes a different primitive of the same kind: same function family
  in 80% (U), 74% (X), 63% (L), 56% (P) of substitutions, against 20% for a random other primitive. Most common:
  rotr→rotl, double→square, drop_last→drop_first, even_pos→keep_even, last3→take3. It never writes another
  atomic-only primitive (0 of 2,607).
- Teacher-forced probability of the atomic-only primitive in a later slot: U 0.26, P 0.36, X 0.15, L 0.06, flat
  from step 160 to 800.
- This is the one split where the closed interface U clearly fails, and the slot effect (about 60 to 90 points)
  is far larger than any difference between arms.

## 2. Held-out junction failures are a learned successor habit, strongest when the wording is close

- 91% (L), 90% (P), 76% (X), 75% (U, 8 items) of held-out junction failures write a primitive that followed the
  previous one in training (each primitive has 2 trained successors of 26 possible).
- It is a property of the held-out pair, within a seed: when a pair's depth-2 item fails, its depth-3 item fails
  66% of the time in L against 10% when the depth-2 item passed (higher in 6 of the 6 seeds with at least 5
  depth-2 failures); P 77% against 4% (2 seeds qualify). Within-seed correlation of the two margins: 0.67 (U),
  0.75 (L), 0.71 (X), 0.73 (P).
- Wording: when the target step's phrase shares more than 0.3 of its content words with a trained successor's
  phrase, failure is 41% against 14 to 19% in L, 14% against 4 to 8% in P, 7% against 1 to 3% in X. The sign
  holds in 8 of 8 seeds in L, 6 of 8 in P (2 zero), 4 of 8 in X (3 zero, 1 reversed). Of the two trained successors the model writes the
  one closer in wording 68% (L), 76% (P), 75% (X) of the time.
- No effect of: phrasing index, junction position, or which trained pair was more frequent in training.
- The arms fail on overlapping items (L and P together 55 against 30 expected, L and X 31 against 15, X and P 16
  against 5), usually with the same wrong primitive, but seed-level failure rates are not shared across arms
  (Spearman L–X −0.05, L–P 0.06). The seed fixes the names, the junction graph, the data order and the LoRA
  initialisation at once, so the saved runs cannot say which of these makes a run prone to the habit.

## 3. The habit acts late in the network (hidden-state probes; small samples)

Per run: 100 IID and 100 Pair items, final step. A 27-class linear decoder (PCA-64 + logistic regression) of the
next primitive is fitted on the IID items' later-step positions and applied to the Pair items' held-out junction.
A decoder that reads the previous primitive must be wrong there. Shuffled-label control: 3 to 5%.

- Layers 2 to 10: 1 to 12% right at held-out junctions, and 70 to 87% of the decoder's errors are trained
  successors, so early layers carry the previous primitive, not the described one.
- Layers 16 to 22: 86 to 90% right in every arm (the same as at trained junctions, 89%). That is the decoder's
  ceiling: only 78 to 99% of held-out targets (mean 91%) are among the classes the IID items give it.
- At the positions where the model itself wrote the wrong primitive: L 163 positions, decoder right 86% at layer
  18 (per seed with at least 16 failures: 82, 84, 92, 90, 94, 81%) and 56% at layer 24; P 39 positions, 90% then
  69%; X 10 positions, 8 of 10 at both.
- So in most failures the described primitive is linearly present two-thirds of the way up, and is displaced in
  the last layers. Limits: the decoder is fitted on IID positions; one checkpoint; 100 Pair items per run.
- A linear probe for "this junction is new" (held-out against trained junctions, grouped 5-fold) is at chance in
  every arm and layer (0.49 to 0.55, control 0.48 to 0.52).

## 4. Suggestive only: U holds a larger margin than X at held-out junctions, although accuracy is at ceiling

Margin = log-prob of the target primitive minus the better trained successor, at the junction (nats). A
competitor outside the saved top 20 is given the 20th value, so the margin is then a lower bound.

| Held-out junction | U | L | X | P |
|---|---|---|---|---|
| median margin | 13.8 | 5.7 | 11.6 | 9.3 |
| share of positions that are bounds | 40% | 7% | 29% | 12% |

- U's median is above X's in 7 of 8 seeds (differences +0.7, +4.6, +0.0, −0.4, +1.8, +3.1, +2.1, +5.6 nats).
- At trained junctions the medians are 15 to 16 nats in every arm, but 64% of U's and X's positions there are
  bounds, so those are the top-20 floor and not a measured margin.
- Two seed-level versions of PLAN's contrasts were tried on these. On the measure PLAN names (log-prob of the
  primitive name, IID minus held-out) closure X − U is +0.06 [−0.01, +0.14], p 0.055: the interval includes
  zero. On the median-margin gap it is +1.80 [+0.27, +3.33], p 0.031, but that one leans on the bounded IID
  medians. Wiring and vocabulary keep the signs they have in accuracy on both.
- The ordering U > X > P > L is already there at step 160 and all four rise slowly and in parallel after it.

## 5. Depth failures are early stopping, and P does not stop (depth split)

- Exact match at depth 4 to 8: P 83.5, U 69.5, X 39.5, L 31.6.
- U, L and X mostly stop early with a correct prefix (18%, 49%, 36% of items; P 2%). Teacher-forced probability
  of stopping before the 4th step: U 0.01, L 0.13, X 0.09, P 0.00; before the 8th: 0.67, 0.93, 0.77, 0.15.
- Once the stop is set aside the arms are alike: given that the model continues, the probability of the correct
  8th primitive is 0.78 (U), 0.74 (X), 0.71 (L), and 0.81 in P. So the depth differences are about when to stop,
  not about losing track of the steps.
- Checked and absent: the models do not preferentially drop steps that happen to be redundant (deleting them
  leaves all 16 outputs unchanged): 4.0% against 4.2% in U, same in the other arms.

## 6. Weakest item: runs that fit later may be more prone to the habit

- Loss is under 0.01 by step 50 (U), 56 (X), 63 (L), 68 (P) of an 80-step first epoch.
- Within an arm, held-out failure rises with the loss still left in steps 41 to 80: Spearman over 8 seeds 0.40
  (L), 0.66 (X), 0.68 (P). L's two clean seeds (3, 5) have loss 0.033 to 0.034 there, the other six 0.062 to 0.082.
- Against it: six early-training numbers were tried and this is the best; n is 8 per arm; and seeds 0, 1 and 6
  are late in both L and P while failure rates are uncorrelated across arms.
- The earliest eval is step 160, when every number above is already within a point or two of final. The saved
  grid cannot show when the habit forms.

## 7. Arm X: the return field on A>B>A chains

- On chains that return to their first primitive, X returns the middle primitive's output field in 17 of 133
  IID items and 5 of 74 Pair items, and never on other chains (0 of 4,593). Seeds 1 and 2 carry most of it
  (mean probability of the right field 0.63 and 0.52; five seeds at 0.95 or more).

## What the saved data cannot answer

1. When the successor habit forms (no eval or adapter before step 160).
2. Whether a run's proneness comes from the world (names, graph) or from initialisation and data order.
3. Why L is the worst arm. My conjecture, untested: L ends every line with the primitive's own output field, a
   third token that identifies the previous primitive right before the next name.
4. Hidden states for the atomic-only and depth items (probes cover IID and Pair only, final step only).
