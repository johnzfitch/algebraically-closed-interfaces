# Predictions for the other models, written from Qwen's exploratory pass

Written 2026-12-11 about 13:00 UTC, after the Qwen main scores and raw data were read and **before any Pair,
depth, atomic-only or probe result of Gemma, SmolLM3, the scratch model or Inkling was opened** (Gemma 7 of 32,
SmolLM3 9 of 32 and scratch 32 of 80 main runs were finished on the pods; none was read).

These do not change PLAN.md's decision rule. They turn Qwen's post hoc patterns
(`analysis/results/explore_qwen_20261211/FINDINGS.md`) into statements the other models can fail.

Scripts, as run on Qwen (sha256):

- `analysis/analyze_main.py` 024d8acdf5930d29abeb4dfecd5fdb87721fb05c2f4413f2ac478c5376ea712f
- `analysis/explore_build.py` d38896b1578032fa1fac1fecb46bd1cc147cf6bbd16aa7a4453bbb94862cab2c
- `analysis/explore_load.py` 310009bddb19a6bfc37ec1065de68be573a601879dc45f2c7e28fd8a8c7b8bb2
- `analysis/explore_cuts.py` 3fe4f31767bceed0efbd4f15a979b3a071966f49c761840ffc59de4ed1bd4011
- `analysis/explore_probes.py` c706e0196c19347ed59431ddb4d8633be71d949b58194285ed1aeeb009368891

Known adjustments that will be needed and are stated now: the training-speed windows in `explore_cuts.py` are in
absolute steps for Qwen's 80-step epoch; for another model the window is "second half of the first epoch". The
probe layers are every second layer up to the last; "two-thirds depth" means the saved layer nearest 0.75 of the
way up. Inkling has no hidden states and no top-20 at every position, so P5 and P6 do not apply to it.

Each prediction is for each pretrained model that passes the gate; a model counts as agreeing only if the stated
condition holds. The thresholds were set so that Qwen itself meets every one of them; they are looser than
Qwen's own numbers. "k of 8 seeds" means that proportion of the model's seeds (the scratch model has 20: 7 of 8
reads as at least 18 of 20, 6 of 8 as at least 15 of 20).

| # | Prediction | Agrees if |
|---|---|---|
| P1 | Slot binding: an atomic-only primitive is written when first and not when later | In every arm, exact match with the atomic-only primitive first is above later positions in at least 7 of 8 seeds, and by at least 30 points on the mean over seeds |
| P2 | Later-slot substitutions are same-kind primitives | Same-family share of substitutions at least 0.45 in every arm (random: 0.20), and under 2% are another atomic-only primitive |
| P3 | Held-out junction failures are trained successors | In every arm with at least 30 failures, at least 70% write a trained successor of the previous primitive |
| P4 | Wording raises the failure rate | In every arm with at least 30 failures, failure is higher at word overlap above 0.3 than at or below it, in more seeds than the reverse |
| P5 | Margin ordering at held-out junctions | Held-out median margin U > X and X > L, each in at least 6 of 8 seeds |
| P6 | The described primitive is present before the last layers when the model fails | In any arm with at least 50 failed held-out positions in the probe set, the IID-fitted decoder is right on at least 60% of them at the layer nearest 0.75 depth, and lower at the last layer |
| P7 | L has the largest Pair gap | Gap L > gap X in at least 6 of 8 seeds (wiring effect negative) |
| P8 | The pipe arm is worse at junctions and better at length | Depth exact match P > U > X, and gap P > gap U |
| P9 | Later-fitting runs fail more | Within-arm Spearman between loss in the second half of epoch 1 and held-out failure positive in at least 2 of the 3 arms L, X, P |

The scratch model is read against P1, P3, P5, P7 and P8 only (it has no pretrained knowledge of the wording, so
P2 and P4 are expected to fail there, which is itself informative).
