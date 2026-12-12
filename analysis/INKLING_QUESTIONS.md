# Inkling 2 Mini: architecture questions, written before any Inkling main score

Written 2026-12-12, about 04:08 UTC. At this time no Inkling main run exists (`runs/exp1/main/inkling-2-mini/` is
absent), so no Inkling main score has been seen. Calibration (atomic and IID only) is the only Inkling data that
has been read.

This file adds descriptive questions. It does not change PLAN.md's decision rule or the predictions in
`PREDICTIONS_from_qwen.md`. Inkling cannot change the PLAN verdict (inconclusive), and that is not why it runs.
It runs because it is the only looped model in the study.

## The architecture

Thinking Machines' description (https://thinkingmachines.ai/news/inkling-2-mini/ and the Hugging Face model card,
both read 2026-12-12):

- 24 stored layers in four blocks of six. The middle 12 layers run three times per token with shared weights,
  which gives 48 layer applications per token.
- Each later pass receives a gated message from the previous pass.
- The model is a mixture of experts: 26.4B parameters in total, 3.4B active, and about 5.4B weight activations
  per token once looping is counted.
- The number of passes is fixed. Reasoning effort 0 does not turn the loop off.

The other three pretrained models (Qwen3.5-2B, Gemma 4 E2B, SmolLM3-3B) are ordinary non-looped base checkpoints.
Inkling is also a chat model trained with a different recipe and on a different service. A difference between
Inkling and the others is therefore a difference between model families, and looping is one candidate cause
among several.

## How it is compared

- **Within Inkling.** The same contrasts as every other model: closure, wiring, vocabulary and brevity, with
  seed-level t-intervals and exact sign-flip tests over the 8 worlds.
  - Inkling is reported twice: on all answers, and on answers with no visible reasoning text, with the size of
    each subset (PLAN).
- **Against the other pretrained models.** For each shared world seed: the Inkling value minus the mean of the
  three open pretrained models. These are 8 paired differences, reported as a mean, t-interval and sign count.
  - There is one looped model, so this describes this model, not looped models in general.

## The three questions

The baseline values below come from the three open pretrained models. They were computed by the independent
audit (`analysis/audit_20261212/architecture.py`, output
`scratch/report_audit_20261212/architecture_20261212T040342166335Z/summary.csv`) after those models were
unblinded. The metrics were designed after seeing those results, so they are exploratory for every model,
Inkling included.

1. **Does extra computation per token reduce the cost of a shorter interface?**
   - The measure is the P-minus-U difference in the next-name error gap at held-out junctions, given the
     correct prefix. It is reported in points, alongside the whole-program brevity contrast.
   - Baseline: Qwen +5.83, Gemma +0.52, SmolLM3 +13.96; mean of the three +6.77 [+1.28, +12.27].
   - Hypothesis stated now: Inkling's value is below the open-model mean in most of the 8 worlds.
   - The same comparison is made for the absolute P and U rates and for the share of errors that write a
     trained successor. This guards against a ceiling: a small penalty from two weak arms means something
     different from a small penalty from two strong ones.
2. **Does a learned interface transfer to a new structural role?**
   - The measure is the X-minus-L excess loss (nats) on the output field when an atomic-only primitive is first
     used as a predecessor. It is measured against that primitive's standalone atomic return in the same world
     and arm, and against ordinary held-out pairs.
   - Baseline: positive in 8 of 8 worlds in each of the three open models. Mean excess loss: Qwen 0.41,
     Gemma 3.35, SmolLM3 0.33.
   - Hypothesis stated now: it is also positive in most Inkling worlds. Repeated passes have no obvious reason
     to remove a role-specific association.
   - Reported with the rate of that specific field error over all first-position atomic-only items, and with
     absolute accuracy on that split.
3. **Does looping change how accuracy falls with program length?**
   - Exact match by depth (4 to 8) in each arm.
   - Failure classes by depth: stopping early, wrong primitive, wrong field.
   - The question is whether P or U loses less per extra step than in the open models.
   - No direction is stated. In this task the model writes the program but never computes the intermediate
     values, so a depth effect concerns generating a long program from instructions, not multi-step reasoning.

## Not in scope here

Two later experiments would give stronger evidence about looping:

- **Inkling 2 Mini Base.** Same architecture as the chat model, but trained with plain completion. It removes
  the chat-versus-base difference.
- **TML-d24-varloop-research.** Trained with one to five passes. Changing only the pass count at evaluation,
  with weights fixed, would be a direct intervention on depth.

Each would need its own plan, calibration and gate.
