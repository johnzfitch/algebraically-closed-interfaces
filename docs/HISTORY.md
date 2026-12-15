# How the results were reached

*Zack Fitch · 12 December 2026 · Updated 15 December 2026*

I started with a question about the interfaces we give language models. If I want a model to use two familiar
operations together for the first time, how much does it matter whether every operation reads and writes the same
kind of slot, so that any output can be the next input? I wanted a small experiment with a clear answer and more
than one open-weight model.

This is a retrospective account of my decisions, drawn from the project sessions and the
[lab notebook](STAGE0.md). The [plan and its change history](PLAN.md?plain=1#L500-L534) give the rules in
effect at each stage. The [division of work](../README.md#12-use-of-ai) covers the code, analysis and writing.

## 8 December · What to vary

I chose ordered instructions in English, fine-tuning with LoRA and a second comparison against a model trained
from scratch. The instructions specify every operation. A model that fails can therefore be wrong about how to
write down a chain even when the prompt supplies its order. I also asked to include Inkling 2 Mini through
Tinker.

I brought two rounds of Gemini review into the design. One useful objection was that the bespoke interface
introduces both more field names and a dependency between calls. The local arm, L, gives the learner the same
additional names while moving the output field back to its producer. The reviews also informed how we balanced
examples, tested the three operations seen only in isolation, and used worlds as the replication unit. I
approved the design with 30 operations and base checkpoints for the local pretrained models.

## 8 December · A likely null was worth measuring

The high-coverage pilot was near ceiling. I chose to reduce the number of trained successors. At two successors
per operation, the [three Qwen pilot gaps in X](STAGE0.md?plain=1#L79-L95) were **8.7, 17.6 and 0.3 points**.
That is a large spread. Even before subtracting the U gap, the mean was only 8.9 points. The support threshold
for the difference was ten.

I could have stopped, changed the bespoke interface or opened the U pilot to see how the contrast looked. I
chose to go ahead at k2, record a likely null and leave the U comparison for the planned study.
**I wanted to measure how small the effect was.** That is my reason for continuing, recalled here after the
study. The contemporaneous [decision record](PLAN.md?plain=1#L524-L531) fixes the coverage, arms and
expectation.

This choice gave a matched estimate at one sparsity level. It left the dependence on coverage open. Eight
worlds per pretrained family also left room for an inconclusive result if the interval was wide. That is what
happened.

## 10 December · What counted as a failed control

The first scratch settings struggled to clear the calibration gate. I specified what to do if none of the
learning rates passed at 500 base examples. Repeat the sweep at 1,000 and then, if necessary, 2,000 before
declaring failure. I declined an early look at the main scores. The [size rule](PLAN.md?plain=1#L422-L432) was
recorded before that sweep. All three rates failed at 500. The smallest rate, 0.0003,
[passed at 1,000](../calib/decision_calib_scratch_lr3e-4_n1000_20261211-033150.json).

I also questioned the time per Tinker step and asked for a discrepancy check before using a pipelined trainer.
I arranged storage for the final training states. The [trainer comparison](STAGE0.md) later exposed a
difference in Python's global random state even between repeats of the original trainer. I accepted the
decision to proceed with that departure recorded.

## 11 December · A platform decision and a second look at the data

I chose to move the remaining work to Runpod after the Qwen block, keeping each model on a single platform. The
launch gates passed. A separate [platform comparison](STAGE0.md?plain=1#L416-L437) failed its numerical
criteria for Gemma and SmolLM3. I accepted the differences and authorized stopping the repeat calibrations. We
therefore relied on the original calibration without meeting the planned cross-platform test. I required a
local copy and verification of the completed results before releasing the remote storage.

After opening Qwen I asked to go back to the raw data. I had asked earlier how two calibration failures in X
differed. Now we had generated programs, token scores and hidden states from the main runs. Those records let
us ask which word went wrong, which operation the model substituted, and how a readout trained on familiar
pairs behaved at an unfamiliar junction.

Claude Code examined those records and wrote [nine predictions from Qwen](../analysis/PREDICTIONS_from_qwen.md)
before the remaining main results were opened. The thresholds were chosen to fit Qwen. Gemma met two, SmolLM3
four. The distinction between a visible trend and a passed prediction matters here. For instance, Gemma did
better when a new operation came first, but the pipe arm missed both parts of the specified position test.

## 12 December · What would a fourth model tell us?

I authorized the remaining Batch A analysis and asked Codex to check the report against the retained data. The
reanalysis recovered the primary verdict. Going back to the outputs also gave us a way to show
[one failure in full](../analysis/review/example.json) and to count the same error in two different test sets.

At that point no Inkling result could move the study across either decision boundary. I chose to run it because
it was the only looped transformer in the group. One of the resulting questions concerns the short pipe format.
Does the penalty for leaving fewer tokens between calls look different in a model that applies the same
internal layers several times per token?

I kept the scope to the model already in the plan. The
[architecture questions](../analysis/INKLING_QUESTIONS.md) were written before the first main run, using
measures developed after Batch A. A comparison between these families can motivate a later intervention on loop
count. This study leaves that intervention open.

## 15 December · A second reading of the Inkling results

After the first analysis, I asked for a fresh reading of the results. I did not want the readings written
down in advance to bias how we interpreted the data. I also asked for the Inkling tables and figures to be
updated and for the changes to go in a separate pull request.

The [advance table](../analysis/INKLING_OUTCOMES.md) suggested that a lower average field cost could mean
easier transfer to a new role. In the [model-by-model comparison](../RESULTS.md#post-hoc-model-by-model),
Gemma's cost was much higher than the others. The comparisons with Qwen and SmolLM3 were too imprecise to
settle the direction. The note reports the original prediction, its outcome and the later breakdown
separately.

I then asked Codex to review the pull request. That check went back to the saved replies, including the
[programs with eight calls](../analysis/review/inkling/README.md). The counts of substitutions, the
comparison at fixed length with one held-out pair and the checks of message boundaries came after
unblinding.
