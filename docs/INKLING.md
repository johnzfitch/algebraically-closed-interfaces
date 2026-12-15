# Reading the Inkling comparison

**12 December 2026 · Reporting note for an open question**

> [!NOTE]
> Results added 15 December 2026. See [the research note](../README.md#8-the-looped-model),
> [the detailed comparisons](../RESULTS.md#inkling-2-mini) and the
> [reply audit](../analysis/review/inkling/README.md). The text below is unchanged.

The [questions](../analysis/INKLING_QUESTIONS.md) and [outcome table](../analysis/INKLING_OUTCOMES.md) were
recorded before the Inkling main batch started. The [comparison program](../analysis/inkling_compare.py) was
recorded after launch and before the first main run finished, according to the [lab notebook](STAGE0.md). This
note was written later, without consulting any Inkling main output. It clarifies what a future report can
infer. The three original artifacts and [PLAN](PLAN.md?plain=1#L241-L264) retain their recorded content.

## Training and retention

The scheduled comparison uses four arms, eight shared worlds and the 2,000-row calibration choice, with 555
additional standalone examples. The [pipelined trainer](../src/algenv/train_tinker_pipe.py) uses rank-16 LoRA
on attention and MLP weights with the output projection from hidden states to vocabulary logits left fixed. It
uses chat messages at reasoning effort zero. That setting does not guarantee the absence of visible reasoning.

One pre-stated trainer check failed as written. The final Python global random state differed between runs,
including repeats of the old trainer. The notebook attributes this to SDK activity and records agreement on the
training RNGs. I accepted this exception. The service retains the final optimizer state. Local downloads
include the adapter and target scores, with no hidden-state probes, full-vocabulary log normalizers or entropy.
There is no direct counterpart to the local probe comparison.

## What to report

Use the eight shared worlds. For each measurement, compute the mean of Qwen, Gemma and SmolLM3 **within** each
world, then subtract that mean from Inkling in that world. Carry the eight paired differences forward. Report
the individual values, mean, 95% paired t interval, positive / negative / tied counts and the exact sign-flip
p-value. Give the within-Inkling results alongside the differences.

The first two questions use two distinct summaries. Read “most” as at least five of eight worlds in the
specified strict direction. The frozen questions say only “most”. This threshold was added here, after they
were recorded and before any Inkling main score was read. Keep ties in the denominator. A majority can occur even if a few large differences
pull the mean the other way.

| Question | Original directional prediction | Separate comparison with the three families |
|---|---|---|
| Q1 · Pipe format | Inkling's next-name P − U penalty is **below** the three-family mean in most worlds. Count negative paired differences. | How large is the paired difference in points? Show P and U separately on both splits, the whole-program contrast and the fraction of wrong names that are trained successors. Two weak arms can also yield a small penalty. |
| Q2 · Field reuse | The adjusted X − L field loss is **positive within Inkling** in most worlds. Count positive Inkling values. | How much higher or lower is that cost than the three-family mean? Show both underlying losses, exact match and the fraction of all relevant answers with the field error. A positive cost can also be smaller than the comparison mean. |
| Q3 · Length | No directional prediction. | For each arm show exact match and first-error counts separately at depths 4, 5, 6, 7 and 8 on the Depth split. Show each adjacent change in percentage points within world for P and U. Keep the full curve. The frozen script defines no single slope. |

For Q1 use the error rate under a correct prefix at the held-out Pair junction minus the rate at both IID
junctions. For Q2 use the [matched-output definition](../analysis/review/README.md#matching-a-field). The
primary Q2 cut pools two- and three-call atomic-only-first programs. Display the three-call restriction
separately. For Q3 a “stop” in the [program classifier](../src/algenv/programs.py#L212-L229) means the program
parsed and contained fewer calls than requested. A longer parsed answer is counted separately. Unparseable
answers stay in their own category. These labels alone do not say whether generation hit its token limit.

**Precision matters.** The outcome table calls an interval containing zero “comparable”. In this note that
means the difference is unresolved at this precision. An interval spanning zero can include scientifically
important effects in either direction. There is no equivalence margin in the design. Assess persistence of a
cost using the estimates within Inkling. The family comparison cannot by itself establish persistence.

## Two populations need two checks

PLAN asks for the final assistant program on all replies and on replies with no visible reasoning. The frozen
code supplies useful evidence toward that goal, with limits.

- [The scorer](../src/algenv/evaluate.py#L122-L161) strips a matching initial token prefix, decodes the remaining body and retains the generated IDs. It does not select the final program from an arbitrary sequence of messages.
- [The comparison program](../analysis/inkling_compare.py) uses the first two target tokens as a **header match** for the restricted Q1 and Q2 analyses. It filters the chain rows while retaining the matched standalone reference. Its final depth table uses all answers. Its calibration check covers Atomic and IID.
- [Synthetic tests](../tests/test_inkling_reporting.py) exercise the actual scoring and selection functions. An answer with another message after the expected header is selected. A correct program missing the header can score as exact and fall outside the subset. An answer with a preceding message can end in a correct program yet score as wrong. These are constructed examples. They give no estimate of prevalence in model outputs.

After authorized unblinding, keep the original outputs and both frozen analyses. For every world, arm and
split, tabulate total replies, header matches, replies with visible reasoning, replies without it,
multi-message replies and unresolved parses. Reconcile the meaning of the first two tokens with the actual
renderer. Score the **final message** separately when needed and report any changes to exact match and
first-error labels. Give all-output and verified no-visible-reasoning counts and estimates for every question,
including depth. Where verification is impossible, label the proxy and the missing comparison explicitly. An
empty subset supplies no estimate. Do not replace it with zero or quietly change the number of paired worlds.

## The primary decision stays separate

[decision_rule.py](../analysis/decision_rule.py) counts only the three Batch A pretrained families. Appending a fourth path to that command does not implement the four-family rule. If Inkling finishes, record its own gate and [per-model criteria](../analysis/analyze_main.py), then apply the four-family rule explicitly.

| Completed Inkling status | Consequence under PLAN v5 |
|---|---|
| Incomplete or fails the primary gate | The three Batch A families retain the inconclusive verdict. |
| Gated and meets all support criteria | At most one of the required three families qualifies. SmolLM3 still prevents the null. |
| Gated and falls short of support | No family qualifies for support. SmolLM3 still prevents the null. |

The separate nine-item atomic-only gate governs interpretation of that split. A family that fails basic
accuracy cannot supply the planned generalization comparison.

## Architectural scope

The middle twelve layers of [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) run three times
per token. [Goodfire's analysis](https://www.goodfire.com/research/interpreting-inkling-2-mini/) examines
information flow through those passes. This study instead varies the program format externally and observes
behavior. Inkling is also a chat checkpoint, uses expert routing and differs in scale, training and execution
service. A fixed-weight intervention on pass count would be a different experiment. The original questions
leave it outside this study.
