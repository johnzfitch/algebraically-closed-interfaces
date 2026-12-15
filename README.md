# Do closed interfaces help language models compose unfamiliar programs?

**Zack Fitch** · 12 December 2026 · Research note · Inkling results added 15 December 2026

[Results and corrections](RESULTS.md) · [Check the evidence](#11-reproducing) · [Plan](docs/PLAN.md) · [Lab notebook](docs/STAGE0.md) · [Research decisions](docs/HISTORY.md)

In a **closed** interface, every operation reads and writes the same kind of slot, much as an algebra's
operations take and return elements of one set. Any output can be the next input, and each step can be written
without looking at its neighbours. In a **bespoke** interface, every operation has its own input and output
fields. Chaining two of them means wiring one's output field into the other's input, so the text at the
junction depends on both.

Suppose a model has learned to sort a list and to compute a running total but has never seen one follow the
other. Will it write that chain more reliably if the interface is closed?

**The verdict under the pre-specified rule is inconclusive.** Compared with the bespoke interface, the closed
one reduced the mean generalization gap by **1.5, 4.1 and 4.3 percentage points** in Qwen, Gemma and
SmolLM3, and all three 95% intervals included zero. In [Inkling 2 Mini](#8-the-looped-model), the only
looped transformer, the reduction was **16.2 points [6.3, 26.0]**. On this test, moving each output name
next to the operation that produces it recovered just **0.3 points [−11.0, +11.6]** of that. A positive
verdict needed a substantial benefit, traceable to that placement, in at least three models.

After unblinding, the raw answers showed a more specific failure. Qwen correctly returned `ribet` when asked
to sort a list. When the next operation needed that result, Qwen changed one word.

```text
Expected    morab ( kusiv : @ . ribet )
Generated   morab ( kusiv : @ . welad )
```

The substituted field belongs to an operation that preceded `morab` **55 times** in training.
[Inspect the whole program](analysis/review/example.json) or
[see how often this happened](#5-a-field-in-a-new-role).

<details>
<summary>Contents</summary>

1. [Question](#1-question)
2. [Design](#2-design)
3. [Models and training](#3-models-and-training)
4. [Primary result](#4-primary-result)
5. [A field in a new role](#5-a-field-in-a-new-role)
6. [What a probe can recover](#6-what-a-probe-can-recover)
7. [Predictions from Qwen](#7-predictions-from-qwen)
8. [The looped model](#8-the-looped-model)
9. [Limitations](#9-limitations)
10. [How the study was run](#10-how-the-study-was-run)
11. [Reproducing](#11-reproducing)
12. [Use of AI](#12-use-of-ai)

</details>

## 1. Question

I wanted to test whether the design of a tool interface changes how well a model combines familiar operations.
Each task is an English instruction that lists the steps in order, so the model does not have to plan the
computation. It writes a program and never sees the intermediate list values.

The pilot suggested that a ten-point effect was unlikely. I ran the comparison anyway, because **I wanted to
measure how small the effect was**. I kept the ten-point threshold and trained at a single level of coverage,
so this study cannot say how the effect changes with coverage.
[The pilot figures and the alternatives I considered](docs/HISTORY.md#8-december--a-likely-null-was-worth-measuring)
explain that decision.

[SCAN](https://proceedings.mlr.press/v80/lake18a.html) and [COGS](https://aclanthology.org/2020.emnlp-main.731/) ask how models recombine familiar elements in unfamiliar structures. [Herzig and colleagues](https://arxiv.org/abs/2104.07478) show that the target representation can affect generalization in semantic parsing. Here each English prompt has one underlying program, written four ways. Three of the four use the same number of tokens, so field names and their placement can be compared without changing program length.

## 2. Design

The experiment is repeated in independently generated **worlds**: eight for each pretrained model and 20 for
scratch. A world is a fresh random draw of the task, with new invented names, a different choice of which
operation pairs are trained together, and its own examples. Worlds are the replicates: every interval and sign
count treats one world as one observation.

Each world has 30 list-to-list operations, called primitives. The primitive names and field names are invented
five-letter strings. Symbols such as `x` and the keyword `return` stay fixed. Every interface can express the
same chains. A **junction** is the point in a chain where one operation's output feeds the next operation.

### Four ways to write one program

In [world 0, item `iid-0000`](analysis/review/example.json), the instruction is “flip the order of the items,
then keep even numbers, then order the elements from largest to smallest.” Each training run learns just one
interface, or arm.

| Arm | Target program |
|:---|:---|
| **U** · Uniform | `pitif ( rulef : x ) ; faban ( rulef : @ . vegik ) ; sagut ( rulef : @ . vegik ) ; return @ . vegik` |
| **X** · Crossing | `pitif ( dolaj : x ) ; faban ( widiz : @ . petif ) ; sagut ( sorif : @ . nazad ) ; return @ . surub` |
| **L** · Local | `pitif ( dolaj : x ) . petif ; faban ( widiz : @ ) . nazad ; sagut ( sorif : @ ) . surub ; return @` |
| **P** · Pipe | <code>pitif &#124; faban &#124; sagut</code> |

U is the closed interface: every operation reads `rulef` and writes `vegik`. X and L are bespoke. In X,
`faban` reads `widiz` and must refer back to `petif`, the output of `pitif`. In L, `pitif` names `petif`
itself, so `faban` can simply refer to the previous result, `@`. P generates only operation names and
separators.

U and X share a template and differ only in their field names. L keeps X's operation-specific names but moves each
output name to the call that produces it. U, X and L have the same number of tokens per program under every
tokenizer checked. L also changes punctuation, the return expression and the text just before each operation
name. P changes the syntax and is much shorter.

### What is held out?

Of the 30 primitives, 27 appear in chains during training. Each has exactly two trained successors and two
trained predecessors among the 27, giving 54 trained pairs. The plan calls this coverage **k2**. The other
three primitives are **atomic-only**: training shows each of them only on its own, with extra standalone
examples to balance exposure. Standalone examples of the 27 chained primitives are sampled, and in Gemma
36 of 216 primitive–world combinations have none.

| Test split | Prompts per world | Construction |
|:---|---:|:---|
| Atomic | 90 | Three wordings for each primitive in isolation |
| IID | 300 | Three calls with both junctions trained, from 27 chains never trained as complete programs |
| **Pair** | **300** | Three calls, exactly one unseen junction, balanced between the two positions |
| Pair at depth 2 | 150 | Two calls and one unseen junction |
| Atomic-only | 180 | Two or three calls including a primitive trained only in isolation |
| Depth and Depth + Pair | 500 each | Four to eight calls with zero or one unseen junction, respectively |

On Pair, every operation and field is familiar. Only the order at one junction is new. The atomic-only split
adds a further change: an operation that was only ever trained on its own now has to work inside a chain.

### Measures and decision rule

The primary score is exact program match after splitting on whitespace, with one greedy attempt. In each arm
$a$ the gap, in percentage points, is

```math
g_a = 100\bigl(\mathrm{accuracy}_{a,\mathrm{IID}}-\mathrm{accuracy}_{a,\mathrm{Pair}}\bigr).
```

A contrast compares the gaps of two arms within the same world, which gives one paired difference per world.
The plan names four.

```math
\underbrace{g_X-g_U}_{\text{closure}}
=
\underbrace{g_X-g_L}_{\text{wiring}}
+
\underbrace{g_L-g_U}_{\text{vocabulary}}
\qquad
\underbrace{g_P-g_U}_{\text{brevity}}
```

A positive **closure** means the closed interface, U, generalizes better than the bespoke crossing one, X.
**Wiring** asks how much of that comes from placing each output name next to the call that produces it.
**Vocabulary** is the remainder, attributed to operation-specific names. **Brevity** compares the short pipe format
with U. The split of closure is an arithmetic identity, and L changes more than placement, so *wiring* and
*vocabulary* name hypotheses rather than isolated causes.

[PLAN v5](docs/PLAN.md?plain=1#L231-L267) uses mean contrasts, 95% t intervals and exact sign-flip tests over worlds. A family counts only if it passes a **gate** showing that it learned the training task: at least 95% mean accuracy in every arm, both on IID and on the 81 Atomic prompts for the 27 chained operations. At least three pretrained families must pass. A separate atomic-only gate requires all nine remaining Atomic answers to be correct.

- **Substantial support** requires three qualifying pretrained families. In each, closure must reach ten points with an interval above zero, Pair error must fall by at least 25% from X to U, the wiring interval must exclude zero and the wiring estimate must be at least two-thirds of closure.
- **Null** requires every gated pretrained family to have an absolute closure estimate below five points and its entire interval strictly inside ±10.
- **Inconclusive** covers all other outcomes, including fewer than three gated pretrained families. Scratch is a separate control.

## 3. Models and training

There were **208 completed runs** across four pretrained families (128 runs) and a scratch control (80).
Batch A was Qwen, Gemma, SmolLM3 and scratch. Inkling ran afterwards on the same eight worlds as the other
pretrained models. Within a world, all arms and families share the names, graph and test items, and the four
arms of each family also share their training examples. Calibration chose a different training size for each
family.

| Model | Training | Base rows | With top-up | Worlds × arms |
|:---|:---|---:|---:|---:|
| [Qwen3.5-2B-Base][qwen] | LoRA · local RTX 4090 | 2,000 | 2,555 | 8 × 4 |
| [Gemma 4 E2B][gemma] | LoRA · Runpod RTX 4090 | 500 | 638 | 8 × 4 |
| [SmolLM3-3B-Base][smol] | LoRA · Runpod RTX 4090 | 1,000 | 1,279 | 8 × 4 |
| [Inkling 2 Mini][inkling] | LoRA · Tinker service | 2,000 | 2,555 | 8 × 4 |
| [Scratch](src/algenv/scratch.py) · 7.5M | Word-level · Runpod RTX 4090 | 1,000 | 1,279 | 20 × 4 |

Pilot calibration selected the smallest passing training size for each model. The
[calibration rule](docs/PLAN.md?plain=1#L422-L432) required at least 97.5% mean Atomic and IID accuracy in each
arm, a 96% floor for each pilot run and the atomic-only gate.

All four pretrained models used rank-16 LoRA, a learning rate of 0.0002, batches of 32 and ten epochs.
[The local trainer](src/algenv/train_local.py) used α = 32, AdamW, 5% warmup, linear decay and gradient
clipping at 1. [Inkling's trainer](src/algenv/train_tinker_pipe.py) used the Tinker service with the
same learning-rate schedule. The scratch control has six transformer blocks plus the input representation.
It trained for 60 epochs at 0.0003.

## 4. Primary result

| Family | Closure in points [95% CI] | Exact sign-flip p | Pair errors, X → U |
|:---|---:|---:|---:|
| Qwen | +1.542 [−1.419, +4.502] | .2891 | 63 → 8 (−87.3%) |
| Gemma | +4.125 [−1.422, +9.672] | .0625 | 206 → 86 (−58.3%) |
| SmolLM3 | +4.292 [−1.589, +10.172] | .0938 | 141 → 39 (−72.3%) |
| Inkling | +16.167 [+6.296, +26.037] | .0078 | 506 → 123 (−75.7%) |
| Scratch control | +0.250 [−0.625, +1.125] | .5919 | 116 → 90 (−22.4%) |

All four pretrained families passed the gate. Each pretrained arm had 2,400 Pair prompts and each scratch
arm had 6,000. The intervals use worlds as replicates. When X makes few errors, a small absolute change can be
a large relative one: in Qwen, 55 fewer errors out of 2,400 is an 87% reduction.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig1-contrasts-dark.png">
  <img src="docs/figures/fig1-contrasts-light.png" alt="Only Inkling clears ten points of closure. Its wiring interval spans zero. The wiring intervals for Qwen and scratch lie below zero.">
</picture>

**Figure 1.** Paired differences and 95% t intervals. The shaded band marks the ±10 interval criterion for the
null. The dashed line marks the +10 closure threshold for support. The hollow triangle denotes scratch.

**Why inconclusive?** A null needs a small effect in every gated family. Qwen and Gemma qualified, but
SmolLM3's upper limit of +10.172 fell just outside ±10, and Inkling's estimate exceeded the five-point limit.
Support needs three families that meet every condition, and none did.

U had the smallest mean gap in every family. In Batch A, L's gap was larger than X's. In Inkling the two were
nearly equal (20.7 and 21.0 points), so the wiring estimate is only **2.1%** of Inkling's closure estimate, far
below the required two-thirds. That puts Inkling in [PLAN's vocabulary-load category](docs/PLAN.md?plain=1#L242-L251).
The label rests on point estimates. The wiring interval is wide, and L changes the syntax as well as the
position of the field.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig2-gaps-dark.png">
  <img src="docs/figures/fig2-gaps-light.png" alt="World gaps share one scale from slightly below zero to 50 points. Qwen L and scratch P show particularly wide variation.">
</picture>

**Figure 2.** Each small dot is a world. The larger symbol and line show the mean and 95% t interval for an
arm. Figure 1 takes the paired differences within worlds before averaging.
[All gaps, intervals and sign counts](RESULTS.md#primary-estimates).

**Post hoc average for Batch A.** Averaging the Qwen, Gemma and SmolLM3 effects within each shared world gives
**+3.32 [+0.80, +5.84]** points, positive in seven of eight worlds. This asks whether the three models benefit
on average, a weaker question than whether each of them benefits substantially.

### Why does the pipe arm lose ground?

P had a larger mean gap than U in all five families, though in Gemma the difference was only +0.71 points with
a wide interval. To find where the penalty arises, the model is given the correct program up to the next
operation name, and its greedy prediction is checked at every subtoken of that name. The error rate at the
held-out Pair junction minus the rate at the trained IID junctions gives a name-level gap for each arm. P's
gap minus U's is the name-level penalty.

The penalty was **+5.83, +0.52, +13.96 and +10.10** points in Qwen, Gemma, SmolLM3 and Inkling, close to their
whole-program effects. Much of the penalty is already visible at the name that follows the new junction. The
two measures overlap by construction, since a generated program matches the correct one until its first
error. Neither says why P suffers: it could be the missing tokens between operations or some other feature of
the format.

## 5. A field in a new role

*Exploratory analysis after unblinding. The atomic-only split was planned. The first-position comparison and
the word-level checks came later.*

In [world 0](analysis/review/example.json), the first instruction in both tasks was “arrange the items in
increasing order.” Qwen X answered the standalone task correctly.

```text
movet ( firez : x ) ; return @ . ribet
```

The longer program asked for the running total next. Every word of that program was correct except the
reference to the output of `movet`. The model supplied `welad`, the output of `munep`, a familiar predecessor
of the running-total operation.

How often was **just this one word** wrong? The count below uses three-call X programs with the unfamiliar
junction in the first position. A substitution counts only if the reference to the previous output is the
sole wrong word and the program has the right length.

| X answers | First primitive trained alone | First primitive trained in chains |
|:---|---:|---:|
| Qwen | 26 / 288 | 0 / 1,200 |
| Gemma | 108 / 288 | 1 / 1,200 |
| SmolLM3 | 26 / 288 | 0 / 1,200 |
| Inkling | 25 / 288 | 1 / 1,200 |
| **Total** | **185 / 1,152** | **2 / 4,800** |

Each denominator includes every answer in its group, and Gemma contributes 108 of the 185 cases. The two
columns involve different operations with different training histories, and answers within a world are not
independent. The [Inkling cases](analysis/review/inkling/README.md#fields-and-eight-call-programs) use the
same prompts as the [Batch A cases](analysis/review/README.md#counting-a-substitution).

Adding two-call programs gives 72 first-position prompts per world. Exact match across the three Batch A
pretrained families was **72.5% in X, 94.2% in U and 92.3% in L**. When X got the first operation name right,
it almost always got the next one right too (543/546 in Qwen, 508/537 in Gemma and 531/541 in SmolLM3).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig3-atomic-only-dark.png">
  <img src="docs/figures/fig3-atomic-only-light.png" alt="Atomic-only-first exact match varies across worlds. For X, the matched output word has much higher loss in the next call than in a standalone return. The shaded Pair reference uses different primitives.">
</picture>

**Figure 3.** Batch A only. Small dots are worlds and larger symbols are means. A shows whole-program accuracy. B shows
negative log probability in nats, summed over the output word's subtokens under a correct prefix. The first two
groups match the same primitive and instruction wording. The shaded Pair reference uses the other 27
primitives. The loss scale is logarithmic.

| Family | X standalone loss | X as predecessor | Adjusted X − L [95% CI], nats |
|:---|---:|---:|---:|
| Qwen | 0.00003375 | 0.412 | +0.411 [+0.021, +0.801] |
| Gemma | 0.00000538 | 3.345 | +3.351 [+1.326, +5.376] |
| SmolLM3 | 0.00003715 | 0.330 | +0.329 [+0.030, +0.627] |
| Inkling | 0.00000384 | 0.285 | +0.282 [+0.044, +0.521] |
| Scratch | 0.00046312 | 0.00214 | +0.00133 [+0.00050, +0.00216] |

The adjusted cost is the extra loss on the output field when it is used inside a chain rather than returned
on its own, minus the same extra loss on ordinary Pair items with an unseen first junction. The last column
compares that adjusted cost in X with L, where the producer names its own field.
The release includes [19,536 original matches](analysis/review/README.md#matching-a-field) and
[3,552 Inkling matches](analysis/review/inkling/README.md#fields-and-eight-call-programs).

The adjusted difference was positive in all eight worlds of each pretrained family. Scratch also had a small
positive difference in all 20 worlds, though none of its 319 failures began with a classified field error. A
change in probability need not change the greedy answer.
[First-error counts and denominators](RESULTS.md#field-errors).

## 6. What a probe can recover

*Exploratory. The saved hidden states cover IID and Pair in Batch A. They cannot explain individual
atomic-only failures directly. Inkling has no hidden-state probes.*

At a held-out junction, a common wrong answer was an operation that had followed the previous one in training.
Qwen X, for instance, chose a trained successor for **40 of its 53 wrong names** at that junction (it failed
63 programs in all). Each operation has two trained successors among 26 possible ones, but 2/26 describes the
training graph. It is not a chance rate for the model's errors.

Could a simple readout recover the requested operation when the model missed it? For each Batch A model, arm, world and
sampled layer, a [separate classifier](analysis/explore_probes.py) learned from the hidden state just before a
name under the correct prefix. Each fit standardized the inputs, used 64 principal components and fit logistic
regression on 200 junctions in 100 IID programs. Evaluation used the held-out junctions of 100 Pair programs
per world.

In Qwen L the model missed 163 of 800 names. On those positions, the layer-18 readout recovered **140/163**
requested names. The final readout recovered **91/163**. Matching the two readouts on the same items shows
where they disagreed.

| Qwen L | Both right | Only layer 18 right | Only layer 24 right | Both wrong |
|:---|---:|---:|---:|---:|
| Model missed the name (163) | 90 | 50 | 1 | 22 |
| Model got it right (637) | 537 | 25 | 5 | 70 |

In **48 of the 50** earlier-only cases the final readout chose a trained successor. It matched the generated
name in **42**. Yet on 90 model errors, both readouts recovered the requested name. In 12 misses the requested
operation never appeared among the probe's training labels. [Recount these cases](analysis/review/README.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig4-probes-dark.png">
  <img src="docs/figures/fig4-probes-light.png" alt="Layer-by-layer readout accuracy conditional on model errors. Qwen L drops from 86 percent to 56 percent. SmolLM3 L and P peak before the marked evaluation layer.">
</picture>

**Figure 4.** Each panel pools missed positions across worlds, with the count shown as *n*. Rings mark the
fixed P6 layer for eligible arms. Dashed lines mark 60%. No U arm reached the 50-miss requirement. Scratch was
outside P6. Visible peaks elsewhere are descriptive.

Later computation might favor a familiar successor. Another possibility is that an IID-trained linear readout
transfers less well to the changing representation. The two fits alone cannot show that the model used or
erased the information. [Belinkov reviews these limits of probing](https://aclanthology.org/2022.cl-1.7/).

**A test that could distinguish these accounts.** On fresh worlds, pair a correct and an incorrect response
matched on requested operation, position and predecessor where possible. Select a late component on separate
discovery worlds. Patch its activation at the prediction position in both directions. Measure the log
probability of the complete requested name relative to the competing trained successor and score exact name
recovery. Include same-example and unrelated-donor controls and measure collateral changes on IID. If patching
restores the requested name in failures and breaks it in successes, without wider damage, that component is
implicated. This intervention has not been run.

## 7. Predictions from Qwen

[Nine predictions](analysis/PREDICTIONS_from_qwen.md) were written after inspecting Qwen and before opening Gemma, SmolLM3 and scratch. The thresholds were chosen so that Qwen passed them. “Met” means every stated condition held. A matching trend alone counts as a miss.

| Prediction | Gemma | SmolLM3 | Scratch |
|:---|:---:|:---:|:---:|
| P1 · Exact match higher with the atomic-only operation first | Miss | Met | Met |
| P2 · Substitutions later in the chain tend to be of the same kind | Met | Met | — |
| P3 · At least 70% of wrong names are trained successors in eligible arms | Miss | Miss | Miss |
| P4 · Higher failure rate with greater wording overlap | Met | Met | — |
| P5 · Median margins ordered U > X > L | Miss | Miss | Miss |
| P6 · Readout clears 60% at the fixed layer and drops by the end | Miss | Miss | — |
| P7 · L gap exceeds X gap in enough worlds | Miss | Miss | Met |
| P8 · Depth accuracy P > U > X and gap P > U | Miss | Met | Miss |
| P9 · Later fitting predicts more failures | Miss | Miss | — |
| **Met / scored** | **2 / 9** | **4 / 9** | **2 / 5** |

Only P2 and P4 held in both Gemma and SmolLM3. Inkling was not scored. P1 missed in Gemma because its pipe arm
fell short of the threshold, although the average difference was positive. Scratch showed the wording trend
too, but P4 was not among its five scored predictions. For P6, Gemma L reached 57/86 at the fixed layer but X
reached only 33/68, and SmolLM3 would have passed one layer earlier. The
[fixed-layer counts and sensitivity check](RESULTS.md#readouts-and-predictions) keep the original score.

## 8. The looped model

I kept **Inkling 2 Mini** in the study because it is the only looped transformer in it. It could not change the
primary verdict, which Batch A had already settled. The pipe format offers a concrete test: does a model that
reuses its internal layers pay a smaller penalty when very few written tokens separate the operations?

[Thinking Machines](https://thinkingmachines.ai/news/inkling-2-mini/) describes 24 stored layers. The middle
twelve run three times per token with shared weights, giving 48 layer applications.
[Goodfire](https://www.goodfire.com/research/interpreting-inkling-2-mini/) examines how information moves
between those passes. This experiment measures behavior at the output.

```mermaid
flowchart LR
    A["Layers 1–6"] --> B["Layers 7–18"]
    B -->|"Two more passes with shared weights"| B
    B -->|"After pass 3"| C["Layers 19–24"]
```

### Two predictions across eight shared worlds

The [questions](analysis/INKLING_QUESTIONS.md) were written down before the Inkling runs, using measures
developed after seeing Batch A. Each comparison pairs Inkling with the mean of Qwen, Gemma and SmolLM3 **in the same
world**. The [reporting note](docs/INKLING.md) defines a majority as at least five worlds.

| Question | Prediction | Observed |
|:---|:---|:---|
| Q1 · Does the pipe penalty shrink? | Inkling's P − U next-name penalty is below the three-family mean in most worlds. | **4 of 8** below. Miss. |
| Q2 · Does a field still cost more in a new role? | The adjusted X − L field loss is positive within Inkling in most worlds. | **8 of 8** positive. Met. |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig5-inkling-contrasts-dark.png">
  <img src="docs/figures/fig5-inkling-contrasts-light.png" alt="Eight paired worlds. Inkling has the smaller next-name penalty in four. Its field cost is positive in all eight and lower than the comparison mean in seven.">
</picture>

**Figure 5.** Each line connects observations in the same world. Q1 compares the two markers. Q2 asks whether
Inkling's own value is positive. The second panel uses a logarithmic scale.

Inkling's pipe penalty was **+10.10 points**, on average **+3.33 [−8.50, +15.16]** points above the
three-model mean in the same world. Its field cost was **+0.28 [+0.04, +0.52] nats**. That is still above
zero, but **1.08 nats lower** than the comparison mean (difference −1.08 [−1.89, −0.27]).

The [advance outcome table](analysis/INKLING_OUTCOMES.md) calls this combination “Q1 comparable, Q2 reduced”
and reads it as easier transfer across roles, with continued reliance on an explicit scaffold. Two details
limit that reading. The Q1 interval allows substantial differences in either direction, and the Q2
comparison averages three models with very different costs.

### Which families differ?

*Post hoc comparisons after reading the Inkling results.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig6-inkling-pair-field-dark.png">
  <img src="docs/figures/fig6-inkling-pair-field-light.png" alt="Inkling X scores below Qwen X on Pair. Mean field costs are 0.28 nats for Inkling, 0.41 for Qwen, 3.35 for Gemma and 0.33 for SmolLM3.">
</picture>

**Figure 6.** Pair exact match (A) and adjusted field loss (B). Small dots are worlds. The larger markers
and bars show arithmetic means and 95% t intervals. B displays the estimates on a log scale.

Gemma's field cost was 3.35 nats, compared with 0.41 for Qwen and 0.33 for SmolLM3. Inkling's paired
differences were **−3.07 [−5.16, −0.98]** against Gemma, **−0.13 [−0.64, +0.39]** against Qwen and
**−0.05 [−0.46, +0.36]** against SmolLM3. Inkling's lower cost is therefore clear only against Gemma.
Against Qwen and SmolLM3 the direction is unresolved.

Qwen trained on the same 2,000 base rows as Inkling, which makes it the closest comparison. Inkling's closure
estimate exceeded Qwen's in all eight worlds, by **14.6 points [6.5, 22.8]** on average. The largest arm
difference was in X, where Inkling scored **18.5 points lower** on Pair. In L the difference was −2.4
[−15.8, +11.0]. Inkling often substituted a familiar successor: in X, 355 of its 483 wrong names at the
held-out junction were operations that had followed the previous one in training. [Counts for all arms](RESULTS.md#trained-successors).

### Q3 · What happens as programs get longer?

Training programs had one to three calls, and the Depth splits test four to eight. The length question
predicted no direction. At eight calls with every adjacent pair familiar, Inkling still wrote **97.6%** of pipe
programs exactly, against 51.9% for Qwen, 3.5% for Gemma and 53.0% for SmolLM3.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig7-inkling-depth-dark.png">
  <img src="docs/figures/fig7-inkling-depth-light.png" alt="Exact match at four to eight calls. With familiar pairs Inkling P stays above 97% while X falls to 57%. With one unfamiliar pair P ends at 80% and X at 38%.">
</picture>

**Figure 7.** Each point averages 100 prompts per world across eight worlds. A shows the planned Depth
comparison. B adds the Depth + Pair split, examined after unblinding. The two splits use different prompts.

**Length and novelty separate in P.** At the same eight-call length, Inkling P wrote 781/800 programs exactly
when every pair was familiar and 637/800 when one pair was new. The difference was **18.0 points [7.1, 28.9]**,
positive in every world. Inkling handled long chains of familiar pairs almost perfectly but still stumbled at
a single new junction.

**A different error in X.** On eight-call Depth programs, L scored 728/800 and X 453/800, a
**34.4-point [12.7, 56.0]** advantage for L that was positive in all eight worlds. This post hoc comparison
measures accuracy on long programs. The primary wiring contrast measures a difference of gaps at three
calls.

Of the 347 X failures, 248 began with a field or reference error. In **167** the model wrote the current
call's own output field where the previous call's field belonged, and in **49** that was the only wrong word.
In world 1, item `depth-0404`, the seventh call `majif` produces `mimaz` and the last call `kobiv` produces
`tasom`.

```text
Expected    kobiv ( peloj : @ . mimaz ) ; return @ . tasom
Generated   kobiv ( peloj : @ . tasom ) ; return @ . tasom
```

[Inspect all 800 programs](analysis/review/inkling/README.md#fields-and-eight-call-programs) ·
[Full curves, first errors and adjacent changes](RESULTS.md#length)

### What would isolate looping?

Inkling also differs in scale, expert routing, chat training and the service used to fit its adapters.
The comparisons identify behaviors worth testing. To isolate pass count, one could evaluate the same
variable-loop checkpoint at several depths with weights, prompts and decoding fixed. The
[original questions](analysis/INKLING_QUESTIONS.md) leave that intervention for another study.

## 9. Limitations

- **Scope.** These are synthetic chains with explicit instructions. Real tools can require planning, intermediate observations and recovery from errors. The study tested one coverage level.
- **Precision.** Eight worlds per pretrained family give wide intervals. Thousands of prompts do not narrow them, because prompts within a world share their names, graph and chains. The analyses, pooled ones included, treat each world as one independent unit.
- **Models.** The scratch network has 7.5M parameters and a word-level tokenizer. [Gemma's model card][gemma] distinguishes 2.3B effective parameters from 5.1B including embeddings. [Inkling][inkling] has 26.4B total and 3.4B active, uses expert routing and is a chat model fine-tuned here through a separate service.
- **Mechanism.** The field and probe observations concern different examples. Different syntax, training exposure and readout transfer all remain plausible explanations. The exploratory cuts have had no independent replication.

## 10. How the study was run

After Qwen's primary analysis, I asked for its raw data to be examined. That produced the predictions later
tested on the other families. The 95% gate can be read as applying to each arm's mean over worlds or to every
single run. The [notebook](docs/STAGE0.md?plain=1#L568-L594) records that the arm-mean reading and the
scoring scripts were fixed **after Qwen and before Gemma, SmolLM3 and scratch were opened**. Under the
per-run reading Gemma fails the gate, because X in world 5 reached only 92.3% on IID. The verdict is
inconclusive either way.

The calibration selector used only Atomic and IID results. The [process record](RESULTS.md#process-and-corrections)
separates the pilot results I inspected on purpose from two scores that appeared by accident in console output
and were logged as unused. Gemma and SmolLM3 passed their launch gates but failed the numerical checks set in
advance for the move to Runpod. I accepted that departure and continued on Runpod without completing
recalibration there.

The planned mixed logistic fit failed on Qwen under both fitting methods, because several cells had perfect
accuracy. A separate [log-odds check](analysis/results/decision_20261212/logit_check.txt) kept 14 of 16 signs.
The exceptions were Gemma's pipe contrast and scratch closure. Sensitivity to the accuracy ceiling remains a
limitation.

A second implementation re-scored **420,160 final generations** from the retained data, including
**64,640 Inkling replies**, and reproduced the recorded program scores. One Gemma answer differed in its
tokens although the scored program matched. The [Batch A audit](RESULTS.md#process-and-corrections) explains
that case and a separate one, in the audit's comparison of estimates, where an exact tie in Gemma changed six
sign counts.

The [Inkling reply audit](RESULTS.md#answers-and-headers) found four replies split into two messages and one cut
off at the length limit. Scoring only the final message changed four error labels and no exact scores. No saved
reply contains a marked thinking channel. The trainer check and one interrupted run are documented under
[departures](RESULTS.md#departures).

## 11. Reproducing

From the repository root, with Python 3.11 or later and no additional packages, run

```sh
python -B analysis/verify.py
```

The final line should read `Batch A and Inkling verified (208 runs). PLAN verdict: inconclusive.`
This command recalculates the primary estimates from 208 per-run rows, checks both gate readings,
recounts the released cases and checks the hashes of historical files. It reads no weights and writes no files.

[Reproduction guide](docs/REPRODUCING.md) · [Case tables and definitions](analysis/review/README.md) · [Archive hashes and portable JSON](docs/provenance/README.md) · [Original report at unblinding](analysis/results/decision_20261212/REPORT.md)

The public extracts let a reader recount the examples. Re-scoring all generations, rebuilding the extracts or
refitting the probes requires additional retained data.

## 12. Use of AI

I brought the question, chose the comparison and set the scope. I decided to measure the likely small effect at
k2, specified how far to take the scratch calibration, asked for the raw-data investigation and chose to keep
the looped model in the study. [How the results were reached](docs/HISTORY.md) records those decisions and the
alternatives.

Large language models were used throughout.

- **Claude Code** ran the training and evaluation and maintained the notebook. Claude Fable 5.2 drafted the plan, wrote the main analysis and predictions, and produced the report at unblinding. Claude Opus 5.5 implemented the generator and trainers, drafted the original note and figures, and wrote the Inkling comparison. After seeing the Inkling results I asked for a fresh interpretation independent of the advance outcome table. Opus wrote the [post hoc checks](analysis/inkling_posthoc.py) and the initial Inkling figures and text.
- **ChatGPT Deep Research and Claude Fable 5.2 Research** produced the two background literature reviews. **Gemini** reviewed the plan in two rounds. The [change history](docs/PLAN.md?plain=1#L500-L534) identifies the adopted suggestions.
- **OpenAI Codex** independently checked retained outputs, proposed the correct-prefix name and field-loss measures, and matched individual generations and probe predictions. It audited the Inkling messages, recounted trained successors and added the eight-call comparisons and field examples. It also revised the note and figures and wrote the offline verification tools and tests.

Responsibility for the content, and for any error that remains, is mine.

[MIT license](LICENSE)

[qwen]: https://huggingface.co/Qwen/Qwen3.5-2B-Base
[gemma]: https://huggingface.co/google/gemma-4-E2B
[smol]: https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base
[inkling]: https://thinkingmachines.ai/news/inkling-2-mini/
