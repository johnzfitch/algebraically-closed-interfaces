Algebraically closed interfaces and compositional generalization
================================================================

<p>
<b>Does a language model generalize better to unseen compositions when every operation shares one interface?</b><br>
A controlled fine-tuning experiment across three pretrained models, one from-scratch transformer and one looped
transformer. The design and the decision rule were written before the main runs.
</p>

<p>
<sub>
Zack Fitch &middot; December 2026
&middot; <a href="RESULTS.md">results summary</a>
&middot; <a href="analysis/results/decision_20261212/REPORT.md">full report</a>
&middot; <a href="docs/PLAN.md">plan</a>
&middot; <a href="docs/STAGE0.md">lab notebook</a>
</sub>
</p>

> [!IMPORTANT]
> **Result: inconclusive, close to null.** The closed interface had the smallest generalization gap in every
> model, but its advantage over a bespoke interface was small. The closure effect was **+1.5, +4.1 and +4.3
> points** in the three pretrained models, against a pre-specified bar of **+10**. No interval excluded zero. A
> control arm with the bespoke vocabulary but no cross-step wiring generalized *worse* than the bespoke arm. So on
> the primary split, the cost of the bespoke interface comes from its vocabulary, not from wiring steps together.
> The wiring cost does appear elsewhere, at a sharply defined point (&sect;5).

> [!NOTE]
> **Next: Inkling 2 Mini, a looped transformer.** It has passed calibration, and its main batch (4 arms &times;
> 8 worlds) starts on Tinker once a check of its faster trainer finishes. It cannot change the verdict above, and that is not why it runs. Three questions about what looping
> might change were written down before any Inkling score existed (&sect;8).

---

Contents
--------

1. [Question](#1-question)
2. [Design](#2-design)
3. [Models and training](#3-models-and-training)
4. [Primary result](#4-primary-result)
5. [Where the wiring cost does appear](#5-where-the-wiring-cost-does-appear)
6. [How the models fail](#6-how-the-models-fail)
7. [Predictions that did not transfer](#7-predictions-that-did-not-transfer)
8. [The looped model](#8-the-looped-model)
9. [Limitations](#9-limitations)
10. [How the study was run](#10-how-the-study-was-run)
11. [Reproducing](#11-reproducing)
12. [Use of AI](#12-use-of-ai)

---

## 1. Question

Unix pipes, dataflow languages and many agent tool APIs share one property. Every operation reads and writes
the same kind of thing, so any operation can follow any other. Call such an interface <b>algebraically
closed</b>. The opposite is a <b>bespoke</b> interface, in which each operation has its own named inputs
and outputs. Chaining two of them means writing the first one's output field into the second one's input.

The hypothesis is that closure itself helps a model generalize compositionally. A model trained on some pairs of
operations should then handle unseen pairs better under a closed interface than under a bespoke one.

Published evidence leaves this open. Studies of compositional generalization and tool use rarely separate the
algebra of an interface from other differences:

- pretraining exposure to the syntax;
- familiarity of the operation names;
- program length;
- whether intermediate results are visible.

Two literature reviews were written for this project (cited in [`docs/PLAN.md`](docs/PLAN.md)). Neither found a
study that isolates the interface's algebra. One judged the hypothesis plausible but untested. The other noted
that the one exposure-controlled test it found, in a language built from pure combinators, points the other way.

This experiment holds those factors fixed and varies only the interface. It also includes a control arm that
splits the bespoke interface's cost into its two parts: more names to learn (*vocabulary*), and having to
connect each step to the one before (*wiring*).

## 2. Design

### 2.1 A synthetic world

Each world has 30 list-to-list primitives (sort, dedupe, keep even numbers, running maximum, and so on). Every
primitive, field and keyword gets an invented five-letter name, resampled for every seed. A task is an ordered
English description of a chain of primitives, and the model writes the program. Three primitives per world are
*atomic-only*: they appear in training only on their own, never inside a chain.

### 2.2 Four interfaces for the same program

Every task compiles into four target interfaces, called arms. Here is one real test item, seed 0, `iid-0000`:

> Task: flip the order of the items, then keep even numbers, then order the elements from largest to smallest.

<table>
<thead>
<tr><th>Arm</th><th>Target program</th><th>What it isolates</th></tr>
</thead>
<tbody>
<tr><td><b>U</b><br><sub>uniform, closed</sub></td>
<td><code>pitif ( rulef : x ) ; faban ( rulef : @ . vegik ) ; sagut ( rulef : @ . vegik ) ; return @ . vegik</code></td>
<td>One input field and one output field shared by every primitive</td></tr>
<tr><td><b>X</b><br><sub>bespoke, crossing</sub></td>
<td><code>pitif ( dolaj : x ) ; faban ( widiz : @ . <mark>petif</mark> ) ; sagut ( sorif : @ . <mark>nazad</mark> ) ; return @ . surub</code></td>
<td>Each step names its own input field <i>and the previous primitive's output field</i></td></tr>
<tr><td><b>L</b><br><sub>bespoke, local</sub></td>
<td><code>pitif ( dolaj : x ) . petif ; faban ( widiz : @ ) . nazad ; sagut ( sorif : @ ) . surub ; return @</code></td>
<td>X's field names, but each step names only its own fields: <b>vocabulary without wiring</b></td></tr>
<tr><td><b>P</b><br><sub>pipe</sub></td>
<td><code>pitif | faban | sagut</code></td>
<td>The shortest form: <b>brevity</b></td></tr>
</tbody>
</table>

`@` is the previous step's result. U, L and X share one syntax and have **the same token count per program**, so
the only difference between them is which names appear where. In X, the highlighted field depends on the step
before, so a junction never seen in training also needs a never-seen field to be wired in.

### 2.3 Train and test splits

Training contains every primitive on its own, plus chains whose junctions come from an exactly 2-regular graph.
Each primitive has exactly two trained successors, which is 2 of 26 possible (8%). This sparse coverage is called
k2. The test splits are:

| Split | Items per world | What it asks |
|---|---:|---|
| Atomic | 90 | Each primitive alone (gate) |
| IID | 300 | Depth-3 chains whose junctions were all trained, on chains held out of training (gate and baseline) |
| **Pair** | **300** | **Depth-3 chains with exactly one unseen junction (primary)** |
| Pair, depth 2 | 150 | One unseen junction, two steps |
| Atomic-only | 180 | Depth 2&ndash;3 chains containing an atomic-only primitive |
| Depth / depth + pair | 500 / 500 | Chains of 4&ndash;8 steps, without and with an unseen junction |

The score is **exact program match** under greedy decoding with one attempt. Teacher-forced match and execution
match are also recorded; they agree on every contrast to within 0.25 points.

### 2.4 Quantities and the decision rule

For arm $a$, the generalization gap is

```math
\mathrm{gap}_a \;=\; \mathrm{acc}_a(\text{IID}) \;-\; \mathrm{acc}_a(\text{Pair}),
```

and the four contrasts, each a paired difference within one world seed, are

```math
\underbrace{\mathrm{gap}_X-\mathrm{gap}_U}_{\text{closure (primary)}}
\;=\;
\underbrace{\mathrm{gap}_X-\mathrm{gap}_L}_{\text{wiring}}
\;+\;
\underbrace{\mathrm{gap}_L-\mathrm{gap}_U}_{\text{vocabulary}},
\qquad
\underbrace{\mathrm{gap}_P-\mathrm{gap}_U}_{\text{brevity}}.
```

Inference is at the seed level: a mean, a 95% t-interval and an exact sign-flip test over seeds.

<dl>
<dt>Support</dt>
<dd>In each of the three open pretrained models:
<ul>
<li>closure is at least <b>10 points</b>, with an interval above zero;</li>
<li>Pair error falls by at least 25% from X to U;</li>
<li>the wiring interval excludes zero;</li>
<li>wiring accounts for at least two-thirds of the closure effect.</li>
</ul></dd>
<dt>Null</dt>
<dd>In every gated pretrained model, closure is under <b>5 points</b> and its interval lies inside &plusmn;10.</dd>
<dt>Inconclusive</dt>
<dd>Anything else.</dd>
<dt>Gate</dt>
<dd>Atomic and IID accuracy at least 95% in every arm, so that a gap reflects generalization, not failure to
learn. The from-scratch model is reported separately as an exposure control.</dd>
</dl>

## 3. Models and training

| Model | Kind | Where | Training set | Seeds &times; arms |
|---|---|---|---:|---:|
| [Qwen3.5-2B-Base][qwen] | base, LoRA | local RTX 4090 | 2,000 | 8 &times; 4 |
| [Gemma 4 E2B][gemma] | base, LoRA | Runpod RTX 4090 | 500 | 8 &times; 4 |
| [SmolLM3-3B-Base][smol] | base, LoRA | Runpod RTX 4090 | 1,000 | 8 &times; 4 |
| Scratch transformer, 7.5M parameters | no pretraining, word-level | Runpod RTX 4090 | 1,000 | 20 &times; 4 |
| [Inkling 2 Mini][inkling] | looped MoE, chat, LoRA | Tinker | 2,000 | 8 &times; 4, *not yet run* |

- **Fixed for every model and arm:** LoRA r16/&alpha;32 on all decoder linear layers, lr 2&times;10<sup>&minus;4</sup>,
  AdamW, 5% warmup then linear decay, gradient clip 1.0, batch 32, 10 epochs. The scratch model used lr
  3&times;10<sup>&minus;4</sup> and 60 epochs.
- **Training-set size:** chosen per model as the smallest size at which every arm passed the gate on separate
  pilot worlds. That step read only atomic and IID accuracy.
- **Shared worlds:** world seed *s* is the same world, with the same names, graph and test items, in every model,
  so models can be compared world by world.

## 4. Primary result

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig1-gaps-dark.png">
  <img src="docs/figures/fig1-gaps-light.png" alt="Generalization gap per arm for each model, with seed dots and 95% intervals">
</picture>
<br><sub><b>Figure 1.</b> Generalization gap (IID minus Pair, exact match) per arm. Dots are seeds; markers
are means with 95% t-intervals. U has the smallest gap in every model.</sub>
</p>

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig2-contrasts-dark.png">
  <img src="docs/figures/fig2-contrasts-light.png" alt="Closure, wiring, vocabulary and brevity contrasts per model with 95% intervals">
</picture>
<br><sub><b>Figure 2.</b> The four contrasts. Closure stays inside the null band in Qwen and Gemma, and
SmolLM3's upper limit reaches +10.17. Wiring is negative in every model.</sub>
</p>

<table>
<thead>
<tr><th rowspan="2">Model</th><th colspan="4">Gap (points)</th><th colspan="4">Contrast, points [95% CI], sign-flip p</th></tr>
<tr><th>U</th><th>L</th><th>X</th><th>P</th><th>Closure X&minus;U</th><th>Wiring X&minus;L</th><th>Vocabulary L&minus;U</th><th>Brevity P&minus;U</th></tr>
</thead>
<tbody>
<tr><td>Qwen3.5-2B</td><td>0.3</td><td>18.3</td><td>1.9</td><td>6.1</td><td>+1.5 [&minus;1.4, +4.5] <sub>.29</sub></td><td>&minus;16.4 [&minus;28.1, &minus;4.6] <sub>.008</sub></td><td>+17.9 [+5.2, +30.7] <sub>.008</sub></td><td>+5.8 [+1.3, +10.3] <sub>.031</sub></td></tr>
<tr><td>Gemma 4 E2B</td><td>3.2</td><td>10.0</td><td>7.4</td><td>4.0</td><td>+4.1 [&minus;1.4, +9.7] <sub>.062</sub></td><td>&minus;2.6 [&minus;11.1, +5.9] <sub>.61</sub></td><td>+6.8 [&minus;3.1, +16.6] <sub>.19</sub></td><td>+0.7 [&minus;6.1, +7.5] <sub>.73</sub></td></tr>
<tr><td>SmolLM3-3B</td><td>1.3</td><td>8.8</td><td>5.6</td><td>15.5</td><td>+4.3 [&minus;1.6, <mark>+10.2</mark>] <sub>.094</sub></td><td>&minus;3.2 [&minus;15.3, +8.9] <sub>.67</sub></td><td>+7.5 [&minus;2.4, +17.4] <sub>.031</sub></td><td>+14.2 [+3.5, +24.9] <sub>.023</sub></td></tr>
<tr><td><i>Scratch 7.5M</i></td><td>1.3</td><td>3.2</td><td>1.6</td><td>19.8</td><td>+0.3 [&minus;0.6, +1.1] <sub>.59</sub></td><td>&minus;1.6 [&minus;2.9, &minus;0.3] <sub>.021</sub></td><td>+1.9 [+0.7, +3.0] <sub>.003</sub></td><td>+18.4 [+13.0, +23.8] <sub>&lt;.001</sub></td></tr>
</tbody>
</table>

**Verdict: inconclusive.**

- **No support.** No closure interval excludes zero, and none is near the +10 bar.
- **Not the null either.** Qwen and Gemma have the null shape, but SmolLM3's upper limit is 0.17 points past +10.
- **Predicted.** The plan expected this outcome before the main batch. A pilot futility check on three pilot
  worlds had shown the k2 Pair gap in X to be small.

Four observations go beyond the verdict:

1. **The closed interface is best everywhere, by a little.** U has the smallest gap in every model (Pair error
   0.3 to 3.6%). Pooled over the three pretrained models, by world seed (post hoc), closure is
   +3.3 [+0.8, +5.8], positive in 7 of 8 worlds. The effect is about a third the size of the bar.
2. **The bespoke cost on this split is vocabulary, not wiring.** L has X's field names but no cross-step
   dependency, and its gap is larger than X's in all four models. The difference is significant in Qwen and the
   scratch model.
3. **Brevity has a cost.** The pipe arm, the shortest syntax, has a larger gap than U in Qwen, SmolLM3 and the
   scratch model (all 20 seeds), but not in Gemma. Pooled over the pretrained models: +6.9 [+1.4, +12.4].
   - The independent audit (&sect;10) measured the next-name error at held-out junctions given a correct
     prefix. It gives nearly the same values: +5.8, +0.5, +14.0 and +18.7 points.
   - Free generation and the correct-prefix score mostly coincide on these short programs, so this is a
     decomposition, not an independent result. It places the penalty at the choice of the next primitive.
4. **The pattern is not an artifact of accuracies near 100%.** Every contrast that is not near zero keeps its
   sign on the per-seed log-odds scale.

## 5. Where the wiring cost does appear

*Exploratory, found after unblinding, on a secondary split.*

The atomic-only split contains three primitives that training shows only on their own. When one of them comes
**first** in a chain, the next step is the first time that primitive has ever been a predecessor. In X, that step
has to name the primitive's output field after `@ .`, in a position where training never placed it.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig3-atomic-only-dark.png">
  <img src="docs/figures/fig3-atomic-only-light.png" alt="Atomic-only primitive first: exact match per arm; and X-arm output-field loss in three contexts">
</picture>
<br><sub><b>Figure 3.</b>
<b>A:</b> exact match with the atomic-only primitive first.
<b>B:</b> in arm X, the loss on the same output-field token(s) in three contexts, given the correct prefix: as
the standalone return; after a familiar predecessor at a novel junction; and after the primitive's first use as a
predecessor.</sub>
</p>

| Atomic-only primitive first, exact % | U | L | X | X failures that are field errors |
|---|---:|---:|---:|---:|
| Qwen3.5-2B | 97.9 | 89.1 | **83.3** | 63 of 96 |
| Gemma 4 E2B | 90.5 | 91.3 | **51.4** | 212 of 280 |
| SmolLM3-3B | 94.1 | 96.5 | **82.8** | 53 of 99 |
| *Scratch 7.5M* | 81.6 | 81.7 | 77.8 | 0 of 319 |

- **U and L are about 20 points above X here** in the pretrained models (U&minus;X +21.6 [+9.8, +33.5], 8 of 8
  worlds). This is the pattern the plan had named as evidence for a wiring cost, and it shows up where the
  primary split could not see it.
- **The failure is precise.** Nearly all of X's field errors here name the wrong *previous-output field*, at the
  step right after the atomic-only primitive: 63 of 63 in Qwen, 209 of 212 in Gemma and 53 of 53 in SmolLM3. The next primitive's *name* is right 95&ndash;99% of the time.
- **The model knows the field, just not in that role.** The pretrained models produce the field almost
  perfectly as the standalone return (mean loss 10<sup>&minus;5</sup> nats or less). In the predecessor position,
  the mean loss on the same tokens is 0.33 to 3.3 nats (Figure 3B). The X-minus-L excess is positive in all 8 worlds in
  each of the three models.
- **The scratch model does not show it** at all.

**Reading.** In the pretrained models, wiring breaks when a primitive is new *as a predecessor*, not when a pair
of familiar primitives is new. That is a narrower and more testable claim than "closed interfaces compose
better", and it is the main lead this experiment leaves for a follow-up.

## 6. How the models fail

*Exploratory; from saved teacher-forced log-probabilities and final hidden states.*

- **A learned successor habit.** At an unseen junction, a failing model usually writes a primitive that
  followed the previous one in training. That covers 45&ndash;91% of failures, depending on model and arm,
  against about 8% by chance. It is more likely when the requested step's wording is close to a trained
  successor's.
- **Slot binding.** A primitive never trained as a successor mostly cannot be written as one. Accuracy drops 47
  to 85 points between the first and later positions, in every model and arm except Gemma's pipe arm (14
  points). The scratch model shows it too, so it does not depend on pretrained knowledge of the words.
- **In Qwen, the right answer is present and then overwritten.** A linear probe trained on IID junctions reads
  the hidden states at the junctions the model got *wrong*. In Qwen's arm L, it names the described primitive
  at 86% of those junctions three-quarters of the way up, and at 56% in the last layer.
  - SmolLM3 shows the same rise and fall, peaking earlier (0.97 at layer 22 in L).
  - Gemma's curves peak lower (0.79 in L, 0.56 in P) and fall less by the last layer (0.61 and 0.56).
  - The prediction written from Qwen at the fixed 0.75 depth (P6) therefore failed in both models.
  - The scratch model's 7 layers show no peak.

<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fig4-probes-dark.png">
  <img src="docs/figures/fig4-probes-light.png" alt="Probe accuracy for the described primitive at failed held-out junctions, by relative layer depth">
</picture>
<br><sub><b>Figure 4.</b> At held-out junctions the model got wrong: the share where a probe trained on IID
junctions names the primitive the task described. Pooled over seeds, final checkpoint. Exploratory.</sub>
</p>

## 7. Predictions that did not transfer

Qwen was analysed first. Nine predictions were then written from its data and hash-frozen before any other model
was opened ([`analysis/PREDICTIONS_from_qwen.md`](analysis/PREDICTIONS_from_qwen.md)). Their thresholds were set
so that Qwen met all nine. Gemma met 2, SmolLM3 met 4 and the scratch model met 2 of its 5.

<details>
<summary>Prediction scorecard</summary>

| # | Prediction (from Qwen) | Gemma | SmolLM3 | Scratch |
|---|---|:-:|:-:|:-:|
| P1 | Atomic-only primitive written when first, not later | no | yes | yes |
| P2 | Later-slot substitutions are of the same kind | yes | yes | &mdash; |
| P3 | At least 70% of junction failures write a trained successor | no | no | no |
| P4 | Close wording raises failure | yes | yes | &mdash; |
| P5 | Margin ordering U &gt; X &gt; L | no | no | no |
| P6 | Described primitive decodable at 0.75 depth when the model fails | no | no&dagger; | &mdash; |
| P7 | Gap L &gt; gap X in 6 of 8 seeds | no | no | yes |
| P8 | Depth P &gt; U &gt; X, and gap P &gt; gap U | no | yes | no |
| P9 | Later-fitting runs fail more | no | no | &mdash; |

&dagger; It passes at layer 26 and fails at layer 27, which was the layer fixed in advance. The full report
gives the layer table.

**What held:** slot binding and the wording effect replicate in every model. **What did not:** L being worst in
nearly every seed, the margin ordering and the link with fitting speed look specific to Qwen.

</details>

## 8. The looped model

[Inkling 2 Mini][inkling] differs from the other models in the way that matters most for this question. It has
24 stored layers in four blocks of six. The two middle blocks run **three times per token with shared weights**,
which gives 48 layer applications per token. Each later pass receives a gated message from the one before. It is
a mixture-of-experts model, with 26.4B parameters in total and 3.4B active. The pass count is fixed: reasoning
effort 0 does not turn the loop off.

```mermaid
flowchart LR
    T[token] --> A["block 1<br/>6 layers"]
    A --> B["blocks 2–3<br/>12 layers, shared weights"]
    B -- "pass 1 → 2 → 3<br/>(gated message)" --> B
    B --> C["block 4<br/>6 layers"]
    C --> N[next token]
```

The four arms differ in how much of a composition is written out between primitive names. P writes almost
nothing; U writes a predictable scaffold; X writes a dependency on the previous step. A model that computes more
per token might rely less on that scaffold. Three questions were written into
[`analysis/INKLING_QUESTIONS.md`](analysis/INKLING_QUESTIONS.md), and how each outcome will be read into
[`analysis/INKLING_OUTCOMES.md`](analysis/INKLING_OUTCOMES.md), before any Inkling main score existed. Each is
compared world by world against the mean of the three open pretrained models:

1. **Does extra computation per token reduce the cost of a short interface?**
   - Measure: the P&minus;U next-name penalty, given the correct prefix.
   - Open-model baseline: +6.8 [+1.3, +12.3].
   - Stated hypothesis: Inkling's value is lower.
2. **Does a learned interface transfer to a new structural role?**
   - Measure: the X&minus;L excess field loss when an atomic-only primitive is first used as a predecessor.
   - Open-model baseline: positive in 24 of 24 model-world pairs.
   - Stated hypothesis: still positive.
3. **Does looping change how accuracy falls with program length?** This looks at depths 4&ndash;8 and their
   failure classes. No direction is stated.

There is only one looped model, and it is also a chat model trained by a different recipe, so a difference here
would describe this model, not looping as such. Two cleaner follow-ups exist:

- **Inkling 2 Mini Base:** the base checkpoint the chat model was post-trained from. It would remove the
  chat-versus-base difference.
- **A variable-loop research checkpoint:** trained with one to five passes, so the pass count can be changed at
  evaluation with the weights fixed. That would be a direct intervention on depth.

## 9. Limitations

- **Small, synthetic and narrow.** The models are 2&ndash;3B parameters, fine-tuned on a few thousand examples
  in an invented language. The task is to *write* a program from ordered instructions. The model never computes
  intermediate values, so depth results concern writing long programs, not multi-step reasoning.
- **One coverage level.** The primary split was run only at k2. At 3 or 7 trained successors per primitive, X was
  already at ceiling in the pilot. The finding is "no large closure effect where a gap exists", not "no effect
  anywhere".
- **Seeds are worlds.** Eight shared worlds give wide intervals for single models. SmolLM3's interval missed the
  null band by 0.17 points.
- **Gate reading.** The plan did not say whether the 95% gate applies to arm means or to every seed. Arm means
  were fixed before unblinding. Gemma and the scratch model each have one or two runs below 95% IID. The verdict
  is the same under both readings.
- **Platform.** Gemma, SmolLM3 and the scratch model ran on rented GPUs after a pre-stated cross-platform check
  failed as written. Every contrast is within one model on one machine. The difference is recorded in the lab
  notebook.
- **Not done.** The plan called for a mixed logistic model. It could not be fitted (several cells sit at exactly
  100%), and a per-seed log-odds check replaces it. Probes cover only the final checkpoint and the IID and Pair
  items.

## 10. How the study was run

<details>
<summary>Blinding, launch gates, data retention, and the independent audit</summary>

- **Written before the main runs.** [`docs/PLAN.md`](docs/PLAN.md) fixed the arms, splits, seeds, gate and
  decision rule before any main run. Every later change is in a dated table with its reason and who decided it.
  The plan is a dated document in this repository, not an external registration.
- **Calibration blind to the outcome.** Training-set size was chosen from atomic and IID accuracy only. One
  exception is disclosed in the plan: Pair scores in arm X on three *pilot* worlds were seen during a futility
  check before the main batch.
- **Launch gate.** No job list could start until each distinct configuration had trained for 3 steps and passed
  a data-retention contract. The queue re-checked every source file's hash before each job.
- **Keep everything.** Each run saved, at every evaluation point:
  - per-item outputs;
  - teacher-forced log-probabilities with the top 20 alternatives;
  - adapters;
  - optimizer and RNG state.

  Final hidden states were also saved for a fixed probe set. Failed attempts were kept: about 190 GB in all.
- **Staged unblinding.** The analysis scripts and reading rules were hash-recorded in the lab notebook before
  the Gemma, SmolLM3 and scratch scores were opened. Every script written afterwards is labelled post hoc.
- **Transfers verified.** All 26,852 files (157 GB) from the rented GPUs were checked against a sha256 manifest
  taken on the pod, before the cloud volume was deleted.
- **Independent audit.** OpenAI's Codex re-checked the results against the raw run files, without using this
  repository's analysis scripts:
  - It rescored all 355,520 final generations from token ids and re-executed every program. There were no
    disagreements.
  - It recomputed 16,831 reported numbers. All six differences come from one floating-point &minus;0.0 counted
    as negative by one script and as zero by the other.

  See [`analysis/results/independent_audit_20261212/`](analysis/results/independent_audit_20261212/).
- **The lab notebook.** [`docs/STAGE0.md`](docs/STAGE0.md) is the dated record of every pilot, failure and
  decision. The public copy omits account balances, cloud resource ids and a few personal details.

</details>

## 11. Reproducing

```bash
pip install -e .        # plus torch, transformers, peft, scipy, pandas, scikit-learn, matplotlib
pytest                  # generator, compiler and parser round trips (37 tests)

python scripts/make_data.py --seeds 0 1 2 3 4 5 6 7 --n-composed 500 1000 2000 --coverages k2
python scripts/launch_gate.py configs/jobs/main_qwen_gc.json      # 3-step contract check
python scripts/run_queue.py   configs/jobs/main_qwen_gc.json      # refuses without a passing gate record
python analysis/analyze_main.py configs/jobs/main_qwen_gc.json    # per-model decision-rule report
python analysis/decision_rule.py decision.json analysis/results/main_*/summary.json
python analysis/make_figures.py                                   # figures in this README
```

- **Exact environments** are in `configs/env/`.
- **Source matches what ran.** Every source file the main runs imported is byte-identical to the sha256 that
  each run recorded. The two Tinker trainers were later patched for the Inkling batch, in evaluation sampling
  only.
- **Machine-specific paths.** Two are hard-coded: the venv path in `scripts/jobs_common.py` and the Tinker key
  file location in `src/algenv/tinker_common.py`. No key is in the repository.

<details>
<summary>Repository layout</summary>

| Path | Contents |
|---|---|
| `src/algenv/` | World and program generator, the four compilers, parser, interpreter, scorer, trainers (local LoRA, from-scratch, Tinker), evaluation, provenance and retention contracts |
| `scripts/` | Data generation, job lists, launch gate, queue runner, calibration decision, tokenizer and leakage checks |
| `analysis/` | Analysis scripts. `analyze_main.py` applies the decision rule; the rest say in their docstrings whether they are exploratory or post hoc |
| `analysis/results/` | Per-model reports, the cross-model decision, exploratory cuts, probes, prediction scores, the independent audit |
| `configs/` | Study config, every job list that ran, pinned package versions and model-file hashes |
| `gate/records/`, `calib/` | Launch-gate records and calibration decisions |
| `data/name_pool.json` | The frozen pool of invented names; everything else in `data/` regenerates from the seed |
| `docs/` | The plan, the lab notebook, and the working rules the agents followed (`AGENTS.md`) |
| `tests/` | Round-trip and generator tests |

</details>

## 12. Use of AI

Large language models were used throughout.

**Anthropic's Claude, through Claude Code**, did the following:

- wrote the code in this repository;
- ran the training and evaluation jobs on the local GPU, on Runpod and on Tinker;
- wrote the analysis scripts and figures;
- drafted the plan, the lab notebook and the reports.

**The two literature reviews** that the plan cites were made with ChatGPT Deep Research and with Claude
(Fable 5.2) using its Research tool.

**Google's Gemini** reviewed the plan in two rounds. The changes adopted from those reviews are the rows marked
"Review" in `docs/PLAN.md`.

**OpenAI's Codex** independently audited the results after unblinding (&sect;10). It also proposed the
correct-prefix and field-loss measures used in &sect;4, &sect;5 and &sect;8.

**My role.** I directed the work. I approved the design and decision rule before any main run, and I made the
decisions recorded as "User" in `docs/PLAN.md` and `docs/STAGE0.md`. Among them:

- adding Inkling;
- making k2 the primary coverage level after the pilot;
- running the k2 batch as a declared probable null;
- moving the later runs to Runpod;
- accepting the platform-check difference;
- running Inkling for its architecture.

The results rest on the saved per-item outputs and the scripts in `analysis/`, which can be rerun. They do not
rest on any model's assertion. Responsibility for the content, and for any error that remains, is mine.

---

<sub>MIT licensed; see <a href="LICENSE">LICENSE</a>.</sub>

[qwen]: https://huggingface.co/Qwen/Qwen3.5-2B-Base
[gemma]: https://huggingface.co/google/gemma-4-E2B
[smol]: https://huggingface.co/HuggingFaceTB/SmolLM3-3B-Base
[inkling]: https://thinkingmachines.ai/news/inkling-2-mini/
