# Does a closed, uniform interface make models compose better? Study plan

Status: **v5, 2026-12-08. Stage 0 done (see STAGE0.md). The primary level is now k2, adopted after the
seed-900 pilot showed arm X at ceiling at k7; the main batch is declared in advance as a probable null.**

**v5 summary (decided by the user after stage 0):**
- At k7 (sparse) and k3, held-out pairs were as easy as seen ones in arm X for all four local models.
- At k2 a Pair gap appears, but it is a sequence prior: the model writes a trained successor instead of the
  prompted primitive. Junction-wiring errors are about 1 in 26 failures.
- Futility: the gap in X is under the 10-point bar in every model checked (Qwen mean over three seeds 8.9,
  SmolLM3 4.0, Granite 7.7). The closure effect cannot exceed it unless U's Pair beats its IID.
- The k2 batch (U, L, X, P) runs anyway, labelled as a probable null. It measures the closure null precisely,
  and also the P-vs-U brevity effect: P's gap was 29.7 points against X's 8.7 on the same seed.
- Gemma 4 E2B stays. Its slowness was a GPU-memory spill that micro-batching fixes, as it does for every
  3B-class model.

- Confirmed: the core contrast (uniform closure), LoRA fine-tuning, ordered-English task prompts, a
  from-scratch model, Inkling 2 Mini through Tinker, base checkpoints for the local models, 30
  primitives with an atomic-only split, and committing to batch A before deciding on B and C.
- v3 and v4 fold in two rounds of external review (Gemini) and the Tinker constraints. Changes are
  listed at the end.

## Question

Hypothesis under test: compositional generalization is substantially stronger when the interface is
algebraically compositional.

Experiment 1 tests one sense of "algebraic": **uniform closure**. In a closed interface every operation
reads and writes the same kind of slot, so the text of each step depends only on that step. In a
bespoke interface each operation has its own input and output field, so chaining `f` then `g` means
wiring `f`'s output field to `g`'s input field, and the text at the junction depends on both.

Both source reports conclude that no published study isolates this from pretraining exposure, syntax
familiarity, length and observability. This experiment holds all four fixed.

## Design in one paragraph

A synthetic world of 30 pure list-to-list primitives with invented names. Each task is a chain of
primitives, described to the model as ordered English steps. The same latent program is compiled into
four target interfaces (arms). Models are fine-tuned per arm on single primitives plus a subset of
compositions, then tested single-shot, with no execution feedback, on held-out junctions and greater
depth. The model never sees list values; the interpreter exists for scoring and for later experiments.

## Arms

Example task: "sort ascending, then drop duplicates, then reverse". Names below are illustrative;
real ones are resampled per seed. `@` means "the previous step's result"; there are no numbered
registers, so deeper programs need no token that training never produced.

| Arm | Target text | What it isolates |
|---|---|---|
| **P** pipe | `zor \| mep \| vuk` | Price of brevity (P vs U) |
| **U** uniform | `zor ( kiv : x )`<br>`mep ( kiv : @ . tul )`<br>`vuk ( kiv : @ . tul )`<br>`return @ . tul` | Closed: one shared input field, one shared output field |
| **L** bespoke, local | `zor ( kiv : x ) . tul`<br>`mep ( dap : @ ) . fos`<br>`vuk ( jeb : @ ) . wuf`<br>`return @` | Per-primitive fields, but each line depends only on its own primitive |
| **X** bespoke, crossing | `zor ( kiv : x )`<br>`mep ( dap : @ . tul )`<br>`vuk ( jeb : @ . fos )`<br>`return @ . wuf` | Per-primitive fields, and each junction depends on both neighbours |

- U, L and X share one syntax, one vocabulary size per program, and the same token count per program.
- **Tokenization rules.** Delimiters are space-separated so every name is preceded by a space in every
  arm. Stage 0 checks, per tokenizer, that each name tokenizes identically in every position it can
  occupy and that whole-program token counts are equal across U, L and X. The name pool excludes real
  words and common code tokens, and no two names share a first sub-token.
- **U vs X is the test of the hypothesis.**
- **L is the control that says why.** L has X's extra vocabulary but no cross-step dependency. If L
  matches U, the cost in X comes from junction wiring. If L matches X, it comes from vocabulary load
  and the composition story is wrong.
- `return @ . <field>` in X is a built-in second control: it recalls the previous primitive's output
  field across a line break with no successor primitive competing.
- Every primitive's fields appear in its single-primitive examples, so a held-out junction is the only
  new thing at test time and is derivable in every arm.

## Task, splits and scoring

- **Primitives:** 30 pure list-to-list functions, listed in the appendix. 27 are *composed*
  primitives; 3, drawn at random per seed, are *atomic-only* and appear in training at depth 1 only.
- **Prompt:** the ordered English steps, identical across arms, 3 phrasings per primitive.
- **Junction graph:** among the 27 composed primitives, trained ordered pairs form an exactly
  k-regular directed graph, so every primitive has the same number of trained predecessors and
  successors. `A → A` never occurs. `A → B → A` is allowed when both pairs are trained.
- **Coverage (planned factor, 2 levels):**

| Level | Trained successors per primitive | Trained pairs | Distinct depth-3 chains | v5 role |
|---|---|---|---|---|
| **k2** | 2 of 26 (8%) | 54 | 108 | **Primary (batch A)** |
| k3 | 3 of 26 | 81 | 243 | Pilot only (X at ceiling) |
| Sparse (k7) | 7 of 26 (27%) | 189 | 1,323 | Pilot only (X at ceiling); not run |
| Dense (k20) | 20 of 26 (77%) | 540 | 10,800 | Not run |

- All four levels are nested: k2 and k3 are the first 2 and 3 of the same 20 matchings whose first 7 form sparse.
- **IID at k2 and k3.** There are too few chains for 300 distinct ones. A quarter of the chains are held out of
  training (k2: 27, k3: 60), and 300 IID items are drawn over them with phrasings without replacement within a
  chain. So IID has 300 distinct prompts but an effective sample of 27 chains; analyses cluster by chain.

- **Training set:** for the 27 composed primitives, depth 1 : 2 : 3 in a fixed 10 : 30 : 60 mix, built
  only from trained pairs. Both coverage levels get the same number of examples and optimizer steps,
  so a sparse pair is seen more often than a dense one. Comparisons across coverage levels are
  therefore descriptive; the tested contrasts are between arms within a level.
- **Atomic-only top-up.** Left alone, an atomic-only primitive would appear about 28 times less often
  than a composed one (at 2,000 examples: about 7 occurrences against 184). Extra depth-1 examples are
  added so every primitive occurs equally often in training. A depth-1 example has only 3 surface
  forms, so this is repetition; it keeps a failure on the Atomic-only split from being a plain
  exposure deficit.
- **Loss** on target tokens only.

| Test set | Content | Items | Role |
|---|---|---|---|
| Atomic | depth 1, every primitive and phrasing (these are training items) | 90 | Gate |
| IID | unseen depth-3 chains, all pairs trained | 300 | Gate and baseline |
| **Pair** | depth-3 chains with exactly one held-out pair, half at step 1→2 and half at 2→3 | 300 | **Primary** |
| Pair, depth 2 | the held-out pair alone | 150 | Secondary |
| Atomic-only | depth 2–3 chains containing one atomic-only primitive, balanced over its position | 180 | Secondary; mirrors the command hold-out in report 1's bash study |
| Depth | depth 4–8, all pairs trained | 100 per depth | Secondary |
| Depth + pair | depth 4–8 with one held-out pair | 100 per depth | Secondary |

About 2,000 test items per seed. With 300 items the per-seed standard error on Pair accuracy is at
most 2.9 points.

- **Scoring.** The prompt fixes the intended program, so the primary score is **exact program match**:
  the parsed output has the same primitive sequence and the same wiring as the target. Execution on 16
  hidden input lists is also recorded, to report outputs that are functionally right but structurally
  different, and to catch parser errors. Execution alone is not the score: commuting pairs and lists
  that collapse to empty would let wrong programs pass.
- **Failure classes,** each located by step: unparseable; wrong primitive; wrong order; wrong length
  (early or late return); wrong own input field; wrong previous-output field, split into "belongs to a
  trained predecessor of this step" (the signature of junction memorization), "this step's own" and
  "other"; wrong return field.
- **Continuous outcomes,** teacher-forced: log-probability of each primitive name (comparable across
  all four arms) and of each field name, summed over the name's tokens.

## Models

| Model | Where | Format | Why |
|---|---|---|---|
| `Qwen/Qwen3.5-2B-Base` | 4090 | Plain completion | Base of the model used in report 1's bash study; hybrid linear/full attention |
| `google/gemma-4-E2B` | 4090 | Plain completion | Second family; base checkpoint; 5.1B parameters including vision and audio |
| `HuggingFaceTB/SmolLM3-3B-Base` **(open)** | 4090 | Plain completion | Third family; text-only standard transformer |
| `thinkingmachines/Inkling-2-Mini` | Tinker | Chat, reasoning effort 0 | Fourth family; 26.4B total, 5.4B active per token; looped mixture-of-experts |
| Scratch transformer, 5–10M parameters, word-level vocabulary, rotary positions | 4090 | Plain | Zero exposure to any syntax |

- **Base checkpoints, plain completion** for the local models. The earlier draft named instruct or
  reasoning checkpoints while specifying no chat template; this resolves that. `granite-4.1-3b-base`
  is the alternate third model (its 4.2 release has no base checkpoint listed).
- **Inkling is the exception.** Its docs say it produces complete assistant messages and does not
  continue a partial one, so the task goes in a user message and the program is the assistant message.
  Effort 0 steers away from reasoning but is not a hard switch; any reasoning text at test time is
  recorded and the final message is what gets scored.
- Arms are compared within a model, so the format difference does not touch the tested contrasts.
  Inkling differs from the local models in size, architecture, format and training stack at once, so
  it counts as one more model for replication and is not read as a scale effect.
- Stage 0 checks for each local model: text-only loading under transformers 5.15, LoRA target modules
  (including Qwen's linear-attention projections), memory and speed.
- **Stage 0 results:**
  - Gemma loads text-only as `Gemma4ForCausalLM`, with logits identical to the multimodal class.
  - Qwen3.5 needs triton-windows' bundled TinyCC and Hub kernels off (`algenv.env_setup`).
  - At batch 32 the 3B-class models exceed 24 GB at peak and spill to system RAM. All local runs except Qwen
    use micro-batches of 8, with the same effective batch of 32 and token-share-weighted chunk losses:
    Gemma 0.79, SmolLM3 0.62 and Qwen 0.32 s/step.
  - Granite was tried and set aside; it is not part of the study.

### Tinker specifics (from the docs, read 2026-12-08)

- **Model ID:** `thinkingmachines/Inkling-2-Mini:peft:65536:free`. Train, sample and prefill are listed
  at $0.00, with a 64K context limit and unstated rate limits. Prepaid accounts need a positive
  balance to use it. The paid ID is $0.75 per million training tokens and $0.50 per million sampled.
- **If the free tier is too slow,** a rough paid figure is $3 per run (assuming 2,000 training
  examples of about 100 tokens for 10 epochs, and 6 eval points), so about $200 for 64 runs. Timed
  and re-estimated in stage 0. Paying is the user's call.
- **Training:** `create_lora_training_client(base_model, rank, seed, ...)`, cross-entropy with 0/1
  token weights, AdamW. Per-token log-probabilities come back from each training step.
  `compute_logprobs` and `sample` (with top-k) cover evaluation.
- **Checkpoints:** adapters download as PEFT `adapter_model.safetensors`. The free plan allows 100
  checkpoints or 100 GB per organization, and a session that hits the cap stops. So every checkpoint
  is downloaded to R:, hash-checked, and only then removed from the service. Stage 0 checks what the
  account already holds and which checkpoint types count (state, sampler, external), and sets a
  ceiling on remote checkpoints held at once.
- **Not available through Tinker:** hidden states, gradient norms, RNG state, a documented guarantee
  of deterministic training, and a download for optimizer state. Final optimizer states stay on the
  service only as far as the cap allows; any that cannot be kept are listed as not retained. Inkling
  also will not fit the 4090 for local probing (about 20 GB checkpoint, 32 GB recommended). These gaps
  are named in the write-up.
- **Stage 0 checks for Tinker:**
  - whether `tinker` and `tml-renderers` install under Python 3.14, and the renderer name for
    Inkling 2 Mini (the pages read name one only for Inkling 2 Small);
  - token parity across arms on the rendered chat sequence, not the bare program;
  - what the effort-0 rendering puts in the assistant turn. Loss weight is 1 on every assistant
    token, including any empty-reasoning delimiter, so the model learns to answer without reasoning;
  - whether teacher-forced top-k alternatives are really returned (the docs show them on `sample`
    via `topk_prompt_logprobs`; `compute_logprobs` returns one value per token);
  - time for one complete eval pass. About 2,000 items need a decode and a teacher-forced call each,
    per eval point, so evaluation is the likely free-tier bottleneck. The thinning fallback under
    "Data kept" is decided from this number;
  - which checkpoints each save and each eval creates. Sampler and state checkpoints are deleted as
    soon as the adapter is local and the eval is done.
- **Stage 0 results (driver: `algenv.train_tinker`, runs in WSL):**
  - Free tier works; about 11 s per 32-item step, an estimated 3–4 h per run.
  - Greedy decoding at temperature 0 is deterministic. Top-20 prompt logprobs equal training-side logprobs.
  - `cross_entropy` sums over tokens, so weights are scaled by 1 / target tokens per batch, matching the local
    per-token mean and making clip 1.0 act on comparable norms.
  - The unembedding is not adapted (`train_unembed=False`), as locally.
  - Sampler checkpoints are 742 MB; they are downloaded in the background, hashed, then deleted.
  - Downloading a training state yields adapter weights only, so **optimizer state is not retained locally**.
    Final states stay on the service while the 100 GB cap allows (about 45).
  - **Checkpoint storage switched to the paid plan (user, 2026-12-10).** Measured that day: 27 checkpoints,
    54.4 GB, of which 24 final training states at 2.18 GB each (52.3 GB), 2 sampler checkpoints left by the
    stopped old-vs-pipelined test (0.73 GB each) and the live run's sampler checkpoint. Projected with every
    final state kept: about 76 GB at the end of calibration, about 98 GB after the main gate and the
    pipelining test, about 168 GB after the main batch, past the free 100 GB / 100-checkpoint cap, where a
    session saves one last checkpoint and stops. Paid storage is $0.10 per GB per month with no stated cap
    (docs, Checkpoint storage pricing page), about $17 a month at 170 GB. It is a storage setting only: the
    model ID stays `thinkingmachines/Inkling-2-Mini:peft:65536:free`, so every run stays on one version.
    **Nothing is deleted**: every final training state stays on the service, because it is the only copy of the
    optimizer state and the only way to resume a run exactly (`create_training_client_from_state_with_optimizer`).
    Sampler checkpoints are still deleted after download and hash check, as before. Re-evaluating a saved
    adapter without the service state is possible in principle through the experimental external-weights
    upload (SDK ≥ 0.40); not relied on.
  - Untrained Inkling opens with `<|content_thinking|>` even at effort 0; the trained header is
    `<|content_text|>`.
- **Inkling is optional in v5:** run after the local batch if the user wants it.
- **At test time** Inkling results are reported twice: all outputs, and outputs with no reasoning
  text, so unrequested reasoning on a held-out junction is visible.
- **Key handling:** the launcher reads `C:\Users\johnz\Desktop\tinker-api-key.txt` at run time. The key
  is never copied into the repo, logs, or the provenance dump.

## Estimand and decision rule (fixed before any run)

- **Gate:** IID accuracy and Atomic accuracy on the 27 composed primitives, each at least 95%, in
  every arm, per model and coverage level.
- **Atomic-only gate,** separate: all 9 depth-1 items for the 3 atomic-only primitives correct. It
  governs only the Atomic-only split; pooling it with the main gate would let unlearned atomic-only
  primitives hide behind the other 27.
- **Gap:** for each arm, IID depth-3 accuracy minus Pair depth-3 accuracy.
- **Contrasts,** per model and coverage level, in percentage points:
  - closure effect = gap in X − gap in U (primary);
  - wiring effect = gap in X − gap in L;
  - vocabulary effect = gap in L − gap in U.
  The closure effect is the sum of the other two, so the wiring share (wiring ÷ closure) says how much
  of it is about composition.
- **Inference at the seed level.** Each seed gives one paired difference (the same latent programs are
  used in every arm). Report the mean, a t-interval across seeds and an exact sign-flip permutation
  p-value. A bootstrap over latent programs within seed is descriptive only. A mixed logistic model
  with an arm × split term is reported with average marginal effects, since log-odds near ceiling can
  reverse the direction of a probability-scale difference.
- **"Substantial support"** needs all of, in at least 3 of the 4 pretrained models, at a named
  coverage level:
  - closure effect at least 10 points, interval excluding zero;
  - at least 25% relative reduction in Pair error from X to U;
  - wiring effect with its seed-level interval excluding zero, and wiring share at least two-thirds
    (so L behaves like U, not like X, and noisy L runs cannot pass on a point estimate).
- If the closure effect clears the bar but the wiring share does not: **"vocabulary load, not
  composition"** when the share is one-third or less, **"mixed"** in between.
- **Null** means the closure effect is under 5 points with the interval inside ±10, in every gated
  pretrained model at both coverage levels.
- **Scratch model** is reported separately as the exposure check and does not count towards the 3.
- **Gate failures:** a model that fails the gate in any arm does not count. If fewer than 3 pretrained
  models pass at a coverage level, that level is inconclusive. No retuning after the main run.
- **If Inkling cannot finish** (rate limits, checkpoint cap, service change), it is reported as
  incomplete and the rule needs all 3 open pretrained models (Qwen, Gemma, SmolLM3; "local" in v5, wherever
  they run since v5.1).

- **v5 versions of the rule (one coverage level, Inkling optional):**
  - "Substantial support" needs the criteria above in all 3 open pretrained models (Qwen, Gemma, SmolLM3), or
    3 of 4 if Inkling runs.
  - "Null" means closure effect under 5 points with its interval inside ±10, in every gated pretrained model at k2.
  - **Inconclusive** is a named outcome: neither support nor null, for example a point estimate under 5 with an
    interval wider than ±10. Pilot seed SD of gap X was large (Qwen 0.3–17.6 over three seeds), so this is a
    real possibility at 8 seeds.
- **Seed count is fixed now:** 8 per pretrained model, 20 for scratch. It is not set from calibration, which
  reads no Pair scores. Adding seeds after the main run is not allowed. A follow-up with more seeds would be a
  new, separately labelled batch.
- **Exploratory breakdowns added 2026-12-09, after calibration IID data and before any main data:**
  every split is also reported by (a) error class per arm and (b) whether the chain revisits a primitive
  (A>B>A). Source: at n=1000 on pilot seeds, IID items on revisit chains failed 3.4% against 0.27% elsewhere
  (3 of 5 revisit chains failed in some run, against 7 of 76 others), and `wrong_return_field` occurred only in
  arm X (17 items, 16 from one Qwen run). Both rest on a handful of chains. They are labelled exploratory and
  do not enter the decision rule.
- **Stated before the main run (v5):** the expected outcome at k2 is the "null" row or below the support bar.
  The pilot gaps in X (8.9, 4.0, 7.7) cap the closure effect under 10 points unless U's Pair exceeds its IID.
  The rule above is unchanged and is applied as written.
- **Secondary contrast added in v5:** brevity effect = gap in P − gap in U, with the same seed-level inference.
  It is motivated by the pilot (P 29.7 against X 8.7 on seed 900), so it is labelled exploratory-confirmatory:
  the pilot seed is excluded, and the direction was seen before the run.
- **Failure-class reading at k2:** the share of Pair failures that output a trained successor of the previous
  primitive (sequence prior) is reported per arm next to the wiring classes.

| Outcome | Reading |
|---|---|
| U ≈ L, both well above X | Supports the hypothesis: junction wiring is what breaks novel compositions |
| U above L ≈ X | Vocabulary load, not composition structure |
| U ≈ L ≈ X, Pair near IID | Fine-tuned models handle bespoke glue; hypothesis unsupported in this regime |
| U ≈ L ≈ X, Pair well below IID (say 40–60%) | Held-out pairs are hard regardless of interface; counts against a closure benefit |
| U ≈ L ≈ X, Pair near zero | Floor; uninformative |
| X above U | Contradicts the hypothesis; reported as such |
| Effect only at sparse coverage | Closure matters when compositional data is scarce; state the condition |
| Effect in scratch model only, or pretrained only | The effect depends on pretraining; report by model |
| P above U | Brevity matters separately from closure |

**Scope of a null.** It would not speak to interactive agents with execution feedback, to structural
glue such as type adapters (X varies field names only), or to goal-level planning (the prompt already
lists the steps). The same limits make a positive result stronger.

## Runs

- **Seeds:** at least 8 for pretrained models (5 seeds cannot reach p < 0.05 under an exact sign-flip
  test), raised if pilot variance calls for it; at least 20 for the scratch model.
- **v5 batches,** run in this order on one frozen code version:

| Batch | Cells | Local LoRA runs | Tinker runs | Scratch runs | Answers |
|---|---|---|---|---|---|
| A | U, L, X, P at k2 | 96 (3 models x 4 arms x 8 seeds) | optional, 32 | 80 (4 x 20) | Closure null, wiring and vocabulary effects, brevity |
| — | sparse and dense | not run | | | Pilot: X at ceiling (STAGE0.md) |

- **Estimated local time** (re-estimated from the gate log; the untrained step-0 eval dominates):

  | Model | Per run | Main batch |
  |---|---|---|
  | Qwen | ~16 min | ~9 h |
  | SmolLM3 | ~27 min | ~14 h |
  | Gemma | ~40 min | ~22 h |
  | Scratch | ~3 min | ~4 h |

  - Main batch total: about 50 GPU-hours.
  - Calibration: about 18 h per size (two sizes expected).
  - Gates: about 3 h per job list.
  - All-in: about 4 days of GPU time, slower while the GPU is shared with games.
  - Since v5.1 only Qwen's main block runs locally; see "Where the runs execute" for the rest.
- v4's batches A–C (U, L, X at sparse and dense, then P) are superseded. The k7 ceiling is reported as a pilot
  finding, not as a main-study result.
- Seeds are not cut below 8.
- Each seed draws fresh names, a fresh junction graph, a fresh training sample and a fresh
  initialisation, shared across arms.
- Greedy decoding, fixed token budget, one attempt per task.

### Where the runs execute (v5.1, user decision 2026-12-10)

The local 4090 is needed for other use from 2026-12-11. Everything not yet started when the Qwen main block
ends moves to rented GPUs on Runpod. Nothing about the design, the arms, the seeds or the decision rule changes.

| Runs | Machine |
|---|---|
| All calibration so far; Qwen main (32 runs) | Local RTX 4090, Windows (done or finishing 2026-12-11) |
| Gemma main (32), SmolLM3 main (32) | Runpod RTX 4090, Linux |
| Scratch lr sweep (36+), scratch main (80) | Runpod RTX 4090, Linux |
| Inkling calibration and main | Tinker, driven from WSL on the local machine (no local GPU; unchanged) |

Rules, fixed before any Runpod run:

- **A model's main runs never split across machines.** Qwen is wholly local; Gemma, SmolLM3 and scratch are
  wholly on Runpod. Every contrast in the decision rule is between arms within a model, so the machine is
  confounded with model only, never with arm. Model-to-model differences were never a hypothesis; the report
  states which machine each model ran on. If a model's Runpod block cannot finish there, the whole block is
  rerun on one machine, not completed on another.
- **GPU: RTX 4090, Secure Cloud, $0.89 per GPU-hour** (user, 2026-12-11). The first choice was Community
  Cloud at $0.34, but on the night no community 4090 host was usable (two failed CUDA initialisation at the
  driver, one never started, one had no public IP; STAGE0.md). The 4090 is the card every calibration ran on.
  One pod per model (Gemma, SmolLM3, scratch), all in one data center on one shared network volume; GPU-hours,
  and so cost, do not depend on how many run at once. All Runpod GPUs are 4090s.
- **Same code.** The pod holds a byte copy of `src/`, `scripts/`, `configs/` and `data/` (no `.git`, no
  `scratch/`, no notes). Every hashed source file must have the sha256 recorded in the local gate records;
  no hashed file is edited for the move. `jobs_common.py` hard-codes `.venv/Scripts/python.exe`, so the pod
  gets a wrapper at that path that runs the pod's Python. Without a git repo the provenance git fields are
  empty; code identity on the pod rests on the per-run source hashes and `sources/` copies.
- **Same packages.** Python 3.14 and the exact versions of the local `pip freeze` (torch 2.11.0+cu128,
  transformers 5.27.0, peft 0.19.1 and the rest); Windows-only packages are listed as the known difference.
  Each pod gate attempt's `provenance.json` is diffed against a local one before any queue starts.
- **Same weights.** Base models at the pinned revisions, every file's sha256 equal to the local cache copy.
  No Hugging Face token, no Tinker key and nothing else secret goes on the pod.
- **Job lists.** One new list per model (`main_rp_gemma`, `main_rp_smollm3`), whose arguments are checked equal to
  the matching `main_pretrained` entries. `main_pretrained` itself never runs on the pod (it would rerun Qwen).
  The Qwen allocator setting (`PYTORCH_CUDA_ALLOC_CONF`) is not carried over; Linux has no shared-memory
  spill, and the 20 GB cap stays as in calibration for Gemma and SmolLM3.
- **Launch gate on the pod** for every list, as always. A gate record made on the local machine does not
  count for a pod list.
- **Platform check (pre-stated; uses the gate, no extra runs).** The pod gate's seed-0 attempts repeat the
  local `main_pretrained` gate's seed-0 attempts for Gemma and SmolLM3 (same seed, arm, size, 3 steps, full
  step-0 eval).
  - Must match exactly, or the model's list does not start: source hashes, package versions, data manifest,
    config apart from paths, and each step's batch items and target-token counts.
  - Numbers: SmolLM3 is bitwise repeatable locally, so its step-0 eval arrays and 3 training steps should be
    bitwise equal; Gemma should be inside its local run-to-run tolerance (step-0 eval arrays and step-1 loss
    equal, later losses within about 1e-3, STAGE0.md).
  - If a model's numbers are outside that, its calibration at the chosen size (12 runs, about 3 GPU-hours)
    is rerun on the pod and must pass the calibration rule before its main list starts. If that fails, the
    model fails the gate; the size is not re-searched on the pod without a new user decision. The rerun
    lists (`calib_rp_gemma_n500`, `calib_rp_smollm3_n1000`; same arguments as the local calibration, own
    phase folder `calib_rp_n<N>`) and the check script (`scratch/platform_check.py`, loss tolerance 1e-3)
    were written before any pod number was read.
  - The result of the check is reported whichever way it goes.
  - **Outcome and user decision (2026-12-11, after the check was read):** both models failed the check as
    the script applied it. Step-0 eval arrays and step-1 loss were bitwise equal in every arm; steps 2–3
    differed (Gemma 1.2–2.2e-3, SmolLM3 0.5–8.3e-3). Gemma's measured local run-to-run spread, same seed
    and code on the local machine, is up to 3.0e-3 at n500 (2.2–3.4e-3 at n1000), so the "about 1e-3" taken
    from STAGE0.md understated it and the pod lies inside it. SmolLM3 is bitwise locally, so its drift is a
    real platform difference, but its n1000 calibration passed with every seed at or above 98.8%. The user
    judged both close enough: the pod calibration reruns were stopped after 20 minutes (partial attempts
    kept) and both main lists started at 09:21 UTC without them. This is a post-check change to a
    pre-stated rule, and the report says so.
- **Scratch** has no main runs yet, so its lr sweep and main batch both run on the pod. The sweep rule is
  unchanged, with one edit: the lr 1e-3 cell at 2000 is no longer taken from the local result, because that
  would mix machines; if the sweep reaches 2000, that cell is rerun on the pod.
- **Data retention is unchanged.** Runs are written to a Runpod network volume, which outlives the pods. Every
  attempt folder (failed ones too), gate record, queue log and console log is copied to
  `R:\algebra-env\runs`, and a sha256 manifest of every file is compared on both sides. A pod is deleted when
  its queue ends; the network volume is deleted only after the manifests match and the user agrees.
- **Estimated cost** (from run times on disk): Gemma 8–12 GPU-hours, SmolLM3 about 9, scratch 4–6, gates and
  setup about 4: roughly 25–32 GPU-hours, **about $23–28** at $0.89, plus about $0.03 an hour for the 250 GB
  volume while it exists. With one pod per model the wall time is about 10–13 hours.

## Stages

0. **Build and check.** Generator, four compilers, parser, interpreter, scorer. Round-trip test for
   every arm. Tokenizer checks for all four pretrained tokenizers (Inkling's is already on disk).
   Load each local model and time one fine-tune. If `gemma-4-E2B` is a clear throughput or memory
   outlier on the 4090, it is swapped for `granite-4.1-3b-base` here, before any calibration result
   exists. One short Tinker run to confirm the free tier works
   on this account, time it, and exercise save, download and delete. `git init`, with the key path
   in `.gitignore` terms (nothing under the repo ever holds it).
   **Done 2026-12-08; findings in STAGE0.md.**
1. **Calibrate** at k2 only in v5 (all four arms), per model, on pilot seeds 901–909; seed 900 informed the
   level choice and is not used again. v5 procedure, fixed before any calibration run:
   - **Fixed for every model and arm:** LoRA r16/α32 on all decoder linears, lr 2e-4, AdamW, 5% warmup then
     linear decay, clip 1.0, batch 32 (micro-batches of 8 for Gemma and SmolLM3), 10 epochs, 5 evals plus
     step 0. Scratch: lr 1e-3, 60 epochs, otherwise the same.
   - **Size search** over n_composed ∈ {500, 1000, 2000} on seeds 901–903, all four arms. Start at 1000;
     if it passes, try 500, otherwise 2000.
   - **Passing** means mean atomic and IID accuracy (final eval) ≥ 97.5% in every arm, no seed under 96%,
     and the atomic-only gate. A model that fails at 2000 fails the gate.
   - **Pair, depth and atomic-only scores are not read** during calibration; the selection script reads only
     the atomic and IID rows.
   - **Scratch:** its lr and epochs were not tuned in stage 0 (one pilot run, IID 0.983 at k2). If it fails at
     2000, sweep lr ∈ {3e-4, 1e-3, 3e-3} at the smallest size, again reading only atomic and IID, and take the
     smallest lr that passes. If no lr passes at 500, repeat the sweep at 1000, then at 2000; scratch fails the
     gate only if no lr passes at any size (user, 2026-12-10; details in the v5 changes table). Scratch is
     reported separately and does not count towards the decision rule.
   - **Inkling (Tinker)** runs the same size search in parallel with the local queue, as its own job list
     (`calib_inkling_n<N>`, 4 arms × seeds 901–903) with its own gate. It uses no local GPU. It joins the
     decision rule only if it passes the gate and finishes the main batch.
   - **Inkling trainer pipelining (decided 2026-12-09, user).** The calibration trainer waits for each step's
     results before sending the next step, so most steps miss a Tinker clock cycle: measured from the logged
     `clock_cycle` of round-1 and round-2 runs, about 92% of steps take 2 cycles of about 5 s (median step
     10.3 s). Tinker runs one client's requests in submission order, so sending step k+1 before waiting on step
     k leaves the training math unchanged and should take 1 cycle per step. Calibration stays on the current
     trainer, so all its runs come from one version. The pipelined trainer is built as a separate copy, tested
     outside the queues, and gated for the Inkling main batch; the hashed job files are rewired only when no
     queue is live. It drains the pipeline before every eval and before the final save, and logs the clock
     cycle of both requests per step.
   - **Tinker training is not bitwise repeatable.** In all 5 gate-versus-full pairs with the same seed and
     batches, step-1 loss, expert-routing metrics and every step-0 eval array are identical, but the step-1
     gradient norm differs by 0.1–1.5% and step-2 loss by up to 0.57. The forward pass and greedy sampling are
     deterministic; the backward pass or optimizer is not. Same-config repeats of the unchanged trainer
     measure this spread before the pipelined copy is compared. Calibration sizes carry over to the pipelined
     trainer only if it passes this pre-stated check: step-1 loss bit-identical to the old code; step-1 grad
     norm and the loss trajectory inside the spread of the old-code repeats; final atomic and IID inside the
     seed spread; submission order fb(k), op(k), fb(k+1) and drains checked in the code. Seed-to-seed
     variance for Inkling therefore includes service nondeterminism, which is reported.
   - **Disclosure:** Pair scores in X at k2 were seen for seeds 900, 901 and 902 (futility check), and in P for
     seed 900. Seed 900 is not used again. Seeds 901 and 902 are used for calibration, which does not read Pair.
     No main seed's Pair score has been seen. LoRA rank, learning rate and step
   count are fixed here and are the same for every arm. Take the smallest training-set size at which
   atomic and IID accuracy average at least 97.5% with no pilot seed under 96%, in all arms at both
   coverage levels. The sweep covers U, L and X at both levels, so batch B can run later on the same
   frozen config; P gets one check at the chosen size. The rule is stated now so calibration cannot
   be tuned towards a result. Coverage
   levels are not adjusted on pilot Pair scores; a pilot ceiling in every arm is reported as a finding.
   Estimate seed variance, set the seed count, freeze the config.
2. **Launch gate.** A few steps of every cell × model with the real trainer (local and Tinker),
   checked against the data contract below.
3. **Main run,** then analysis from saved files only.
4. **Report.** Headline table, gaps by arm, model and coverage, depth curves, failure classes by step,
   junction log-probabilities, per-seed distributions.

## Data kept

Everything computed is kept; sizes are measured in stage 0 against 2.9 TB free on R:.

- Per seed: name maps, junction graphs, split manifests, generated train and test sets for every arm
  with latent-program ids.
- Per run: adapter (full weights for the scratch model) at step 0, every eval point and the end; one
  row per optimizer step (loss, learning rate, batch ids, per-token log-probabilities where returned).
- Local runs also keep gradient norms and final optimizer, scheduler and RNG state.
- Per eval point, per example, on every test set: teacher-forced per-token log-probabilities with
  top-k alternatives, float32. Greedy outputs with parse result, executed outputs, failure class and
  step are kept for every test set at every eval point by default. Thinning the depth 4–8 decodes to
  the final and two mid checkpoints is allowed only if stage-0 timing shows decoding dominates, and is
  then recorded with the measured cost.
- Final checkpoint, local models: hidden states at junction-token positions for a fixed 200-example
  probe set. Not available for Inkling.
- Provenance: command line, commit and diff, source copy, package versions, driver, Tinker SDK version
  and model ID. Failed attempts are archived, never overwritten.

## Follow-ups, not part of experiment 1

1. Dose-response: fraction of primitives with bespoke fields.
2. In-context regime: frozen models with interface docs in the prompt.
3. Input/output-example tasks with execution feedback, crossing closure with observability.
4. Structural glue and law violations: type adapters, pairs that need an exception form.

## Changes from v2

| Change | Source |
|---|---|
| Inkling 2 Mini added, trained through Tinker; Tinker constraints written in | User |
| Primary score is exact program match; execution is secondary | Review 1 |
| L is in the decision rule; seed-level inference; 8-seed floor; calibration buffer; marginal effects | Review 2 |
| 30 primitives, exact k-regular junction graphs, stated `A → B → A` policy, equal examples and steps across coverage | Review 3 (arithmetic checked: 20 primitives at 5 successors gives only 500 depth-3 chains) |
| Base checkpoints with plain completion for local models | Review 4 (checked on the Hub: Qwen3.5-2B is a fine-tune of its Base with 3:1 linear/full attention layers; gemma-4-E2B-it is 5.1B; granite-4.2-3b is a reasoning model) |
| Space-separated delimiters, whole-program token parity, filtered name pool | Review 5 |
| P at sparse coverage; atomic-only split; finer failure classes; primitive-name log-probability; fixed depth mix; balanced held-out position | Review, smaller points |
| Coverage justification corrected: report 1's 88% → 73% → 46% was command hold-out, not pair coverage. The atomic-only split now mirrors it directly | Review, proposal 2 |
| Not adopted as written: thinning intermediate decodes by default. Kept as a fallback that needs a measured cost | Data-retention rule |

## Changes in v4

| Change | Source |
|---|---|
| Design confirmed: batch A first, base checkpoints, 30 primitives with atomic-only split | User |
| Atomic-only primitives topped up to equal exposure; separate atomic-only gate; position-balanced Atomic-only test set | Review round 2, catch 1 (arithmetic checked: 6.7 against 184 occurrences at 2,000 examples) |
| The atomic-only gate governs only its own split, not the primary contrast | Mine: the primary contrast uses composed primitives only |
| Tinker stage-0 checks: eval-pass timing, top-k availability, effort-0 rendering and loss mask, checkpoint types; Inkling reported with and without reasoning text | Review round 2, catch 2 |
| Wiring effect must have its interval exclude zero | Review round 2, catch 3 |
| Test-set sizes fixed; primitive list added; P gets a sanity check, not a sweep; Gemma-to-Granite swap rule in stage 0 | Review round 2, smaller points |

## Changes in v5

| Change | Source |
|---|---|
| Primary coverage level k2, nested in sparse and dense; IID at k2 built from a quarter of the chains | User, after the stage-0 pilot: X at ceiling at k7 and k3 in all local models |
| Main batch: U, L, X, P at k2, declared a probable null with the futility numbers | User, after the k2 futility check |
| Brevity effect (P − U) is a secondary contrast; sequence-prior failures reported per arm | Pilot (P gap 29.7 against X 8.7) |
| Gemma kept; micro-batching for the 3B-class models. Granite briefly swapped in, then set aside | User; stage-0 memory measurement |
| Tinker: loss normalised per token, no unembedding adapter, optimizer state not retained locally | Stage 0 |
| Inkling optional | User |
| Tinker checkpoint storage on the paid plan; every final training state kept | User, 2026-12-10, after the storage projection |
| v5.1: runs not started when the Qwen main block ends (Gemma main, SmolLM3 main, scratch sweep and main) move to Runpod RTX 4090s; a model never splits across machines; pre-stated platform check from the pod gate; details in "Where the runs execute" | User, 2026-12-10: the local GPU is needed for other use. Decided when 24 of 32 Qwen main runs were done and no Gemma, SmolLM3 or scratch main run had started; no main Pair, depth or atomic-only score had been read |
| Scratch lr sweep read as: start at n_composed 500 (the smallest size in the search); lr ∈ {3e-4, 1e-3, 3e-3}, 4 arms × seeds 901–903, one job list and phase folder per lr and size (`calib_scratch_lr<lr>_n<N>`); at a size, take the smallest lr that passes. If no lr passes at 500, run the sweep at 1000; if none passes at 1000, at 2000. Every cell is run fresh on the machine the sweep runs on (Runpod since v5.1), including lr 1e-3 at 1000 and at 2000: the earlier local results for those cells came from older code or another machine and are not reused. Scratch fails the gate and is reported so only if no lr passes at any of the three sizes. Written before any sweep run, after scratch failed at 2000 (P iid only) | 2026-12-10; the rule did not say which size or what happens if no lr passes. Size escalation (500 → 1000 → 2000) set by the user, 2026-12-10 |
| Inkling main batch on a pipelined trainer (1 Tinker clock cycle per step instead of 2); calibration stays on the current trainer; equivalence check stated in stage 1 | User, 2026-12-09, after measuring cycles per step |
| Only X was looked at when picking the level; U and L were never trained before this plan | Mine, to keep the level choice blind to the contrast |

## Appendix: the 30 primitives

One description each; two more phrasings per primitive are written at build time. 20 preserve length,
8 shrink the list and 2 grow it, so deep chains rarely collapse to an empty list.

| Group | Primitives |
|---|---|
| Element-wise maps | add one to each; subtract one from each; double each; negate each; square each; halve each, rounding down; take each modulo 3; absolute value of each |
| Reorderings | reverse; sort ascending; sort descending; rotate left by one; rotate right by one; swap the first and last; swap adjacent pairs |
| Positional and cumulative | running sum; running maximum; add its position to each; difference from the previous element; subtract each from the maximum |
| Slices | drop the first; drop the last; keep the first three; keep the last three; keep elements at even positions |
| Filters | keep even numbers; keep positive numbers; remove duplicates |
| Growing | repeat each element twice; append the length |

## Sources

- `Do Algebraically Compositional Interfaces Make LLMs Generalize Compositionally_ Evidence Review as of December 2026.md`
- `deep-research-report.md`
- Tinker docs: <https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/index.md>,
  <https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/index.md>,
  <https://tinker-docs.thinkingmachines.ai/administration/checkpoint-storage-pricing/index.md>,
  <https://tinker-docs.thinkingmachines.ai/cookbook/inkling/index.md>
