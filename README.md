# Does a closed interface make language models compose better?

A fine-tuning experiment on compositional generalization, with the design and decision rule fixed in writing
before the main runs. It asks whether models generalize
better to unseen combinations of operations when the interface is **algebraically closed**, meaning every
operation reads and writes the same kind of slot. The alternative is a **bespoke** interface, where each
operation has its own input and output fields and chaining two of them means wiring one to the other.

**Result: inconclusive, close to null.** The closed interface had the smallest generalization gap in every
model, but the advantage over the bespoke interface was small: +1.5 to +4.3 points against a pre-specified
bar of 10. On the primary split, a control arm with the bespoke vocabulary but no cross-step wiring did *worse*
than the bespoke arm, so the cost there is not junction wiring.
See [RESULTS.md](RESULTS.md).

## The question

Published studies of compositional generalization do not separate the interface's algebraic structure from
pretraining exposure, syntax familiarity, program length and observability. This experiment holds all four
fixed. It uses a synthetic world of 30 list-to-list primitives with invented names. Each task is an ordered
English description of a chain of primitives, and the model writes the program. The same latent program is
compiled into four target interfaces, the **arms**:

A real test item (seed 0, `iid-0000`):

> Task: flip the order of the items, then keep even numbers, then order the elements from largest to smallest.

| Arm | Target program | What changes |
|---|---|---|
| **U**, uniform (closed) | `pitif ( rulef : x ) ; faban ( rulef : @ . vegik ) ; sagut ( rulef : @ . vegik ) ; return @ . vegik` | One shared input field and one shared output field for every primitive |
| **X**, bespoke, crossing | `pitif ( dolaj : x ) ; faban ( widiz : @ . petif ) ; sagut ( sorif : @ . nazad ) ; return @ . surub` | Each step names its own input field *and the previous primitive's output field* |
| **L**, bespoke, local | `pitif ( dolaj : x ) . petif ; faban ( widiz : @ ) . nazad ; sagut ( sorif : @ ) . surub ; return @` | X's field names, but each step names only its own fields (control) |
| **P**, pipe | `pitif \| faban \| sagut` | Shortest form (brevity) |

`@` is the previous step's result. U, L and X have the same syntax and the same token count per program. All
names are invented and resampled for every seed.

- **Train:** single primitives plus chains built only from an exactly 2-regular graph of trained junctions.
- **Test:** depth-3 chains containing exactly one unseen junction (the primary split), against IID chains whose
  junctions were all trained.
- **Gap:** IID accuracy minus held-out-pair accuracy.
- **Contrasts:** closure = gap X − gap U; wiring = gap X − gap L; vocabulary = gap L − gap U;
  brevity = gap P − gap U.
- **Score:** exact program match, from single-shot greedy decoding.

## Models and runs

| Model | Where | Runs |
|---|---|---|
| Qwen3.5-2B-Base, LoRA | Local RTX 4090 | 4 arms × 8 seeds |
| Gemma 4 E2B, LoRA | Runpod RTX 4090 | 4 arms × 8 seeds |
| SmolLM3-3B-Base, LoRA | Runpod RTX 4090 | 4 arms × 8 seeds |
| 7.5M-parameter transformer trained from scratch (no pretraining exposure; not counted in the rule) | Runpod RTX 4090 | 4 arms × 20 seeds |
| Inkling 2 Mini, LoRA via Tinker (looped mixture-of-experts) | Tinker API | Calibrated; main batch not yet run |

Arms are compared within a model, so a model's runs never split across machines.

## How it was run

- **Design fixed in advance.** [`docs/PLAN.md`](docs/PLAN.md) fixed the arms, splits, seed counts, gate and
  decision rule before any main run. It is a dated document in this repository, not an external registration.
  It also records every later change, with its date and reason.
- **Calibration blind to the outcome.** Training-set size was chosen per model from atomic and IID accuracy
  only (`scripts/calibrate_select.py`). The held-out splits were never opened during calibration. One
  exception is disclosed in PLAN: pilot Pair scores in arm X on three pilot seeds were seen during a futility
  check, which is how the near-null outcome was predicted before the main batch.
- **Launch gate.** No job list could start until every distinct configuration had trained for 3 steps and passed
  a data-retention contract (`scripts/launch_gate.py`, `src/algenv/contracts.py`). The queue re-checked source
  hashes before every job (`scripts/run_queue.py`).
- **Keep everything.** Each run saved per-item outputs and teacher-forced log-probabilities with the top-20
  alternatives at every evaluation point. It also saved adapters, optimizer and RNG state, and final hidden
  states for a fixed probe set. Failed attempts were kept.
- **Staged unblinding.** Qwen was analysed first. Nine predictions were then written from its data, and the
  analysis scripts were hash-frozen, before any other model's scores were opened
  ([`analysis/PREDICTIONS_from_qwen.md`](analysis/PREDICTIONS_from_qwen.md)). Most predictions did not
  replicate, and the report says so.
- **The full record.** [`docs/STAGE0.md`](docs/STAGE0.md) is the dated lab notebook: pilots, calibration,
  infrastructure failures and fixes, and every decision. The public copy is as written, except that account
  balances, cloud resource ids and a few personal details were removed.

## Repository layout

| Path | Contents |
|---|---|
| `src/algenv/` | World and program generator, the four compilers, parser, interpreter, scorer, trainers (local LoRA, from-scratch, Tinker), evaluation, provenance and retention contracts |
| `scripts/` | Data generation, job lists, launch gate, queue runner, calibration decision, tokenizer and leakage checks |
| `analysis/` | Analysis scripts. `analyze_main.py` applies the decision rule for one model; the others are labelled exploratory or post hoc in their docstrings |
| `analysis/results/` | Per-model reports and summaries, the cross-model decision, exploratory cuts, probe results and an independent re-check |
| `configs/` | Study config, every job list that ran, and pinned package versions and model-file hashes |
| `gate/records/`, `calib/` | Launch-gate records and calibration decisions |
| `data/name_pool.json` | The frozen pool of invented names. Everything else in `data/` regenerates from the seed |
| `docs/` | Plan (fixed before the main runs), lab notebook, and the working rules the agents followed (`AGENTS.md`) |
| `tests/` | Round-trip and generator tests (`pytest`) |

The run outputs themselves (about 160 GB of per-item arrays, adapters and hidden states) are not in the
repository. Every number in `RESULTS.md` is produced from them by a script in `analysis/`.

## Reproducing

```bash
pip install -e .                          # plus torch, transformers, peft, scipy, pandas, scikit-learn
                                          # exact versions: configs/env/local_windows_pip_freeze_20261210.txt
pytest                                    # generator, compiler and parser round trips
python scripts/make_data.py --seeds 0 1 2 3 4 5 6 7 --n-composed 500 1000 2000 --coverages k2
python scripts/launch_gate.py configs/jobs/main_qwen_gc.json
python scripts/run_queue.py   configs/jobs/main_qwen_gc.json
python analysis/analyze_main.py configs/jobs/main_qwen_gc.json
python analysis/decision_rule.py decision.json analysis/results/main_*/summary.json
```

- Every source file the main runs imported is byte-identical to the sha256 each run recorded (checked for all
  four models). The two Tinker trainers were patched afterwards for the Inkling batch (evaluation sampling only;
  see `docs/STAGE0.md`). `configs/env/` holds the pinned environments.
- Paths are machine-specific in two places: the Windows venv path in `scripts/jobs_common.py`, and the location
  of the Tinker API key file in `src/algenv/tinker_common.py`. The key itself has never been in the repository.

## Use of AI

Large language models were used throughout. Anthropic's Claude, through Claude Code, did the following:

- wrote the code in this repository;
- ran the training and evaluation jobs on the local GPU, on Runpod and on Tinker;
- wrote the analysis scripts;
- drafted the plan, the lab notebook and the reports.

I directed the work. I approved the design and the decision rule before any main run, and I made the decisions
recorded as "User" in `docs/PLAN.md` and `docs/STAGE0.md`. Among them were adding Inkling, making k2 the
primary coverage level after the pilot, running the k2 batch as a declared probable null, and moving the later
runs to Runpod. I also accepted the platform-check difference, and I decided to finish the Inkling batch.

Google's Gemini reviewed the plan in two rounds. The changes taken from those reviews are the rows marked
"Review" in `docs/PLAN.md`. After the results were in, OpenAI's Codex independently re-scored the final
generations from the saved token ids, re-executed every program, recomputed 16,831 reported numbers (six
disagreements, all one floating-point sign) and re-hashed every file copied back from Runpod; see
`analysis/results/independent_audit_20261212/`.

The results rest on the saved per-item outputs and the scripts in `analysis/`, which can be rerun, and not on
any model's assertion. Responsibility for the content, and for any error that remains, is mine.

## License

MIT. See [LICENSE](LICENSE).
