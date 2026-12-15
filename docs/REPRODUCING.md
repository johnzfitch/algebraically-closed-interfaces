# Reproducing the research note

Start at the repository root. Use an unused output directory for each attempt. The first two commands need only
Python 3.11 or later. They work offline on a plain checkout.

## 1. Check the published result

```sh
python -B analysis/verify.py
python -B analysis/batch_a.py --out scratch/decision-01
```

The first command reads the [five named releases](../analysis/batch_a.py) and the
[case extracts](../analysis/review/README.md). It reconstructs integer success counts from per-run rates, pairs
the arms by world, recomputes 20 estimates, intervals and exact sign-flip tests, and checks the gates. It
applies PLAN to the four pretrained families under both gate readings. It also checks the word substitutions,
correct-prefix measures, paired Qwen readouts, [Inkling comparisons](../analysis/verify_inkling.py) and archive
hashes. This is a check of the released evidence. Replaying the scorer or the message parser requires the
original runs. The command writes no files.

Look for the closure estimates **+1.542, +4.125, +4.292, +0.250 and +16.167** in print order
(Qwen, Gemma, SmolLM3, scratch, Inkling). One
[documented Gemma sign-count difference](../RESULTS.md#process-and-corrections) is expected. Other numerical
discrepancies should stop the check. The last line is

```text
Batch A and Inkling verified (208 runs). PLAN verdict: inconclusive.
```

The second command invokes the original [decision script](../analysis/decision_rule.py) for the first three
pretrained models and scratch. It writes `scratch/decision-01/decision.json`. That replay retains the historical
sign counts and the provisional verdict before Inkling. Path
strings identify the selected summaries and can differ between machines. The
[archive guide](provenance/README.md) covers hash reconciliation and a strict JSON export for software that
rejects `NaN`.

## 2. Run the CPU tests and draw the figures

Use a separate environment. On Windows, use the Python launcher or the full interpreter path if the `python`
command is unavailable.

```sh
python -m venv .venv
```

Activate the environment with `. .venv/bin/activate` in a POSIX shell or `.\.venv\Scripts\Activate.ps1` in
PowerShell. Then run

```sh
python -m pip install -e ".[test,figures,analysis]"
python -m pytest -q
python analysis/make_figures.py --out scratch/figures-01
python analysis/make_inkling_figures.py --out scratch/figures-inkling-01
```

The package itself depends on NumPy. The optional groups add pytest, Matplotlib, SciPy, pandas and
scikit-learn. The synthetic Inkling tests use SciPy and skip if it is unavailable. No weight download, API key,
CUDA runtime or paid service is needed for these checks. The first figure command writes Figures 1–4 in
both themes. The primary plots include all five families. Figures 3 and 4 cover the original Batch A.
The second command draws Figures 5–7 from the Inkling comparisons and the four pretrained per-run tables.
Both commands leave the [published figures](figures/) intact. Byte-level rendering can depend on the library,
font and platform versions.

## 3. Recreate the tasks from seeds

The frozen [name pool](../data/name_pool.json) and the generator are included. In a fresh checkout run

```sh
python scripts/make_data.py --seeds 0 1 2 3 4 5 6 7 --n-composed 500 1000 2000 --coverages k2
python scripts/make_data.py --seeds 8 9 10 11 12 13 14 15 16 17 18 19 --n-composed 1000 --coverages k2
```

This gives 20 worlds, 140 test files and 36 training files, plus manifests under `data/exp1/`. The first eight
worlds support all four pretrained families as well as scratch. The remaining twelve belong to scratch. For a
quick inspection, compare the targets in `seed0/k2/test_iid.jsonl`, `test_atomic.jsonl` and
`test_atomic_only.jsonl` with [the three examples](../analysis/review/example.json). The seed regenerates
targets. Model answers come from the retained runs.

## 4. Reanalyze retained generations

This stage requires additional files. The repository contains the
[per-run tables, reports and predictions](../RESULTS.md#evidence-index), plus a
[small item-level release](../analysis/review/README.md). The full run directories, original activations,
adapters, optimizer states and independently fitted classifiers are outside this repository.

Use the generated tasks and a copy of the original run layout under `runs/exp1/main/`. Supply one completed
attempt per job. [analyze_main.py](../analysis/analyze_main.py) needs the completion marker, config,
provenance, data manifest, training steps, evaluation summaries and final JSONL generations for all seven
splits. It validates the test files against the run manifest. It does not use the token arrays or model
weights.

For example, reanalyze Qwen in an isolated checkout with those inputs.

```sh
python analysis/analyze_main.py configs/jobs/main_qwen_gc.json
```

The last printed line names the new timestamped directory. Use its `summary.json` and the sibling
`per_run.jsonl` together. In the commands below, replace `QWEN_DIR` with that directory. Supplying one
replacement intentionally retains the other three published families.

```sh
python analysis/batch_a.py --summary "QWEN_DIR/summary.json" --out scratch/decision-02
python analysis/make_figures.py --summary "QWEN_DIR/summary.json" --primary-only --out scratch/figures-02
```

For a Batch A replay run the analyzer separately with the following lists, then repeat `--summary` for each of the
four explicit paths. The wrapper refuses a repeated model, another coverage level, an incomplete world grid or
mismatched per-run gaps. It never expands a wildcard or chooses a folder by recency. With replacements the
plotter draws only Figures 1 and 2 for the original four Batch A families. Inkling and the secondary tables
belong to the published runs.

| Family | Completed job list | Expected worlds |
|:---|:---|:---|
| Qwen | [main_qwen_gc.json](../configs/jobs/main_qwen_gc.json) | 0–7 |
| Gemma | [main_rp_gemma.json](../configs/jobs/main_rp_gemma.json) | 0–7 |
| SmolLM3 | [main_rp_smollm3.json](../configs/jobs/main_rp_smollm3.json) | 0–7 |
| Scratch | [main_rp_scratch.json](../configs/jobs/main_rp_scratch.json) | 0–19 |

### Inkling replay

Inkling uses a separate [job list](../configs/jobs/main_inkling.json). Run the following in the isolated
checkout with the four pretrained families' retained outputs. The last two commands also need the final
`.npz` token arrays. No Tinker connection is involved.

```sh
python analysis/analyze_main.py configs/jobs/main_inkling.json
python analysis/inkling_compare.py main scratch/inkling-comparison-01
python analysis/inkling_posthoc.py scratch/inkling-posthoc-01
```

Compare the first output with the [archived summary](../analysis/results/main_inkling_20261214-160927/summary.json).
The analyzer flags two configuration keys. The original records varied only in the service identifiers
`tinker_run_id` and `tinker_info.model_id` beyond arm, seed and attempt path. Investigate any other difference.
The other references are [the frozen comparison](../analysis/results/inkling_main_20261215/inkling_compare.json)
and [post hoc revision c](../analysis/results/inkling_posthoc_20261215c/posthoc.json). Compare parsed numbers
across platforms. Line endings, paths and the order of sample strings from directory listings can vary.

`batch_a.py` and `decision_rule.py` retain the original three-family decision. Do not pass Inkling as a
replacement to either command.

To rebuild the [additional extracts](../analysis/review/inkling/README.md), install the project as in
section 2 and supply the original study root with its `data` and `runs` directories. The extractor reads the
specific completed attempts named by the released tables. It requires the final token arrays, compares
the 32 Inkling configurations after removing job and service identifiers, and checks the saved message markers.

```sh
python analysis/extract_inkling.py --study STUDY_ROOT --out scratch/inkling-cases-01
```

For a second check, run the same command with `--native` and a new output path in a Linux environment with
`tml-renderers==0.5.0`. This additionally parses all 64,640 saved replies with the Inkling renderer offline.
Compare CSV contents after decompression because gzip encoders can differ across platforms.

### Earlier case tables

The [case extractor](../analysis/extract_review.py) also needs final per-token NPZ arrays and the separate
audit's Qwen L fits. Given a study root containing `data/` and `runs/`, and a fit root containing `Qwen/L0/`
through `Qwen/L7/` with `positions.json`, `18.npz` and `24.npz`, the command is

```sh
python analysis/extract_review.py --study STUDY_ROOT --fits FIT_ROOT --out scratch/cases-01
```

The released [probe script](../analysis/explore_probes.py) describes the original classifier method. The
independent fit archive and the full audit program mentioned in the original Inkling questions are separate
artifacts. The public extracts let readers check the reported contrasts and individual coincidences without
either archive.

## 5. Training is a separate, resource-intensive procedure

Only use this section for a new experiment. The historical [working rules](AGENTS.md),
[pinned model revisions](../src/algenv/backends.py#L16-L34),
[model file hashes](../configs/env/model_files_sha256.json) and [environment records](../configs/env/) describe
the original setup. A package inventory from one platform is not a portable environment lock.

The local Qwen procedure used Windows, Python 3.14, a CUDA-enabled PyTorch build, Transformers, PEFT and an RTX
4090. It requires access to the pinned model files, enough disk space to retain all attempts and a local
`.venv\Scripts\python.exe` with the package installed. The CPU extras above do not install that stack. Generate
the k2 data first. In a **fresh training checkout** with that environment prepared, use the following
PowerShell sequence.

```powershell
.\.venv\Scripts\python.exe scripts/launch_gate.py configs/jobs/main_qwen_gc.json
if ($LASTEXITCODE -ne 0) { throw "Qwen gate failed" }
.\.venv\Scripts\python.exe scripts/run_queue.py configs/jobs/main_qwen_gc.json
```

The gate trains three steps per distinct signature. The queue requires a passing record for the exact job list
and current hashes and checks again before each launch. Use a new gate after any trainer change. Keep old
attempts and logs. Local evaluation checkpoints retain outputs and weights. The local optimizer, scheduler, RNG
state and data order are saved at the end. [Training implementation](../src/algenv/train_local.py#L300-L318).

Gemma, SmolLM3 and scratch ran on Linux GPU pods with their own environments and gates. The published launcher
has Windows and WSL paths specific to the original installation. Recreate the equivalent environment and rerun
the gate before using a different host. The [platform deviation](../RESULTS.md#process-and-corrections) limits
any expectation of bitwise training identity.

Inkling uses Tinker, a separate WSL environment, service-side training state and credentials supplied outside
the repository. Its trainer and comparison have different inputs and retention limits.
[The reporting note](INKLING.md) describes remaining checks. None of these commands launches Inkling.
