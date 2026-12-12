# Rules for agents working in this repo

This is experiment 1 of PLAN.md (closed versus bespoke interfaces). Read PLAN.md first.

## Data retention (binding)

- Keep everything a run computes. Dropping an object needs a written reason with a measured byte count.
- Store at the precision computed. No float16 copies of float32 values.
- Never delete or truncate run data. Never reopen an existing log with 'w'. Reruns go to new attempt folders.
- Write atomically (temp file + os.replace).
- **Launch gate:** no main or calibration run starts unless `scripts/launch_gate.py` has a passing record
  for the exact job list and the current source hashes. Any trainer change re-runs the gate.
- A fix for speed or memory never reduces what is saved.
- Commands: `scripts/make_jobs.py <name>` writes `configs/jobs/<name>.json` (never rewritten);
  `scripts/launch_gate.py configs/jobs/<name>.json` trains one job per signature for 3 steps and checks it
  against `src/algenv/contracts.py`; `scripts/run_queue.py configs/jobs/<name>.json` refuses without a passing
  record (in `gate/records/`) for that list and the current source hashes, and re-checks the hashes before
  every job.
- Calibration decisions come from `scripts/calibrate_select.py`, which reads only atomic and IID results.

## Secrets

- The Tinker API key is read at run time from `C:\Users\johnz\Desktop\tinker-api-key.txt`
  (`/mnt/c/Users/johnz/Desktop/tinker-api-key.txt` in WSL). Never copy it into the repo, logs, configs or
  provenance dumps, and never print it.

## Environments

- Windows venv `.venv` (Python 3.14, system torch 2.11 + cu128): data generation, local LoRA and scratch
  training, analysis.
- WSL venv `~/venvs/algenv-tinker` (Python 3.12): the Tinker side (Inkling 2 Mini), because `tml-renderers`
  ships no Windows wheel. Same `src/algenv` package, imported from `/mnt/r/algebra-env/src`.

- Runpod RTX 4090 pods, Linux (PLAN.md "Where the runs execute", v5.1): Gemma main, SmolLM3 main and all
  scratch runs. Same source bytes and package versions as the Windows venv; own launch gates; no `.git`, no
  tokens or keys on the pod. A model's main runs never split across machines. Results are pulled back to
  `runs/` and hash-verified before a pod is deleted.

## One comparison, one code version

Record source hashes in every run. If trainer files change mid-study, the remaining runs launch from the
archived copy or the change is shown to give identical training.
