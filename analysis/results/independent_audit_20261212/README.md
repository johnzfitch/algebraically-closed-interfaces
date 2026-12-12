# Independent re-check of the batch-A scores (2026-12-12)

OpenAI's Codex re-checked the results against the raw run files, separately from the analysis scripts in this
repository. The files here are its summaries; its scripts and per-item outputs are not included.

- `rescore_summary.json` covers all 355,520 final-step generations (Qwen, Gemma, SmolLM3, scratch). It rescored
  each one from the saved text and token ids, and re-executed every program on the hidden inputs.
  - `exact` is the recorded exact match.
  - `ids` is the exact match recomputed from token ids. It agrees with `exact` on every item except one Gemma
    item.
  - `cap_correct: 0` means no output that hit the 128-token generation limit would have been correct.
- `rescore_discrepancies.json` lists disagreements with the recorded per-item scores. It is empty.
- `compare_summary.json` and `compare_differences.json` hold Codex's independent recomputation of the reported
  numbers, compared with the numbers in this repository's reports. There were 16,831 checks, covering the
  decision rule, per-run scores, contrasts, log-odds, secondary splits, probes, predictions, pooled results and
  overlaps.
  - Six differences were found, and they are all one thing. Gemma seed 6's closure difference is a
    floating-point −0.0. `analyze_main.py` counts it as negative and Codex counts it as zero, so the counts of
    negative and zero seeds differ by one.
  - No mean, standard deviation, interval or sign-flip p-value differs (252 of each were compared).
- `architecture/` holds three tables from Codex's follow-up analysis, written after unblinding. They give
  correct-prefix losses on the next primitive's name and on output fields, per model, world and arm:
  - `seeds.csv`: per model, world and arm;
  - `contrasts.csv`: per-world contrasts;
  - `summary.csv`: means, intervals and sign counts.

  The README's &sect;4, &sect;5 and &sect;8 use them, as do Figure 3B and `analysis/INKLING_QUESTIONS.md`.
- `pod_manifest_summary.json`: every file copied back from Runpod (26,852 files, 157 GB) was rehashed against
  the manifest taken on the pod. None is missing and none differs.
