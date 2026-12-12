# Independent re-check of the batch-A scores (2026-12-12)

OpenAI's Codex re-checked the results against the raw run files, separately from the analysis scripts in this
repository. These three files are summaries of the two parts it finished; its scripts and per-item outputs are
not included.

- `rescore_summary.json` covers all 355,520 final-step generations (Qwen, Gemma, SmolLM3, scratch). It rescored
  each one from the saved text and token ids, and re-executed every program on the hidden inputs.
  - `exact` is the recorded exact match.
  - `ids` is the exact match recomputed from token ids. It agrees with `exact` on every item except one Gemma
    item.
  - `cap_correct: 0` means no output that hit the 128-token generation limit would have been correct.
- `rescore_discrepancies.json` lists disagreements with the recorded per-item scores. It is empty.
- `pod_manifest_summary.json`: every file copied back from Runpod (26,852 files, 157 GB) was rehashed against
  the manifest taken on the pod. None is missing and none differs.
