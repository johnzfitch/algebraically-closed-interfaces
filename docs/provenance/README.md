# Reconciling the archive

This index covers the [12 December 2026 release](https://github.com/johnzfitch/algebraically-closed-interfaces/tree/8650fcb8c4a3bdf72f3c201fcc72a1dbfe5d44a1)
and the [15 December Inkling addition](https://github.com/johnzfitch/algebraically-closed-interfaces/tree/265149a0deed68d783fb8025ec9890c069b9b2ac).
The [notebook](../STAGE0.md), gate records, predictions and scored reports retain their historical contents.
These checks compare bytes and recorded hashes. They provide no external timestamp or independent registration.

Run either command at the top of the checkout with Python 3.11 or later.

```sh
python -B analysis/verify_archive.py
python -B analysis/verify_archive.py --out scratch/archive-01
```

The first works in memory. The second also writes copies under a new directory. Pick an unused name for another
export. Neither command calls a trainer, changes a historical file or authorizes a future launch.

## Line endings

For 107 paths the published Git bytes use LF where the study worktree had CRLF. In 105 files this affects all
line endings, including the Inkling job list and gate record. In two logs it affects selected lines. The `* -text` attribute preserves committed
bytes, including earlier normalization.

[line_endings.csv](line_endings.csv) lists the SHA-256 digests of both forms and the one-based line numbers requiring CRLF, or `all`. The exporter verifies both digests and places the reconstructed files in `worktree/`. Examples below give digest prefixes.

| File | Published | Study worktree |
|---|---|---|
| [Qwen predictions](../../analysis/PREDICTIONS_from_qwen.md) | `85826b5f91d8` | `8a7db7055457` |
| [Probe script at the later freeze](../../analysis/explore_probes.py) | `b82f4a7c2bea` | `723463abbae4` |
| [Retention contract](../../src/algenv/retention_contract.py) | `269f1390db19` | `21217a620cb8` |

## Script versions

The [Qwen predictions](../../analysis/PREDICTIONS_from_qwen.md) record five full script digests. Two scripts
changed before the other three families were opened. The probe code began looking up the final step, and the
cuts gained a loss window relative to the epoch length. [qwen_edits.json](qwen_edits.json) records the reverse
edits from the published LF versions, using zero-based half-open line ranges. Applying them in reverse order,
then restoring the specified line endings, reproduces the two earlier hashes. The exporter writes all five
verified scripts to `qwen/analysis/`.

The [later notebook entry](../STAGE0.md?plain=1#L568-L594) records eight-character prefixes for the two revised
scripts, the scoring script and the decision script. The check for those four is limited to the recorded
prefixes. The prediction document, Inkling questions, outcome note and comparison script have full hashes in
the notebook.

## Launch history

The [source manifest](../../configs/env/local_source_sha256.json) and seven earlier main gate records include
two dependencies that differ from the published versions. Restoring CRLF recovers the retention contract. The
queue helper also changed in substance. The [historical helper](jobs_common.batch-a.py.txt) was reconstructed
from the original authoring history and checked against the recorded full digest,
`22c7d80ec29d5f9510c04fbced9200ac3af1f2128084c7a6274858d798de8953`. The exporter puts it in `batch-a/scripts/`.
It is supplied as evidence only.

[verify_archive.py](../../analysis/verify_archive.py) checks the recorded source maps using those historical bytes. It also verifies the job-list digests using sorted-key JSON, the same serialization as the launcher. Five historical gates passed and two failed. The two failures were the first Gemma and SmolLM3 attempts on 11 December. Each was followed about 90 seconds later by a passing record for the same job list and job-list digest, and both main queues launched on the passing records. Matching a digest says which files were checked. It leaves the gate outcome unchanged. Any new run requires its own valid gate for the actual source and job list.

The eighth record belongs to the [32 Inkling jobs](../../configs/jobs/main_inkling.json).
That [gate](../../gate/records/main_inkling_20261211-211839.json) used the later queue helper in the
repository and the CRLF version of the retention contract. All four signatures passed. The source map,
job digest and original file bytes are checked separately from the first seven gates.

## Inkling results

The [notebook](../STAGE0.md?plain=1#L721-L774) records the model summary, frozen comparison output and
the later post hoc analyses. Revision a put a local path in the digest field. Revision b corrected it and
added check F. Revision c added G and H. The original outputs remain available. Only the
[revision c source](../../analysis/inkling_posthoc.py) survives in this release. Its digest includes CRLF.
The [new checks](../../RESULTS.md#inkling-2-mini) leave those records intact.

## Strict JSON

[results.sha256](results.sha256) selects 50 JSON and JSONL files from the published analysis. The six Inkling
additions cover the summary, per-run table, frozen comparison and all three post hoc outputs. Fourteen earlier
files contain 547 nonstandard `NaN` values. They include undefined conditional accuracies, for example a probe
accuracy when a world has no model errors in the relevant subset, and undefined quantities in a degenerate
mixed-model fit.

The optional `portable/analysis/results/` export serializes those entries as JSON `null`. A missing value
carries no score. Keep the corresponding denominator or fit warning with it. Strings and numeric zeroes are
preserved. All reported analyses use the original files, whose digests are checked before export.
