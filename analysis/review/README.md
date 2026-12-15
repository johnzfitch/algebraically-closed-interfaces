# Cases behind the research note

[Read the complete Qwen example](example.json) · [Run the offline checks](../../docs/REPRODUCING.md) · [Back to the note](../../README.md)

The [Inkling supplement](inkling/README.md) covers the later 32 runs, the four-model junction counts and
all 800 eight-call Inkling X programs on Depth. The original selection below is unchanged.

These are post hoc extracts from the completed Batch A runs. All tasks are synthetic. The files include
successes as well as failures within each stated selection. World numbers are shared across families. Repeated
rows, fields, prompts and model families within a world are dependent.

| File | Rows | Unit and selection |
|---|---:|---|
| [example.json](example.json) | 3 items | Qwen X, world 0. One IID instruction, the standalone sort and a chain starting with the same wording. Includes all four targets, the actual X answers and counts of the two training edges into `morab`. |
| [role_cases.csv.gz](role_cases.csv.gz) | 4,464 | Every three-call X answer in the three pretrained families with an unseen **first** junction. Per world and family there are 36 atomic-only-first prompts and 150 ordinary Pair prompts. Includes the full target and output. |
| [first_by_world.csv](first_by_world.csv) | 176 | One row per model, world and arm. All 72 atomic-only-first prompts, including two-call programs. Counts exact answers and failures whose first error the scorer classified as a field or reference error. |
| [name_counts.csv](name_counts.csv) | 176 | One row per model, world and arm. Counts names with any incorrect greedy subtoken given the correct prefix. There are 600 IID positions and 300 held-out Pair positions. |
| [field_pairs.csv.gz](field_pairs.csv.gz) | 19,536 | One row per X or L first junction and matched standalone return. Includes all four families, 44 model–world combinations, two arms and 72 + 150 cases per combination. |
| [qwen_L_probe_cases.csv.gz](qwen_L_probe_cases.csv.gz) | 800 | All 100 probed Pair junctions in each Qwen L world. Includes the requested and generated names, two trained successors, predictions from the independent layer 18 and 24 fits, and whether the class was present in the IID training labels. |

## Counting a substitution

[check_cases.py](check_cases.py) splits both programs on whitespace. In a three-call X target, word 14 (one-based) is the first call's output field inside the second call. A hit requires equal word counts, a different word there and equality everywhere else. Any replacement at the slot counts, even if the replacement is an invalid name. This differs from a first-error classification, which allows additional errors and requires the scorer's classification.

For each retained probe case the generated words before the requested name match the target words. The
comparison is paired by world and item. Probe accuracy in the paper pools positions within each specified arm
and family. The script compares both predictions with the **requested** name before checking what the final
classifier predicts on earlier-only successes.

## Matching a field

`loss` and `reference_loss` are sums of negative target log probabilities over all subtokens of one output
word, in nats. The reference is the first operation in isolation with the same instruction wording, world and
arm. The extractor checks target token identity for each match and uses the saved precision. Using a reference
more than once weights it by the test prompts it matches. For L the producer writes the field locally. For X
the next call names it.

[verify.py](../verify.py) averages the differences within arm, world and split. It subtracts the ordinary Pair difference from the atomic-only difference and then subtracts L's result from X's. The two splits use **different sets of operations**. The script checks the result against the [independent per-world summaries](../results/independent_audit_20261212/architecture/).

## Scope

The check runs with Python's standard library. From the repository root use

```sh
python -B analysis/verify.py
```

For just the three-call and probe cases use `python -B analysis/review/check_cases.py`. Reading a compressed CSV requires
only `gzip.open(path, "rt", encoding="utf8", newline="")` and `csv.DictReader`.

[extract_review.py](../extract_review.py) records how to rebuild the tables. It needs the original study archive, NumPy and the independent probe fits. The release does not include the full generation archive, token arrays or activations. These extracts support recounting specific observations. They cannot reproduce the training, refit a probe or establish a causal mechanism.
