# Inkling cases and checks

[Findings](../../../RESULTS.md#inkling-2-mini) · [Rebuild from runs](../../../docs/REPRODUCING.md#inkling-replay) · [Earlier cases](../README.md)

These are post hoc extracts. The unit for uncertainty is the **world**. Arms, prompts, operation names and
models within a world share parts of the experiment. Run `python -B analysis/verify.py` from the repository
root to check the extracts against the published tables. The [extractor](../../extract_inkling.py) reads the
original attempts. The [verifier](../../verify_inkling.py) uses the files here and runs offline.

| File | Rows | Contents |
|---|---:|---|
| [by_world.csv](by_world.csv) | 128 | Four pretrained models × eight worlds × four arms. Atomic-only first-position exact counts, correct-prefix name errors and a partition of all 300 Pair generations. |
| [fields.csv.gz](fields.csv.gz) | 3,552 | Each Inkling X and L field at the first junction and its standalone reference, including successes. Each world and arm contributes 72 atomic-only and 150 ordinary Pair examples. |
| [role_cases.csv.gz](role_cases.csv.gz) | 1,488 | The same three-call X prompts as in [the earlier table](../role_cases.csv.gz), with Inkling generations. The verifier checks target identity across all four families. |
| [depth8_X.csv.gz](depth8_X.csv.gz) | 800 | Every eight-call Inkling X target and generation on Depth. Includes the first error category and zero-based step when present. |
| [limits.csv.gz](limits.csv.gz) | 1,117 | Every pretrained generation without a stop token. All are on Depth or Depth + Pair. Includes the token limit reached and both whitespace word counts. |
| [messages.csv](messages.csv) | 224 | Each Inkling world, arm and split. Saved lengths include message framing. |
| [exceptions.json](exceptions.json) | 5 | All exceptions to a single complete message. Each entry gives the task, length, target, text parts when complete and scores for the original and last-message readings. |

## Two ways to count a wrong name

**Correct prefix.** `iid_wrong` is out of 600 next names at both junctions. `pair_wrong` is out of 300 next
names at the held-out junction only. The model sees the target before every token. A name counts once if any
subtoken differs from the target under greedy selection. `first_exact` is a separate count of exact free
generations out of 72 programs starting with a previously standalone operation.

**Free generation.** Parse the program, check the earlier operation names, and inspect the call immediately
after the held-out junction. `trained`, `other` and `unknown` count wrong names that are trained successors,
other known operations and strings outside the world vocabulary respectively. Their sum is the denominator
for the trained-successor share. It can be zero. `correct` counts the requested name even if another field
is wrong. `unparsed`, `earlier` and `stopped` cover failed parses, mismatched earlier names and a missing
requested call after a matching prefix. Each of the 300 generations contributes to exactly one category.

Check D in the [original script](../../inkling_posthoc.py) collected only words in the operation vocabulary.
Dropping a name can shift later calls left. For instance, Inkling U in world 2 wrote `swap` at the requested
position on `pair-0209`. This recount keeps it in the denominator as `unknown`. The saved check D is unchanged.

## Fields and eight-call programs

`loss` and `reference_loss` are sums of negative log probabilities in nats for the same field tokens, matched
by operation, wording, arm and world. See [how fields are matched](../README.md#matching-a-field).
`greedy_error` flags a non-greedy target token at that field under the correct prefix. `first_field` flags
the corresponding first error in the generated program. It refers to the producer's local output for L or
the next call's reference for X. Both denominators include all selected items.

[check_cases.py](../check_cases.py) applies the [one-word test](../README.md#counting-a-substitution) to
each three-call program. The original three families contribute 160 substitutions in 864 atomic-only cases
and one in 3,600 ordinary Pair cases. Inkling adds 25 in 288 and one in 1,200 respectively.

In eight-call X, split the target and generation on whitespace. For call `s` from 1 through 7 (zero-based),
the previous field is at word `9*s + 4` (also zero-based). The current call's output is nine words later in the
target, or the final word for call 7. Check the entire preceding prefix before counting a substitution. For
the single-word count also require identical suffixes. This is a description of generated text. It does not
identify the internal cause of an error.

## Which message is scored?

All 64,640 saved replies start with the model and text markers. 64,639 have a complete text parse, including
four with two assistant messages. One reaches the 132-token limit without closing. None contains a marked
thinking channel. The optional native check parses the same IDs with the Inkling renderer. The trainer can
restore a stop token removed by the service, so the counts describe the saved sequences.

The four complete exceptions are P in world 7 on atomic-only. Each message contains one name. The last message
alone is wrong and changes the first-error label from unparseable to wrong operation. We never insert a pipe
between messages. The incomplete P reply is on Depth + Pair in world 0 and remains a failure in the original
score. All replies used for Q1, Q2 and Depth have complete text parses. Their exact scores survive last-message
scoring. A marker check cannot rule out explanations written in ordinary text.

Check F split the decoded string at whitespace and program punctuation and compared the words with the
world's operation and field names, `x` and `return`. In `messages.csv`, `boundary_only` counts flagged
replies with no unfamiliar words after removing message markers. `one_word`, `two_words` and `four_words`
count the remaining flagged replies by the number of unfamiliar words, including repeats. The four columns
sum to the original check F count in each arm. A single invented name can trigger the screen.
