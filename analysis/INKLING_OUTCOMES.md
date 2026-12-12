# Inkling 2 Mini: how each outcome would be read (addendum to INKLING_QUESTIONS.md)

Written 2026-12-12, about 04:58 UTC, before any Inkling main run exists (`runs/exp1/main/inkling-2-mini/` absent).
The readings come from the independent audit's note of the same day. Like the questions, they are descriptive
and do not change PLAN.md's rule.

Q1 is the P-minus-U next-name penalty given the correct prefix. Q2 is the X-minus-L excess field loss at first use
as a predecessor. Both are compared world by world with the mean of the three open pretrained models.
"Comparable" means the paired interval includes zero; "reduced" or "larger" means it excludes zero in that
direction.

| Inkling result | Reading |
|---|---|
| Q1 reduced, Q2 comparable | More computation per token may make up for fewer intermediate output tokens, while role-specific learning stays intact. |
| Q1 comparable, Q2 reduced | Learned interfaces may transfer across roles more easily, while the model still depends on an explicit scaffold. |
| Both reduced | Consistent with doing internally some of the work the written interface otherwise supplies. |
| Both comparable | These difficulties extend to this looped model under this training. |
| Q1 or Q2 larger, with a higher share of trained-successor substitutions | Repeated passes may strengthen learned sequential associations. |
| Primary wiring contrast positive with its interval above zero | A different response to local versus cross-step interfaces. The PLAN verdict stays inconclusive. |

A change counts as informative only if atomic and IID accuracy pass the same gate as the other models. A change
in one failure mode with basic accuracy intact is the most informative case.

Any difference is between model families, not an isolated effect of looping. Inkling is also a chat model trained
with a different recipe. Isolating looping would need follow-ups with their own plans: Inkling 2 Mini Base, or the
variable-loop research checkpoint evaluated at several pass counts with its weights fixed.
