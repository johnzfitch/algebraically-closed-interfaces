"""Evaluation shared by the local LoRA trainer and the scratch trainer.

For every test split at an eval point this writes:
  eval/step_<n>/<split>.npz     per target token, float32: target_ids, target_logprob, logsumexp, entropy,
                                argmax_ids, topk_ids, topk_logprobs, word_index (whitespace word of the target the
                                token belongs to; -1 for EOS); per item: item_index, item_offsets, exact_tf;
                                greedy outputs: gen_ids (flattened), gen_offsets, gen_was_generated
  eval/step_<n>/<split>.jsonl   per item: id, exact_tf, greedy text and its source, exact (program match),
                                failure classes by step, executed outputs on the hidden inputs, exec_match

In exact arithmetic greedy output equals the target iff the teacher-forced argmax equals the target at every
target position (including EOS). In bf16 they can differ on near-ties (top-1/top-2 logit gap at the bf16 step,
0.125-0.375 for logits of this size): stage 0 measured 36 disagreements over 6 evals x 2,020 items on Qwen3.5,
all on non-ceiling splits, and 4 of 11 persisted at batch size 1 (chunked vs recurrent kernels). The primary
score is the generated program, so use gen_policy='all'; every disagreement is recorded (tf_gen_disagree).
'verify' (decode TF-failures plus a fixed 10% sample, take the target for the rest) is therefore approximate.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from .primitives import run as run_prims
from .programs import classify, execute
from .runio import JsonlLog
from .world import World

TOPK = 20
MAX_NEW_TOKENS = 128


class LM(Protocol):
    eos_id: int

    def encode_words(self, text: str) -> tuple[list[int], list[int]]: ...      # ids, word index per id
    def prefix_ids(self, prompt: str) -> list[int]: ...
    def logits(self, batch: list[list[int]]): ...                             # -> torch float (B, T, V)
    def generate(self, prefixes: list[list[int]], max_new_tokens: int) -> list[list[int]]: ...
    def decode(self, ids: list[int]) -> str: ...


def _target_ids(lm: LM, target: str):
    ids, widx = lm.encode_words(target)
    return ids + [lm.eos_id], widx + [-1]


def teacher_forced(lm: LM, items: list[dict], arm: str, batch_size: int):
    import torch
    rows = []
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        seqs, spans, tids, widxs = [], [], [], []
        for it in chunk:
            pre = lm.prefix_ids(it['prompt'])
            t, w = _target_ids(lm, it['targets'][arm])
            seqs.append(pre + t)
            spans.append((len(pre), len(pre) + len(t)))
            tids.append(t)
            widxs.append(w)
        with torch.no_grad():
            logits = lm.logits(seqs)
        for j, (a, b) in enumerate(spans):
            lg = logits[j, a - 1:b - 1].float()
            lp = torch.log_softmax(lg, dim=-1)
            tgt = torch.tensor(tids[j], device=lp.device)
            tl = lp.gather(1, tgt[:, None])[:, 0]
            lse = torch.logsumexp(lg, dim=-1)
            ent = -(lp.exp() * lp).sum(-1)
            tk = torch.topk(lp, TOPK, dim=-1)
            rows.append({
                'target_ids': np.asarray(tids[j], np.int32), 'word_index': np.asarray(widxs[j], np.int32),
                'target_logprob': tl.cpu().numpy().astype(np.float32),
                'logsumexp': lse.cpu().numpy().astype(np.float32), 'entropy': ent.cpu().numpy().astype(np.float32),
                'argmax_ids': lp.argmax(-1).cpu().numpy().astype(np.int32),
                'topk_ids': tk.indices.cpu().numpy().astype(np.int32),
                'topk_logprobs': tk.values.cpu().numpy().astype(np.float32),
            })
        del logits
    return rows


def evaluate_split(lm: LM, items: list[dict], split: str, world: World, arm: str, coverage: str, out_dir: str,
                   batch_size: int = 32, gen_batch_size: int = 64, gen_policy: str = 'all', verify_frac=0.10):
    t0 = time.time()
    tf = teacher_forced(lm, items, arm, batch_size)
    exact_tf = np.array([bool((r['argmax_ids'] == r['target_ids']).all()) for r in tf])
    t_tf = time.time() - t0

    n = len(items)
    if gen_policy == 'all':
        do_gen = np.ones(n, bool)
    elif gen_policy == 'verify':
        rs = np.random.default_rng(12345)          # fixed, independent of training streams
        sample = rs.random(n) < verify_frac
        do_gen = (~exact_tf) | sample
    else:
        raise ValueError(gen_policy)
    gen_ids: list[list[int]] = [None] * n
    idx = [i for i in range(n) if do_gen[i]]
    t1 = time.time()
    for s in range(0, len(idx), gen_batch_size):
        part = idx[s:s + gen_batch_size]
        outs = lm.generate([lm.prefix_ids(items[i]['prompt']) for i in part], MAX_NEW_TOKENS)
        for i, o in zip(part, outs):
            gen_ids[i] = list(o)
    t_gen = time.time() - t1
    for i in range(n):
        if gen_ids[i] is None:
            gen_ids[i] = list(tf[i]['target_ids'])     # implied by TF-exactness (target + EOS)

    summ = score_and_write(items, split, world, arm, coverage, out_dir, tf, exact_tf, gen_ids, do_gen,
                           eos_id=lm.eos_id, decode=lm.decode)
    summ.update(seconds_tf=round(t_tf, 2), seconds_gen=round(t_gen, 2))
    return summ


def score_and_write(items, split, world, arm, coverage, out_dir, tf, exact_tf, gen_ids, do_gen, eos_id, decode,
                    strip_prefix=()):
    """Score greedy outputs (program match, failure classes, execution) and write <split>.jsonl and <split>.npz.
    tf: per-item dicts of per-target-token arrays (target_ids last is the end token). strip_prefix: token ids that
    open every generated answer and are part of the target (Inkling's message header)."""
    n = len(items)
    hidden = world.hidden_inputs
    log = JsonlLog(os.path.join(out_dir, f'{split}.jsonl'))
    n_exact = n_exec = disagree = 0
    sp = list(strip_prefix)
    for i, it in enumerate(items):
        g = gen_ids[i]
        hit_eos = eos_id in g
        full = g[:g.index(eos_id)] if hit_eos else g
        body = full[len(sp):] if sp and full[:len(sp)] == sp else full
        text = decode(body)
        cl = classify(text, it['prog'], world, arm, coverage)
        outs, err, err_step = execute(text, world, arm, hidden)
        want = [run_prims(it['prog'], xs) for xs in hidden]
        exec_match = outs == want if outs is not None else False
        gen_exact_ids = hit_eos and full + [eos_id] == list(tf[i]['target_ids'])
        if do_gen[i] and bool(gen_exact_ids) != bool(exact_tf[i]):
            disagree += 1
        n_exact += cl['exact']
        n_exec += exec_match
        log.write({'id': it['id'], 'split': split, 'depth': it['depth'], 'exact': cl['exact'],
                   'exact_tf': bool(exact_tf[i]), 'exact_ids': bool(gen_exact_ids),
                   'gen_source': 'generated' if do_gen[i] else 'tf_exact_implied',
                   'gen_text': text, 'hit_eos': hit_eos, 'n_gen_tokens': len(g),
                   'parse_ok': cl['parse_ok'], 'first_error': cl['first_error'], 'errors': cl['errors'],
                   'exec_error': err, 'exec_error_step': err_step, 'exec_outputs': outs, 'exec_match': exec_match,
                   'heldout_pos': it['heldout_pos'], 'atomic_pos': it['atomic_pos']})
    log.close()

    offs = np.zeros(n + 1, np.int64)
    offs[1:] = np.cumsum([len(r['target_ids']) for r in tf])
    goffs = np.zeros(n + 1, np.int64)
    goffs[1:] = np.cumsum([len(g) for g in gen_ids])
    arrays = {k: np.concatenate([r[k] for r in tf]) for k in tf[0]}
    arrays.update(item_index=np.arange(n, dtype=np.int32), item_offsets=offs, exact_tf=exact_tf,
                  gen_ids=np.asarray([t for g in gen_ids for t in g], np.int32), gen_offsets=goffs,
                  gen_was_generated=do_gen)
    tmp = os.path.join(out_dir, f'{split}.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, os.path.join(out_dir, f'{split}.npz'))
    return {'split': split, 'n': n, 'exact': n_exact / n, 'exact_tf': float(exact_tf.mean()),
            'exec_match': n_exec / n, 'n_generated': int(do_gen.sum()), 'tf_gen_disagree': disagree,
            'mean_target_logprob': float(np.mean([r['target_logprob'].sum() for r in tf]))}


def evaluate_all(lm: LM, tests: dict, world: World, arm: str, coverage: str, eval_root: str, step: int,
                 splits=None, **kw):
    out_dir = os.path.join(eval_root, f'step_{step:06d}')
    os.makedirs(out_dir, exist_ok=True)
    summary = {}
    for split in (splits or tests.keys()):
        summary[split] = evaluate_split(lm, tests[split], split, world, arm, coverage, out_dir, **kw)
    return summary
