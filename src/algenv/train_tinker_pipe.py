"""Tinker trainer for Inkling 2 Mini (run in WSL, ~/venvs/algenv-tinker). PIPELINED copy of train_tinker.py:
identical except that step k+1 is submitted before step k's results are awaited (drained before every eval and
the final step), and train_steps rows add submit_to_done, in_flight and pipeline_depth. Built 2026-12-09 for
the Inkling main batch (PLAN stage 1, "Inkling trainer pipelining"); not used by any calibration run.

    python -m algenv.train_tinker_pipe --arm X --coverage sparse --seed 900 --phase stage0 --n-composed 2000 --epochs 10

Mirrors train_local: same data files, same batch order (same data generator seed), same lr schedule, same
mean-per-target-token loss (weights scaled by 1/target tokens in the batch) and the same clip norm, so the
clip acts on comparable gradients. LoRA rank as given; the unembedding is not adapted (local LoRA excludes
lm_head). Chat format, effort 0.0: the weighted target is <message header> + program + <end> (2 + n + 2 tokens).

Run folder (same layout as train_local):
    config.json, provenance.json, sources/, data_manifest.json, console.log
    train_steps.jsonl      per optimizer step: loss, n target tokens, lr, unclipped grad norm, Tinker metrics,
                           batch item indices, timing
    eval_summary.jsonl, eval/step_<n>/<split>.npz|.jsonl  (as evaluate.py; the npz has no logsumexp/entropy:
                           the service returns logprobs of the target and the top-20 only)
    adapters/step_<n>/     sampler weights downloaded from Tinker (adapter_model.safetensors), then deleted
                           from the service (100-checkpoint / 100 GB cap)
    tinker_checkpoints.jsonl  every checkpoint path saved, downloaded, deleted, with sizes and sha256
    done.json              includes the final training-state path, which stays on the service: the optimizer
                           state cannot be downloaded (stage 0: a training-state download returns adapter weights)
Not collectable through Tinker: hidden-state probes, full-vocabulary logsumexp and entropy.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from . import runio
from .evaluate import MAX_NEW_TOKENS, TOPK, score_and_write
from .tinker_common import INKLING, _read_key, service_client
from .train_local import SPLITS, Tee, load_data

HEADER_LEN, END_LEN = 2, 2


class InklingCodec:
    def __init__(self):
        from tinker_cookbook.renderers import Message
        from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
        from tinker_cookbook.tokenizer_utils import get_tokenizer
        self.Message = Message
        self.tok = get_tokenizer(INKLING)
        self.rend = TmlV0Renderer(self.tok)
        self.stop = list(self.rend.get_stop_sequences())
        self.eos_id = self.stop[0]
        self._wcache = {}

    def enc(self, s):
        try:
            return list(self.tok.encode(s, add_special_tokens=False))
        except TypeError:
            return list(self.tok.encode(s))

    def supervised(self, it, arm):
        msgs = [self.Message(role='user', content=it['prompt']), self.Message(role='assistant', content=it['targets'][arm])]
        mi, w = self.rend.build_supervised_example(msgs, effort=0.0)
        ids = mi.to_ints()
        wl = w.tolist()
        first = wl.index(1.0)
        return mi, w, ids, first

    def gen_prompt(self, it):
        return self.rend.build_generation_prompt([self.Message(role='user', content=it['prompt'])], effort=0.0)

    def word_index(self, target, n_body):
        ids, widx = [], []
        for i, w in enumerate(target.split()):
            t = self._wcache.get(w)
            if t is None:
                t = self._wcache[w] = self.enc(' ' + w)
            ids += t
            widx += [i] * len(t)
        if len(ids) != n_body or ids != self.enc(target):
            raise RuntimeError(f'Inkling word-wise tokenization differs: {target!r}')
        return [-3] * HEADER_LEN + widx + [-1] * END_LEN

    def decode_body(self, ids):
        # ids: generated tokens after the header and before the stop token; drop the trailing <|end_message|>
        if ids and len(ids) >= 1 and self.tok.decode([ids[-1]]).startswith('<|end'):
            ids = ids[:-1]
        return self.tok.decode(ids)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['P', 'U', 'L', 'X'])
    ap.add_argument('--coverage', required=True, choices=['k2', 'k3', 'sparse', 'dense'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--study', default='exp1')
    ap.add_argument('--phase', required=True)
    ap.add_argument('--n-composed', type=int, default=2000)
    ap.add_argument('--epochs', type=float, default=10)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--warmup-frac', type=float, default=0.05)
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--grad-clip', type=float, default=1.0)
    ap.add_argument('--n-evals', type=int, default=5)
    ap.add_argument('--max-steps', type=int, default=None)
    ap.add_argument('--eval-splits', nargs='*', default=None)
    ap.add_argument('--concurrency', type=int, default=32)
    ap.add_argument('--keep-on-service', action='store_true', help='do not delete sampler checkpoints after download')
    ap.add_argument('--run-root', default=None)
    return ap.parse_args(argv)


DOWNLOAD_TIMEOUT_S = 600
# Upper bound on any single wait for a service result (a training step, a sampler save, one sample). Normal waits are
# seconds; with no bound a stuck request stalls a run, and the queue behind it, forever. On timeout the SDK raises,
# the run exits non-zero and the queue moves on (added 2026-12-12 with the pre-eval drain).
SERVICE_TIMEOUT_S = 900


class CheckpointMover:
    """Downloads sampler checkpoints in the background, verifies them, then deletes them from the service."""

    def __init__(self, att, rest, run_id, log, keep):
        self.att, self.rest, self.run_id, self.log, self.keep = att, rest, run_id, log, keep
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.futs = []
        self.lock = threading.Lock()

    def submit(self, path, step):
        self.futs.append(self.pool.submit(self._move, path, step))

    def _move(self, path, step):
        dest_root = os.path.join(self.att, 'adapters', f'step_{step:06d}')
        tmp_root = dest_root + '.download'
        os.makedirs(tmp_root, exist_ok=True)
        t = time.time()
        exe = os.path.join(os.path.dirname(sys.executable), 'tinker')
        # Each attempt is time-limited: on 2026-12-09 two downloads hung with no bytes for 30+ min (normal 80-140 s),
        # and with no limit a hung download blocks the run forever at mover.wait().
        for attempt in range(5):
            try:
                p = subprocess.run([exe, 'checkpoint', 'download', path, '--output', tmp_root, '--force'],
                                   capture_output=True, text=True, env=dict(os.environ, TINKER_API_KEY=_read_key()),
                                   timeout=DOWNLOAD_TIMEOUT_S)
            except subprocess.TimeoutExpired as e:
                p = subprocess.CompletedProcess(e.cmd, -9, '', f'timeout after {DOWNLOAD_TIMEOUT_S}s (attempt {attempt})')
            with self.lock:
                self.log.write({'step': step, 'path': path, 'kind': 'download_attempt', 'attempt': attempt,
                                'rc': p.returncode, 'seconds': round(time.time() - t, 1),
                                'stderr_tail': (p.stderr or '')[-300:] if p.returncode else ''})
            if p.returncode == 0:
                break
            time.sleep(30)
        sub = [d for d in os.listdir(tmp_root) if os.path.isdir(os.path.join(tmp_root, d))]
        files = {}
        if p.returncode == 0 and len(sub) == 1:
            src = os.path.join(tmp_root, sub[0])
            os.replace(src, dest_root)
            os.rmdir(tmp_root)
            for f in os.listdir(dest_root):
                fp = os.path.join(dest_root, f)
                files[f] = {'bytes': os.path.getsize(fp), 'sha256': runio.sha256_file(fp)}
        ok = 'adapter_model.safetensors' in files and files['adapter_model.safetensors']['bytes'] > 0
        deleted = None
        if ok and not self.keep:
            cid = path.split(self.run_id + '/', 1)[1]
            try:
                self.rest.delete_checkpoint(self.run_id, cid).result()
                deleted = True
            except Exception as e:  # noqa: BLE001
                deleted = repr(e)[:300]
        with self.lock:
            self.log.write({'step': step, 'path': path, 'downloaded': ok, 'files': files, 'deleted': deleted,
                            'seconds': round(time.time() - t, 1), 'rc': p.returncode,
                            'stderr_tail': p.stderr[-300:] if p.returncode else ''})
        if not ok:
            raise RuntimeError(f'download of {path} failed; it stays on the service')

    def drain(self):
        """Wait for every queued download (and its delete) to end, keeping the pool open. Called before each eval:
        on 2026-12-12 a pipelined test run reached its step-30 eval while the step-0 download session was still open,
        and the eval's sampling then made no progress for 18 minutes (STAGE0). A failed download is already logged by
        _move; it is re-raised by wait() at the end of the run, as before."""
        t = time.time()
        for f in self.futs:
            try:
                f.result()
            except Exception:  # noqa: BLE001
                pass
        return round(time.time() - t, 1)

    def wait(self):
        for f in self.futs:
            f.result()
        self.pool.shutdown()


def tinker_eval(codec, samp, items, split, world, arm, coverage, out_dir, concurrency):
    from tinker import types
    t0 = time.time()
    sups = [codec.supervised(it, arm) for it in items]
    tparams = types.SamplingParams(max_tokens=1, temperature=0.0)
    gparams = types.SamplingParams(max_tokens=MAX_NEW_TOKENS + HEADER_LEN + END_LEN, temperature=0.0,
                                   stop=codec.stop)
    tf_res, gen_res = [None] * len(items), [None] * len(items)
    for s in range(0, len(items), concurrency):
        rng = range(s, min(len(items), s + concurrency))
        tfu = {i: samp.sample(prompt=sups[i][0], num_samples=1, sampling_params=tparams,
                              include_prompt_logprobs=True, topk_prompt_logprobs=TOPK) for i in rng}
        gfu = {i: samp.sample(prompt=codec.gen_prompt(items[i]), num_samples=1, sampling_params=gparams)
               for i in rng}
        for i in rng:
            tf_res[i] = tfu[i].result(timeout=SERVICE_TIMEOUT_S)
            gen_res[i] = gfu[i].result(timeout=SERVICE_TIMEOUT_S)
    t_all = time.time() - t0
    tf, gen_ids = [], []
    for i, it in enumerate(items):
        mi, w, ids, first = sups[i]
        r = tf_res[i]
        tgt = ids[first:]
        lp = r.prompt_logprobs[first:]                  # logprob of token at position j given tokens < j
        tk = r.topk_prompt_logprobs[first:]
        tk_ids = np.full((len(tgt), TOPK), -1, np.int32)
        tk_lp = np.full((len(tgt), TOPK), np.nan, np.float32)
        for j, row in enumerate(tk):
            for k, (tid, v) in enumerate((row or [])[:TOPK]):
                tk_ids[j, k], tk_lp[j, k] = tid, v
        tf.append({'target_ids': np.asarray(tgt, np.int32),
                   'word_index': np.asarray(codec.word_index(it['targets'][arm], len(tgt) - HEADER_LEN - END_LEN),
                                            np.int32),
                   'target_logprob': np.asarray(lp, np.float32), 'argmax_ids': tk_ids[:, 0].copy(),
                   'topk_ids': tk_ids, 'topk_logprobs': tk_lp})
        seq = gen_res[i].sequences[0]
        g = list(seq.tokens)
        if codec.eos_id not in g and str(seq.stop_reason).endswith('stop'):
            g = g + [codec.eos_id]                       # the service strips the stop token
        gen_ids.append(g)
    exact_tf = np.array([bool((r['argmax_ids'] == r['target_ids']).all()) for r in tf])
    header = [int(x) for x in tf[0]['target_ids'][:HEADER_LEN]]
    summ = score_and_write(items, split, world, arm, coverage, out_dir, tf, exact_tf, gen_ids,
                           np.ones(len(items), bool), eos_id=codec.eos_id, decode=codec.decode_body,
                           strip_prefix=header)
    summ.update(seconds_service=round(t_all, 2))
    return summ


def main(argv=None):
    from tinker import types
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    import tinker

    args = parse_args(argv)
    args.model = 'inkling-2-mini'
    root = runio.ROOT
    run_root = args.run_root or os.path.join(root, 'runs')
    run_dir = os.path.join(run_root, args.study, args.phase, args.model, args.coverage, args.arm, f'seed{args.seed}')
    att = runio.make_attempt_dir(run_dir)
    sys.stdout = Tee(os.path.join(att, 'console.log'), sys.__stdout__)
    sys.stderr = Tee(os.path.join(att, 'console.log'), sys.__stderr__)
    print('attempt', att, flush=True)
    runio.seed_everything(args.seed)
    world, train, tests, data_info = load_data(args, root)
    runio.write_json(os.path.join(att, 'data_manifest.json'), data_info)
    codec = InklingCodec()

    n_train = len(train)
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    total_steps = int(round(args.epochs * steps_per_epoch))
    eval_steps = sorted({0} | {int(round(k * total_steps / args.n_evals)) for k in range(1, args.n_evals + 1)})
    stop_at = min(total_steps, args.max_steps) if args.max_steps is not None else total_steps
    if args.max_steps is not None:
        eval_steps = sorted({s for s in eval_steps if s <= stop_at} | {stop_at})
    splits = args.eval_splits or list(SPLITS)
    sc = service_client()
    tc = sc.create_lora_training_client(base_model=INKLING, rank=args.rank, seed=args.seed, train_mlp=True,
                                        train_attn=True, train_unembed=False)
    info = tc.get_info()
    run_id = info.model_id
    rest = tinker.RestClient(api_key=_read_key())
    cfg = {**vars(args), 'base_model': INKLING, 'tinker_run_id': run_id, 'n_train': n_train,
           'steps_per_epoch': steps_per_epoch, 'total_steps': total_steps, 'stop_at': stop_at,
           'eval_steps': eval_steps, 'splits': splits, 'attempt_dir': att, 'effort': 0.0,
           'loss': 'cross_entropy, weights 1/n_target_tokens per batch (mean per token)',
           'lora': {'rank': args.rank, 'train_mlp': True, 'train_attn': True, 'train_unembed': False},
           'tinker_info': info.model_dump(mode='json')}
    runio.write_json(os.path.join(att, 'config.json'), cfg)
    runio.write_provenance(att, extra={'config': cfg})

    warm = max(1, int(round(args.warmup_frac * total_steps)))

    def lr_at(step):
        f = (step + 1) / warm if step < warm else max(0.0, (total_steps - step) / max(1, total_steps - warm))
        return args.lr * f

    data_gen = torch.Generator().manual_seed(args.seed + 1_000_003)
    steps_log = runio.JsonlLog(os.path.join(att, 'train_steps.jsonl'))
    eval_log = runio.JsonlLog(os.path.join(att, 'eval_summary.jsonl'))
    ck_log = runio.JsonlLog(os.path.join(att, 'tinker_checkpoints.jsonl'))
    mover = CheckpointMover(att, rest, run_id, ck_log, args.keep_on_service)
    t_start = time.time()

    def do_eval(step):
        drain_s = mover.drain()
        t = time.time()
        name = f'step_{step:06d}'
        sp = tc.save_weights_for_sampler(name).result(timeout=SERVICE_TIMEOUT_S)
        # Sample through a separate ServiceClient, not the one holding the training client: from about 00:53 UTC
        # 2026-12-12, sampling through the training ServiceClient hung after 40-85 requests (a connection left in
        # CLOSE-WAIT), while a separate ServiceClient in the same process answered 400 of 400 (STAGE0). Eval only;
        # training is unchanged.
        samp = service_client().create_sampling_client(model_path=sp.path)
        out_dir = os.path.join(att, 'eval', name)
        os.makedirs(out_dir, exist_ok=True)
        summ = {s: tinker_eval(codec, samp, tests[s], s, world, args.arm, args.coverage, out_dir, args.concurrency)
                for s in splits}
        mover.submit(sp.path, step)
        for s, row in summ.items():
            eval_log.write({'step': step, **row, 'download_drain_s': drain_s, 'wall': round(time.time() - t_start, 2)})
        print(f'[eval step {step}] ' + ' '.join(f'{s}={r["exact"]:.3f}' for s, r in summ.items())
              + f' ({time.time() - t:.0f}s, waited {drain_s}s for downloads)', flush=True)

    def make_datum(it):
        mi, w, ids, first = codec.supervised(it, args.arm)
        return datum_from_model_input_weights(mi, w), int(w.sum())

    step, tokens_seen, epoch, pos = 0, 0, 0, 0
    order = torch.randperm(n_train, generator=data_gen)
    if 0 in eval_steps:
        do_eval(0)

    # Pipelined loop. Tinker runs one training client's requests in submission order, so submitting step k+1's
    # forward_backward and optim_step before waiting on step k's results leaves the math unchanged while keeping
    # a request queued for every clock cycle (1 cycle per step instead of 2). Never submit past an eval step or
    # the final step before it is finished: the sampler weights saved at step e must be the weights after step e.
    # Batch order, lr and tokens_seen are fixed at submission, in step order, exactly as in train_tinker.
    def submit(k):  # k: the 1-based step number being submitted
        nonlocal epoch, pos, order
        if pos >= n_train:
            epoch += 1
            order = torch.randperm(n_train, generator=data_gen)
            pos = 0
        idx = order[pos:pos + args.batch_size].tolist()
        pos += len(idx)
        made = [make_datum(train[i]) for i in idx]
        n_tok = sum(n for _, n in made)
        batch = []
        for d, _ in made:
            wt = d.loss_fn_inputs['weights'].to_torch() / n_tok
            batch.append(types.Datum(model_input=d.model_input,
                                     loss_fn_inputs={'target_tokens': d.loss_fn_inputs['target_tokens'],
                                                     'weights': types.TensorData.from_torch(wt)}))
        lr_now = lr_at(k - 1)
        fb = tc.forward_backward(batch, 'cross_entropy')
        op = tc.optim_step(types.AdamParams(learning_rate=lr_now, beta1=0.9, beta2=0.999, eps=1e-8,
                                            weight_decay=args.weight_decay, grad_clip_norm=args.grad_clip))
        return {'step': k, 'epoch': epoch, 'idx': idx, 'batch': batch, 'n_tok': n_tok, 'lr': lr_now, 'fb': fb,
                'op': op, 't_submit': time.time()}

    PIPELINE_DEPTH = 2
    pending = []
    submitted = 0
    t_prev = time.time()
    while step < stop_at:
        while (submitted < stop_at and len(pending) < PIPELINE_DEPTH
               and not (submitted in eval_steps and submitted > step)):
            pending.append(submit(submitted + 1))
            submitted += 1
        in_flight = len(pending)
        p = pending.pop(0)
        fbr, opr = p['fb'].result(timeout=SERVICE_TIMEOUT_S), p['op'].result(timeout=SERVICE_TIMEOUT_S)
        batch, idx, n_tok = p['batch'], p['idx'], p['n_tok']
        loss = float(sum(-(o['logprobs'].to_torch() * b.loss_fn_inputs['weights'].to_torch()).sum()
                         for o, b in zip(fbr.loss_fn_outputs, batch)))
        step = p['step']
        tokens_seen += n_tok
        om = getattr(opr, 'metrics', None) or {}
        t_done = time.time()
        if not math.isfinite(loss):
            st = tc.save_state(f'failure_step_{step:06d}').result()
            steps_log.write({'step': step, 'failure': True, 'loss': loss, 'state_path': st.path, 'batch_items': idx,
                             'state_includes_steps_through': submitted})
            raise RuntimeError(f'non-finite loss at step {step} (saved state includes steps through {submitted})')
        steps_log.write({'step': step, 'epoch': p['epoch'], 'loss': loss, 'n_target_tokens': n_tok,
                         'tokens_seen': tokens_seen, 'lr': p['lr'], 'grad_norm': om.get('unclipped_grad_l2:mean'),
                         'tinker_metrics': fbr.metrics, 'optim_metrics': om, 'batch_items': idx,
                         'step_time': round(t_done - t_prev, 3), 'submit_to_done': round(t_done - p['t_submit'], 3),
                         'in_flight': in_flight, 'pipeline_depth': PIPELINE_DEPTH,
                         'wall': round(t_done - t_start, 2)})
        t_prev = t_done
        if step % 25 == 0:
            print(f'step {step}/{stop_at} loss {loss:.4f} gnorm {om.get("unclipped_grad_l2:mean")} '
                  f'lr {p["lr"]:.2e} {t_done - p["t_submit"]:.2f}s submit-to-done', flush=True)
        if step in eval_steps:
            assert not pending, 'pipeline must be drained before an eval'
            do_eval(step)
            t_prev = time.time()
    st = tc.save_state('final').result()
    ck_log.write({'step': step, 'path': st.path, 'kind': 'training_state', 'kept_on_service': True})
    mover.wait()
    steps_log.close()
    eval_log.close()
    ck_log.close()
    torch.save({'tinker_state_path': st.path, 'step': step, 'epoch': epoch, 'pos_in_epoch': pos, 'order': order,
                'tokens_seen': tokens_seen, 'rng': runio.rng_state(data_gen)}, os.path.join(att, 'final_state.pt'))
    runio.write_json(os.path.join(att, 'done.json'), {'finished': runio.now_tag(), 'steps': step,
                                                      'seconds': round(time.time() - t_start, 1),
                                                      'tinker_state_path': st.path})
    print('done', att, flush=True)
    return att


if __name__ == '__main__':
    main()
