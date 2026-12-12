"""Local trainer: LoRA on a Hugging Face base model, or the from-scratch word-level model.

    python -m algenv.train_local --model qwen3.5-2b-base --arm X --coverage sparse --seed 900 \
        --n-composed 2000 --epochs 10 --phase stage0

Run folder: runs/<study>/<phase>/<model>/<coverage>/<arm>/seed<seed>/attempt_<timestamp>/
    config.json, provenance.json, sources/, git_diff.patch, data_manifest.json, console.log
    train_steps.jsonl        one row per optimizer step (loss, grad norms, lr, batch item indices, timing)
    eval_summary.jsonl       one row per split per eval point
    eval/step_<n>/<split>.npz|.jsonl   (see evaluate.py)
    adapters/step_<n>/       weights at step 0, every eval point and the end
    final_state.pt           optimizer, scheduler, every RNG state, data generator, step, tokens seen
    probes/final.npz         hidden states (all layers) at name-start positions of the fixed probe set
    done.json                written last; its absence marks an incomplete attempt
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time

from .env_setup import configure_env

ENV = configure_env()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import runio  # noqa: E402
from .data import read_jsonl  # noqa: E402
from .evaluate import evaluate_all  # noqa: E402
from .world import World  # noqa: E402

SPLITS = ('atomic', 'iid', 'pair', 'pair_d2', 'atomic_only', 'depth', 'depth_pair')


class Tee:
    def __init__(self, path, stream):
        self.f = open(path, 'a', encoding='utf-8')
        self.s = stream

    def write(self, x):
        self.s.write(x)
        self.f.write(x)
        self.f.flush()

    def flush(self):
        self.s.flush()
        self.f.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.s, name)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--arm', required=True, choices=['P', 'U', 'L', 'X'])
    ap.add_argument('--coverage', required=True, choices=['k2', 'k3', 'sparse', 'dense'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--study', default='exp1')
    ap.add_argument('--phase', required=True, help='folder level: stage0, gate, calib, main, ...')
    ap.add_argument('--n-composed', type=int, default=2000)
    ap.add_argument('--epochs', type=float, default=10)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--micro-batch-size', type=int, default=None, help='gradient accumulation; same effective batch')
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--alpha', type=int, default=32)
    ap.add_argument('--warmup-frac', type=float, default=0.05)
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--grad-clip', type=float, default=1.0)
    ap.add_argument('--n-evals', type=int, default=5, help='eval points besides step 0, evenly spaced')
    ap.add_argument('--max-steps', type=int, default=None, help='stop early (launch gate); schedule unchanged')
    ap.add_argument('--eval-splits', nargs='*', default=None)
    ap.add_argument('--gen-policy', default='all', choices=['all', 'verify'])
    ap.add_argument('--eval-batch-size', type=int, default=16)
    ap.add_argument('--gen-batch-size', type=int, default=64)
    ap.add_argument('--gpu-mem-cap-gb', type=float, default=20.0,
                    help='per-process CUDA memory cap (0 = none). On Windows the driver spills to system RAM instead '
                         'of failing, so without a cap the caching allocator never frees its cache (STAGE0.md)')
    ap.add_argument('--probe-per-split', type=int, default=100)
    ap.add_argument('--run-root', default=None)
    ap.add_argument('--scratch-d', type=int, default=320)
    ap.add_argument('--scratch-layers', type=int, default=6)
    ap.add_argument('--scratch-heads', type=int, default=5)
    return ap.parse_args(argv)


def data_dir(root, study, seed):
    return os.path.join(root, 'data', study, f'seed{seed}')


def load_data(args, root):
    sd = data_dir(root, args.study, args.seed)
    with open(os.path.join(sd, 'world.json'), encoding='utf-8') as f:
        world = World.from_json(f.read())
    cd = os.path.join(sd, args.coverage)
    train_path = os.path.join(cd, f'train_n{args.n_composed}.jsonl')
    train = read_jsonl(train_path)
    tests = {s: read_jsonl(os.path.join(cd, f'test_{s}.jsonl')) for s in SPLITS}
    with open(os.path.join(sd, 'manifest.json'), encoding='utf-8') as f:
        manifest = json.load(f)
    used = {os.path.relpath(p, sd).replace(os.sep, '/') for p in
            [train_path] + [os.path.join(cd, f'test_{s}.jsonl') for s in SPLITS] + [os.path.join(sd, 'world.json')]}
    for rel in used:
        if runio.sha256_file(os.path.join(sd, rel)) != manifest['files'][rel]:
            raise RuntimeError(f'data file {rel} does not match its manifest hash')
    return world, train, tests, {'seed_dir': sd, 'files': {r: manifest['files'][r] for r in sorted(used)},
                                 'generator_sources': manifest['sources'],
                                 'name_pool_sha256': manifest['name_pool_sha256']}


def make_backend(args, world):
    if args.model == 'scratch':
        from .scratch import ScratchLM
        return ScratchLM(world, d=args.scratch_d, n_layers=args.scratch_layers, n_heads=args.scratch_heads,
                         seed=args.seed)
    from .backends import HFLoRA
    return HFLoRA(args.model, rank=args.rank, alpha=args.alpha, seed=args.seed)


def probe_items(tests, n):
    return tests['iid'][:n] + tests['pair'][:n]


def name_start_positions(lm, item, arm, world):
    """Positions whose next token is the first sub-token of a name (primitive or field) in the target."""
    pre = lm.prefix_ids(item['prompt'])
    ids, widx = lm.encode_words(item['targets'][arm])
    names = set(world.all_names())
    words = item['targets'][arm].split()
    pos, kinds = [], []
    seen = set()
    for k, w in enumerate(widx):
        if w in seen:
            continue
        seen.add(w)
        if words[w] in names:
            pos.append(len(pre) + k - 1)
            kinds.append(w)
    return pre + ids + [lm.eos_id], pos, kinds


def run_probes(lm, items, arm, world, out_path, batch=16):
    rows_h, meta = [], []
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        seqs, poss = [], []
        for it in chunk:
            s, p, k = name_start_positions(lm, it, arm, world)
            seqs.append(s)
            poss.append(p)
            meta.append({'id': it['id'], 'word_index': k})
        hs = lm.hidden_states(seqs)
        for j, p in enumerate(poss):
            idx = torch.tensor(p, device=hs[0].device)
            rows_h.append(torch.stack([h[j, idx].float() for h in hs], 0).cpu().numpy())   # (L+1, P, H)
    offs = np.zeros(len(rows_h) + 1, np.int64)
    offs[1:] = np.cumsum([r.shape[1] for r in rows_h])
    hidden = np.concatenate([r.transpose(1, 0, 2) for r in rows_h], 0)                     # (sumP, L+1, H)
    widx = np.concatenate([np.asarray(m['word_index'], np.int32) for m in meta])
    tmp = out_path + '.tmp.npz'
    np.savez(tmp, hidden=hidden.astype(np.float32), offsets=offs, word_index=widx,
             ids=np.asarray([m['id'] for m in meta]))
    os.replace(tmp, out_path)
    return hidden.nbytes


def main(argv=None):
    args = parse_args(argv)
    root = runio.ROOT
    run_root = args.run_root or os.path.join(root, 'runs')
    run_dir = os.path.join(run_root, args.study, args.phase, args.model, args.coverage, args.arm, f'seed{args.seed}')
    att = runio.make_attempt_dir(run_dir)
    sys.stdout = Tee(os.path.join(att, 'console.log'), sys.__stdout__)
    sys.stderr = Tee(os.path.join(att, 'console.log'), sys.__stderr__)
    print('attempt', att, flush=True)

    if torch.cuda.is_available() and args.gpu_mem_cap_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_cap_gb * 2 ** 30 / total))
    runio.seed_everything(args.seed)
    world, train, tests, data_info = load_data(args, root)
    runio.write_json(os.path.join(att, 'data_manifest.json'), data_info)
    lm = make_backend(args, world)

    n_train = len(train)
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    total_steps = int(round(args.epochs * steps_per_epoch))
    eval_steps = sorted({0} | {int(round(k * total_steps / args.n_evals)) for k in range(1, args.n_evals + 1)})
    stop_at = min(total_steps, args.max_steps) if args.max_steps is not None else total_steps
    if args.max_steps is not None:
        eval_steps = sorted({s for s in eval_steps if s <= stop_at} | {stop_at})
    cfg = {**vars(args), 'n_train': n_train, 'steps_per_epoch': steps_per_epoch, 'total_steps': total_steps,
           'stop_at': stop_at, 'eval_steps': eval_steps, 'env': ENV, 'backend': lm.describe(),
           'splits': list(args.eval_splits or SPLITS), 'attempt_dir': att}
    runio.write_json(os.path.join(att, 'config.json'), cfg)
    runio.write_provenance(att, extra={'config': cfg})

    params = lm.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.weight_decay)
    warm = max(1, int(round(args.warmup_frac * total_steps)))

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        return max(0.0, (total_steps - step) / max(1, total_steps - warm))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    data_gen = torch.Generator().manual_seed(args.seed + 1_000_003)
    groups = lm.grad_groups()
    splits = args.eval_splits or list(SPLITS)
    eval_tests = {s: tests[s] for s in splits}

    steps_log = runio.JsonlLog(os.path.join(att, 'train_steps.jsonl'))
    eval_log = runio.JsonlLog(os.path.join(att, 'eval_summary.jsonl'))
    t_start = time.time()

    def do_eval(step):
        lm.eval()
        rng_before = runio.rng_state(data_gen)
        lm.save_checkpoint(os.path.join(att, 'adapters', f'step_{step:06d}'))
        t = time.time()
        summ = evaluate_all(lm, eval_tests, world, args.arm, args.coverage, os.path.join(att, 'eval'), step,
                            batch_size=args.eval_batch_size, gen_batch_size=args.gen_batch_size,
                            gen_policy=args.gen_policy)
        runio.set_rng_state(rng_before, data_gen)       # evaluation never draws from the training streams
        gc.collect()                                    # release the eval's cached blocks before training resumes
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for s, row in summ.items():
            eval_log.write({'step': step, **row, 'wall': round(time.time() - t_start, 2)})
        print(f'[eval step {step}] ' + ' '.join(f'{s}={r["exact"]:.3f}' for s, r in summ.items())
              + f' ({time.time() - t:.0f}s)', flush=True)
        lm.train()

    step, tokens_seen, epoch = 0, 0, 0
    order = torch.randperm(n_train, generator=data_gen)
    pos = 0
    lm.train()
    if 0 in eval_steps:
        do_eval(0)
    while step < stop_at:
        if pos >= n_train:
            epoch += 1
            order = torch.randperm(n_train, generator=data_gen)
            pos = 0
        idx = order[pos:pos + args.batch_size].tolist()
        pos += len(idx)
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        mb = args.micro_batch_size or len(idx)
        chunks = [idx[c:c + mb] for c in range(0, len(idx), mb)]
        if len(chunks) == 1:
            loss, n_tok = lm.batch_loss([train[i] for i in idx], args.arm)
            loss.backward()
        else:
            # gradient accumulation: each chunk's mean loss weighted by its share of the batch's target tokens,
            # so the summed gradient equals the full-batch per-token mean
            ntoks = [lm.count_target_tokens([train[i] for i in ch], args.arm) for ch in chunks]
            n_tok = sum(ntoks)
            loss = 0.0
            for ch, nt in zip(chunks, ntoks):
                l, n_c = lm.batch_loss([train[i] for i in ch], args.arm)
                assert n_c == nt
                (l * (nt / n_tok)).backward()
                loss = loss + l.detach() * (nt / n_tok)
        gnorms = {g: float(torch.norm(torch.stack([p.grad.detach().float().norm() for p in ps if p.grad is not None])))
                  for g, ps in groups.items() if any(p.grad is not None for p in ps)}
        total = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip if args.grad_clip > 0 else float('inf')))
        lr_now = sched.get_last_lr()[0]
        opt.step()
        sched.step()
        step += 1
        tokens_seen += n_tok
        loss = loss.detach()
        if not math.isfinite(float(loss)):
            torch.save({'step': step, 'batch': idx, 'opt': opt.state_dict(), 'rng': runio.rng_state(data_gen)},
                       os.path.join(att, f'failure_step{step}.pt'))
            lm.save_checkpoint(os.path.join(att, 'adapters', f'failure_step_{step:06d}'))
            raise RuntimeError(f'non-finite loss at step {step}')
        steps_log.write({'step': step, 'epoch': epoch, 'loss': float(loss), 'n_target_tokens': n_tok,
                         'tokens_seen': tokens_seen, 'lr': lr_now, 'grad_norm': total, 'grad_norm_groups': gnorms,
                         'batch_items': idx, 'step_time': round(time.time() - t0, 4),
                         'wall': round(time.time() - t_start, 2),
                         'gpu_mem_gb': round(torch.cuda.memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None,
                         'gpu_peak_gb': round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None,
                         'n_micro': len(chunks)})
        if step % 25 == 0:
            print(f'step {step}/{stop_at} loss {float(loss):.4f} gnorm {total:.3f} lr {lr_now:.2e} '
                  f'{time.time() - t0:.2f}s/step', flush=True)
        if step in eval_steps:
            do_eval(step)
    steps_log.close()
    eval_log.close()

    lm.eval()
    torch.save({'optimizer': opt.state_dict(), 'scheduler': sched.state_dict(), 'rng': runio.rng_state(data_gen),
                'step': step, 'epoch': epoch, 'pos_in_epoch': pos, 'order': order, 'tokens_seen': tokens_seen},
               os.path.join(att, 'final_state.pt'))
    os.makedirs(os.path.join(att, 'probes'), exist_ok=True)
    nbytes = run_probes(lm, probe_items(tests, args.probe_per_split), args.arm, world,
                        os.path.join(att, 'probes', 'final.npz'))
    runio.write_json(os.path.join(att, 'done.json'), {'finished': runio.now_tag(), 'steps': step,
                                                      'seconds': round(time.time() - t_start, 1),
                                                      'probe_bytes': nbytes, 'gpu': runio.gpu_snapshot()})
    print('done', att, flush=True)
    return att


if __name__ == '__main__':
    main()
