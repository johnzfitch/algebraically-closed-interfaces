"""Re-run teacher forcing and greedy generation at batch size 1 on the items where the batched eval of a finished
run had TF-exactness != generated-exactness. Writes <attempt>/checks/tf_gen_batch1_step<N>.json (append-safe: new file
per call, timestamped)."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from algenv.env_setup import configure_env  # noqa: E402

configure_env()
import torch  # noqa: E402
from peft import set_peft_model_state_dict  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from algenv import runio  # noqa: E402
from algenv.backends import HFLoRA  # noqa: E402
from algenv.data import read_jsonl  # noqa: E402
from algenv.evaluate import MAX_NEW_TOKENS, teacher_forced  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('attempt')
ap.add_argument('--step', type=int, required=True)
ap.add_argument('--batch-gen', type=int, default=64)
a = ap.parse_args()
cfg = json.load(open(os.path.join(a.attempt, 'config.json')))
lm = HFLoRA(cfg['model'], rank=cfg['rank'], alpha=cfg['alpha'], seed=cfg['seed'])
sd = load_file(os.path.join(a.attempt, 'adapters', f'step_{a.step:06d}', 'adapter_model.safetensors'))
res = set_peft_model_state_dict(lm.model, sd)
lm.eval()
ddir = os.path.join(runio.ROOT, 'data', cfg['study'], f'seed{cfg["seed"]}', cfg['coverage'])
out = {'attempt': a.attempt, 'step': a.step, 'unexpected_keys': list(getattr(res, 'unexpected_keys', []))[:5], 'rows': []}
for split in cfg['splits']:
    ev = [json.loads(l) for l in open(os.path.join(a.attempt, 'eval', f'step_{a.step:06d}', f'{split}.jsonl'))]
    bad = [r['id'] for r in ev if r['exact_tf'] != r['exact_ids']]
    if not bad:
        continue
    items = {it['id']: it for it in read_jsonl(os.path.join(ddir, f'test_{split}.jsonl'))}
    old = {r['id']: r for r in ev}
    for iid in bad:
        it = items[iid]
        tf1 = teacher_forced(lm, [it], cfg['arm'], 1)[0]
        tf_exact = bool((tf1['argmax_ids'] == tf1['target_ids']).all())
        g1 = lm.generate([lm.prefix_ids(it['prompt'])], MAX_NEW_TOKENS)[0]
        gen_exact = g1 == list(tf1['target_ids'])
        margin = None
        lp = tf1['topk_logprobs']
        if not tf_exact or True:
            gap = lp[:, 0] - lp[:, 1]
            margin = float(gap.min())
        out['rows'].append({'split': split, 'id': iid, 'batched_tf': old[iid]['exact_tf'],
                            'batched_gen': old[iid]['exact_ids'], 'b1_tf': tf_exact, 'b1_gen': gen_exact,
                            'b1_agree': tf_exact == gen_exact, 'min_top1_top2_gap': margin})
        print(out['rows'][-1], flush=True)
n = len(out['rows'])
out['summary'] = {'n': n, 'b1_agree': sum(r['b1_agree'] for r in out['rows']),
                  'b1_tf_equals_batched_tf': sum(r['b1_tf'] == r['batched_tf'] for r in out['rows']),
                  'b1_gen_equals_batched_gen': sum(r['b1_gen'] == r['batched_gen'] for r in out['rows'])}
os.makedirs(os.path.join(a.attempt, 'checks'), exist_ok=True)
runio.write_json(os.path.join(a.attempt, 'checks', f'tf_gen_batch1_step{a.step}_{runio.now_tag()}.json'), out)
print(out['summary'])
