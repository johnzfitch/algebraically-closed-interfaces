"""Stage 0 Tinker smoke test (WSL): a short Inkling 2 Mini LoRA run with every API path the real driver needs.

    ~/venvs/algenv-tinker/bin/python scripts/tinker_smoke.py

Checks: rendering (generation prompt vs supervised prompt), forward_backward/optim_step timing, per-token logprobs
from forward, greedy sampling at temperature 0 (determinism across two calls), prompt top-k logprobs,
sampler/state checkpoints, download of the weights, deletion, and what the account holds afterwards.
Writes scratch/tinker_smoke.json.
"""
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import tinker  # noqa: E402
from tinker import types  # noqa: E402
from tinker_cookbook.renderers import Message  # noqa: E402
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer  # noqa: E402
from tinker_cookbook.supervised.common import datum_from_model_input_weights  # noqa: E402
from tinker_cookbook.tokenizer_utils import get_tokenizer  # noqa: E402

from algenv.data import read_jsonl  # noqa: E402
from algenv.tinker_common import INKLING, _read_key, service_client  # noqa: E402

OUT = {}
T0 = time.time()


def log(k, v):
    OUT[k] = v
    print(k, json.dumps(v, default=str)[:600], flush=True)


def save():
    p = os.path.join(ROOT, 'scratch', 'tinker_smoke.json')
    with open(p + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(OUT, f, indent=1, default=str)
    os.replace(p + '.tmp', p)


tok = get_tokenizer(INKLING)
rend = TmlV0Renderer(tok)
d = os.path.join(ROOT, 'data', 'exp1', 'seed900', 'sparse')
train = read_jsonl(os.path.join(d, 'train_n2000.jsonl'))[:64]
test = read_jsonl(os.path.join(d, 'test_iid.jsonl'))[:8]
ARM = 'X'


def sup(it):
    msgs = [Message(role='user', content=it['prompt']), Message(role='assistant', content=it['targets'][ARM])]
    return rend.build_supervised_example(msgs, effort=0.0)


def gen_prompt(it):
    return rend.build_generation_prompt([Message(role='user', content=it['prompt'])], effort=0.0)


mi, w = sup(test[0])
ids = mi.to_ints()
first = w.tolist().index(1.0)
gp = gen_prompt(test[0]).to_ints()
log('render', {'n_total': len(ids), 'n_prompt_unweighted': first, 'gen_prompt_len': len(gp),
               'gen_prompt_is_prefix': ids[:len(gp)] == gp,
               'gen_prompt_extra_vs_unweighted': [tok.decode([t]) for t in gp[first:]] if len(gp) > first else [],
               'weighted_decoded': tok.decode(ids[first:]),
               'stop_sequences': rend.get_stop_sequences()})

sc = service_client()
t = time.time()
tc = sc.create_lora_training_client(base_model=INKLING, rank=16, seed=900)
log('create_training_client_s', round(time.time() - t, 1))
log('training_info', tc.get_info().model_dump(mode='json') if hasattr(tc.get_info(), 'model_dump') else str(tc.get_info()))

data = [datum_from_model_input_weights(*sup(it)) for it in train]
adam = types.AdamParams(learning_rate=2e-4, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0)
steps = []
for s in range(4):
    batch = data[s * 16:(s + 1) * 16]
    t = time.time()
    fb = tc.forward_backward(batch, 'cross_entropy')
    op = tc.optim_step(adam)
    fbr, opr = fb.result(), op.result()
    lp = [o['logprobs'].to_torch() for o in fbr.loss_fn_outputs]
    wts = [b.loss_fn_inputs['weights'].to_torch() for b in batch]
    nll = float(sum(-(a * b).sum() for a, b in zip(lp, wts)) / sum(b.sum() for b in wts))
    steps.append({'step': s + 1, 'seconds': round(time.time() - t, 2), 'nll_per_token': nll,
                  'metrics': fbr.metrics, 'optim_metrics': getattr(opr, 'metrics', None)})
    print(steps[-1], flush=True)
log('steps', steps)
log('forward_output_keys', list(fbr.loss_fn_outputs[0].keys()))

t = time.time()
sp = tc.save_weights_for_sampler('smoke_s4').result()
log('save_weights_for_sampler', {'path': sp.path, 'seconds': round(time.time() - t, 1)})
samp = sc.create_sampling_client(model_path=sp.path)

# greedy generation, twice, for determinism
params = types.SamplingParams(max_tokens=128, temperature=0.0, stop=rend.get_stop_sequences())
gens = []
t = time.time()
futs = [samp.sample(prompt=gen_prompt(it), num_samples=1, sampling_params=params) for it in test]
r1 = [f.result() for f in futs]
futs = [samp.sample(prompt=gen_prompt(it), num_samples=1, sampling_params=params) for it in test]
r2 = [f.result() for f in futs]
for it, a, b in zip(test, r1, r2):
    ta, tb = a.sequences[0].tokens, b.sequences[0].tokens
    gens.append({'id': it['id'], 'same_twice': ta == tb, 'n': len(ta), 'stop_reason': str(a.sequences[0].stop_reason),
                 'text': tok.decode(ta), 'target': it['targets'][ARM]})
log('greedy', {'seconds_16_calls': round(time.time() - t, 1), 'rows': gens})

# teacher-forced: prompt logprobs with top-k on the full supervised sequence
t = time.time()
mi, w = sup(test[0])
r = samp.sample(prompt=mi, num_samples=1, sampling_params=types.SamplingParams(max_tokens=1, temperature=0.0),
                include_prompt_logprobs=True, topk_prompt_logprobs=20).result()
tk = r.topk_prompt_logprobs
log('prompt_logprobs', {'seconds': round(time.time() - t, 1), 'n_prompt_lp': len(r.prompt_logprobs),
                        'first_vals': r.prompt_logprobs[:3], 'last_vals': r.prompt_logprobs[-5:],
                        'topk_len': len(tk) if tk else None,
                        'topk_last': tk[-1][:5] if tk else None})
# compare with training-side forward logprobs on the same datum
fo = tc.forward([datum_from_model_input_weights(mi, w)], 'cross_entropy').result()
flp = fo.loss_fn_outputs[0]['logprobs'].to_torch().tolist()
plp = r.prompt_logprobs[1:]
first = w.tolist().index(1.0)
diffs = [abs(a - b) for a, b in zip(flp[first - 1:], plp[first - 1:]) if b is not None]
log('forward_vs_sampler_logprob', {'max_abs_diff_weighted': max(diffs) if diffs else None, 'n': len(diffs)})

t = time.time()
st = tc.save_state('smoke_state').result()
log('save_state', {'path': st.path, 'seconds': round(time.time() - t, 1)})

rc = tinker.RestClient(api_key=_read_key())
info = tc.get_info()
run_id = getattr(info, 'model_id', None) or tc.model_id
ck = rc.list_checkpoints(run_id).result()
log('checkpoints_after', ck.model_dump(mode='json'))
save()

# download the sampler weights (adapter) through the CLI code path
import subprocess  # noqa: E402
dl = os.path.join(ROOT, 'scratch', 'tinker_smoke_download')
os.makedirs(dl, exist_ok=True)
t = time.time()
env = dict(os.environ, TINKER_API_KEY=_read_key())
p = subprocess.run([os.path.join(os.path.dirname(sys.executable), 'tinker'), 'checkpoint', 'download', sp.path,
                    '--output', dl], capture_output=True, text=True, env=env)
files = []
for root, _, fs in os.walk(dl):
    for f in fs:
        files.append({'f': os.path.relpath(os.path.join(root, f), dl), 'bytes': os.path.getsize(os.path.join(root, f))})
log('download', {'rc': p.returncode, 'seconds': round(time.time() - t, 1), 'stdout': p.stdout[-800:],
                 'stderr': p.stderr[-800:], 'files': files})
ck = rc.list_checkpoints(run_id).result()
log('checkpoints_after_download', ck.model_dump(mode='json'))
log('total_seconds', round(time.time() - T0, 1))
save()
