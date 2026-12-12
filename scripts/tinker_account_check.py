"""Stage 0: what the Tinker account offers and already holds. Writes scratch/tinker_account.json (no secrets)."""
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from algenv.tinker_common import INKLING, service_client  # noqa: E402


def dump(o):
    if hasattr(o, 'model_dump'):
        return o.model_dump(mode='json')
    return json.loads(json.dumps(o, default=str))


sc = service_client()
caps = sc.get_server_capabilities()
rc = sc.create_rest_client()
out = {'capabilities': dump(caps)}
for name, call in [('whoami', lambda: rc.whoami().result()),
                   ('training_runs', lambda: rc.list_training_runs(limit=100).result()),
                   ('user_checkpoints', lambda: rc.list_user_checkpoints(limit=100).result()),
                   ('storage', lambda: rc.get_current_checkpoint_storage_usage().result())]:
    try:
        out[name] = dump(call())
    except Exception as e:  # noqa: BLE001
        out[name] = {'error': repr(e)[:500]}
w = out.get('whoami')
if isinstance(w, dict):                       # keep identifiers out of the saved file
    out['whoami'] = {k: ('<redacted>' if any(s in k.lower() for s in ('email', 'name', 'key', 'token')) else v)
                     for k, v in w.items()}
models = [m.get('model_name') for m in out['capabilities'].get('supported_models', [])]
out['inkling_listed'] = INKLING in models or any('Inkling' in (m or '') for m in models)
os.makedirs(os.path.join(ROOT, 'scratch'), exist_ok=True)
with open(os.path.join(ROOT, 'scratch', 'tinker_account.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=1)
print('models', [m for m in models if m and ('Inkling' in m or 'free' in m)][:20])
print('inkling listed', out['inkling_listed'])
for k in ('training_runs', 'user_checkpoints', 'storage'):
    v = out[k]
    print(k, json.dumps(v)[:400])
