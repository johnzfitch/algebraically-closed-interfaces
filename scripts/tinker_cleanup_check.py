"""Stage 0: download the smoke run's training state (does it carry optimizer state?), then delete both smoke
checkpoints and list what the account holds. Appends to scratch/tinker_cleanup.json."""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import tinker  # noqa: E402

from algenv.tinker_common import _read_key  # noqa: E402

smoke = json.load(open(os.path.join(ROOT, 'scratch', 'tinker_smoke.json')))
state_path = smoke['save_state']['path']
sampler_path = smoke['save_weights_for_sampler']['path']
run_id = state_path.split('//')[1].split('/')[0]
rc = tinker.RestClient(api_key=_read_key())
out = {}
dl = os.path.join(ROOT, 'scratch', 'tinker_smoke_download')
t = time.time()
p = subprocess.run([os.path.join(os.path.dirname(sys.executable), 'tinker'), 'checkpoint', 'download', state_path,
                    '--output', dl], capture_output=True, text=True, env=dict(os.environ, TINKER_API_KEY=_read_key()))
files = []
for root, _, fs in os.walk(dl):
    for f in fs:
        if 'weights_smoke_state' in root:
            files.append({'f': f, 'bytes': os.path.getsize(os.path.join(root, f))})
out['state_download'] = {'rc': p.returncode, 'seconds': round(time.time() - t, 1), 'files': files,
                         'stderr': p.stderr[-500:]}
print(out['state_download'], flush=True)
out['before_delete'] = [c.checkpoint_id for c in rc.list_checkpoints(run_id).result().checkpoints]
for cid in ('sampler_weights/smoke_s4', 'weights/smoke_state'):
    try:
        rc.delete_checkpoint(run_id, cid).result()
        out[f'delete {cid}'] = 'ok'
    except Exception as e:  # noqa: BLE001
        out[f'delete {cid}'] = repr(e)[:300]
time.sleep(5)
out['after_delete'] = [c.checkpoint_id for c in rc.list_checkpoints(run_id).result().checkpoints]
out['user_checkpoints_after'] = [c.tinker_path for c in rc.list_user_checkpoints(limit=100).result().checkpoints]
print(json.dumps(out, indent=1))
with open(os.path.join(ROOT, 'scratch', 'tinker_cleanup.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=1)
