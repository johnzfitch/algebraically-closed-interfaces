"""Stage 0: load each local base model text-only, report class, parameters, memory and LoRA target modules."""
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from algenv.env_setup import configure_env  # noqa: E402

configure_env()
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer

REPOS = {'qwen3.5-2b-base': 'Qwen/Qwen3.5-2B-Base', 'gemma-4-e2b': 'google/gemma-4-E2B',
         'smollm3-3b-base': 'HuggingFaceTB/SmolLM3-3B-Base'}

out = {}
for short in (sys.argv[1:] or REPOS):
    repo = REPOS[short]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map='cuda')
    except Exception as e:  # noqa: BLE001
        out[short] = {'error': repr(e)[:2000]}
        print(short, 'LOAD FAILED', repr(e)[:500], flush=True)
        continue
    tok = AutoTokenizer.from_pretrained(repo)
    load_s = time.time() - t
    n_params = sum(p.numel() for p in model.parameters())
    linear = Counter()
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear):
            linear[name.split('.')[-1]] += 1
    top = [n for n, _ in model.named_children()]
    ids = tok('Task: reverse the list.\nProgram:', return_tensors='pt').input_ids.cuda()
    with torch.no_grad():
        o = model.generate(ids, max_new_tokens=12, do_sample=False)
    out[short] = {
        'class': type(model).__name__, 'params': n_params, 'load_seconds': round(load_s, 1),
        'mem_allocated_gb': round(torch.cuda.memory_allocated() / 2**30, 2), 'linear_modules': dict(linear),
        'children': top, 'config_model_type': model.config.model_type,
        'sample': tok.decode(o[0][ids.shape[1]:]),
        'has_vision_or_audio': any(k in n for n, _ in model.named_modules() for k in ('vision', 'audio'))
    }
    print(short, json.dumps(out[short], indent=1), flush=True)
    del model
    torch.cuda.empty_cache()
json.dump(out, open('scratch/model_probe.json', 'w'), indent=1)
