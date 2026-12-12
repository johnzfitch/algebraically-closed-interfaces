"""Stage 0: load Gemma 4 E2B text-only (Gemma4ForCausalLM) and check its logits match the multimodal model."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from algenv.env_setup import configure_env  # noqa: E402

configure_env()
import torch  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM  # noqa: E402

repo = 'google/gemma-4-E2B'
tok = AutoTokenizer.from_pretrained(repo)
cfg = AutoConfig.from_pretrained(repo)
text = ['Task: sort ascending, then remove duplicates, then reverse the list.\nProgram: pilom ( fatus : x ) ;',
        'Task: keep even numbers.\nProgram:']
enc = tok(text, return_tensors='pt', padding=True)
full = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, device_map='cuda')
with torch.no_grad():
    lf = full(input_ids=enc.input_ids.cuda(), attention_mask=enc.attention_mask.cuda()).logits.float().cpu()
del full
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
m, info = Gemma4ForCausalLM.from_pretrained(repo, config=cfg.text_config, dtype=torch.bfloat16, device_map='cuda',
                                            key_mapping={r'^model\.language_model\.': 'model.'},
                                            output_loading_info=True)
print('missing', sorted(info['missing_keys'])[:10], len(info['missing_keys']))
print('unexpected (first)', sorted(info['unexpected_keys'])[:5], len(info['unexpected_keys']))
print('mismatched', info.get('mismatched_keys'))
print('params', sum(p.numel() for p in m.parameters()), 'mem GB', round(torch.cuda.memory_allocated() / 2**30, 2))
with torch.no_grad():
    lt = m(input_ids=enc.input_ids.cuda(), attention_mask=enc.attention_mask.cuda()).logits.float().cpu()
mask = enc.attention_mask.bool()
d = (lf - lt).abs()[mask]
print('max abs logit diff', float(d.max()), 'argmax agree', float((lf.argmax(-1) == lt.argmax(-1))[mask].float().mean()))
from collections import Counter
c = Counter(n.split('.')[-1] for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear))
print('text linear modules', dict(c))
