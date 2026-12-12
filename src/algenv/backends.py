"""Model backends for local training: Hugging Face base model + LoRA, and the from-scratch word-level model.

Both implement the LM protocol of evaluate.py plus what the trainer needs:
    trainable_parameters(), batch_loss(items, arm) -> (loss, n_target_tokens), save_checkpoint(dir),
    grad_groups() -> {group: [params]}, hidden_states(seqs) -> per-layer tensors
"""
from __future__ import annotations

import os
import re
from typing import Optional

import torch

# LoRA targets: every linear layer of the text decoder, excluding embeddings and the output head.
LORA_TARGETS = {
    'qwen3.5-2b-base': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'in_proj_b',
                        'in_proj_a', 'out_proj', 'gate_proj', 'up_proj', 'down_proj'],
    'gemma-4-e2b': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj',
                    'per_layer_input_gate', 'per_layer_projection'],
    'smollm3-3b-base': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    'granite-4.1-3b-base': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
}
REPOS = {'qwen3.5-2b-base': 'Qwen/Qwen3.5-2B-Base', 'gemma-4-e2b': 'google/gemma-4-E2B',
         'smollm3-3b-base': 'HuggingFaceTB/SmolLM3-3B-Base',
         'granite-4.1-3b-base': 'ibm-granite/granite-4.1-3b-base'}

# Pinned 2026-12-09 to the only snapshot in the local cache, which every stage-0 and calib_n1000 run loaded
# (revision=None then resolved to these).
REVISIONS = {'qwen3.5-2b-base': 'b1485b2fa6dfa1287294f269f5fb618e03d52d7c',
             'gemma-4-e2b': '433813a669639fd7eaa83155828e9000ed357d53',
             'smollm3-3b-base': 'd78a42f79198603e614095753484a04c10c2b940',
             'granite-4.1-3b-base': 'dacb9cb9157bec98e99b09f285c92a4d58405c96'}


def _pad_right(seqs, pad):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids, mask


def _pad_left(seqs, pad):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s)
        mask[i, T - len(s):] = 1
    return ids, mask


class _Common:
    eos_id: int
    pad_id: int

    def build_train_batch(self, items, arm):
        seqs, labels = [], []
        for it in items:
            pre = self.prefix_ids(it['prompt'])
            tgt, _ = self.encode_words(it['targets'][arm])
            tgt = tgt + [self.eos_id]
            seqs.append(pre + tgt)
            labels.append([-100] * len(pre) + tgt)
        ids, mask = _pad_right(seqs, self.pad_id)
        lab, _ = _pad_right(labels, -100)
        return ids, mask, lab

    def count_target_tokens(self, items, arm):
        return sum(len(self.encode_words(it['targets'][arm])[0]) + 1 for it in items)

    def batch_loss(self, items, arm):
        ids, mask, lab = self.build_train_batch(items, arm)
        ids, mask, lab = ids.to(self.device), mask.to(self.device), lab.to(self.device)
        logits = self._forward_logits(ids, mask)
        tgt = lab[:, 1:]
        sel = tgt != -100
        lg = logits[:, :-1][sel].float()           # only target positions go to float32 (vocab is ~250k wide)
        n = int(sel.sum())
        loss = torch.nn.functional.cross_entropy(lg, tgt[sel], reduction='sum') / n
        return loss, n

    def logits(self, batch):
        ids, mask = _pad_right(batch, self.pad_id)
        return self._forward_logits(ids.to(self.device), mask.to(self.device))


# ---------------------------------------------------------------------------- Hugging Face + LoRA
class HFLoRA(_Common):
    def __init__(self, model_key: str, rank: int, alpha: int, seed: int, device='cuda', revision: Optional[str] = None):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.model_key, self.device = model_key, device
        repo = REPOS[model_key]
        revision = revision or REVISIONS.get(model_key)
        self.repo, self.revision = repo, revision
        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        if model_key == 'gemma-4-e2b':
            from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
            cfg = AutoConfig.from_pretrained(repo, revision=revision)
            base = Gemma4ForCausalLM.from_pretrained(repo, revision=revision, config=cfg.text_config,
                                                     dtype=torch.bfloat16, device_map=device,
                                                     key_mapping={r'^model\.language_model\.': 'model.'})
        else:
            base = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch.bfloat16,
                                                        device_map=device)
        self.adds_bos = self.tok.bos_token_id is not None and self.tok('a')['input_ids'][:1] == [self.tok.bos_token_id]
        self.bos_id = self.tok.bos_token_id
        self.eos_id = self.tok.eos_token_id
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos_id
        torch.manual_seed(seed)                       # LoRA A initialisation is the only random draw here
        cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias='none',
                         target_modules=LORA_TARGETS[model_key], task_type='CAUSAL_LM')
        self.model = get_peft_model(base, cfg)
        self.lora_config = cfg.to_dict()
        self.n_layers = base.config.num_hidden_layers
        self._enc_cache = {}

    def describe(self):
        tr = sum(p.numel() for p in self.trainable_parameters())
        tot = sum(p.numel() for p in self.model.parameters())
        return {'repo': self.repo, 'revision': self.revision,
                'trainable_params': tr, 'total_params': tot, 'adds_bos': self.adds_bos, 'eos_id': self.eos_id,
                'pad_id': self.pad_id, 'lora': {k: (sorted(v) if isinstance(v, set) else v)
                                                for k, v in self.lora_config.items()}}

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def grad_groups(self):
        groups = {}
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                m = re.search(r'\.([A-Za-z_]+)\.lora_[AB]', n)
                groups.setdefault(m.group(1) if m else 'other', []).append(p)
        return groups

    def _enc(self, s):
        r = self._enc_cache.get(s)
        if r is None:
            r = self.tok(s, add_special_tokens=False)['input_ids']
            self._enc_cache[s] = r
        return r

    def encode_words(self, text):
        ids, widx = [], []
        for i, w in enumerate(text.split()):
            t = self._enc(' ' + w)
            ids += t
            widx += [i] * len(t)
        if ids != self._enc(text):
            raise RuntimeError(f'word-wise tokenization differs from whole-text tokenization: {text!r}')
        return ids, widx

    def prefix_ids(self, prompt):
        return ([self.bos_id] if self.adds_bos else []) + self._enc(prompt)

    def _forward_logits(self, ids, mask):
        return self.model(input_ids=ids, attention_mask=mask).logits

    def generate(self, prefixes, max_new_tokens):
        ids, mask = _pad_left(prefixes, self.pad_id)
        with torch.no_grad():
            out = self.model.generate(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                                      max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                                      eos_token_id=self.eos_id, pad_token_id=self.pad_id, temperature=None,
                                      top_p=None, top_k=None)
        res = []
        for row in out[:, ids.shape[1]:].tolist():
            if self.eos_id in row:
                row = row[:row.index(self.eos_id) + 1]
            res.append(row)
        return res

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def hidden_states(self, seqs):
        ids, mask = _pad_right(seqs, self.pad_id)
        with torch.no_grad():
            out = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device),
                             output_hidden_states=True)
        return out.hidden_states    # tuple(n_layers + 1) of (B, T, H)

    def save_checkpoint(self, path):
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)        # adapter_model.safetensors (fp32 adapter) + adapter_config.json

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()
