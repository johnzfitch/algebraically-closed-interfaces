"""From-scratch decoder-only transformer with a word-level vocabulary (the zero-exposure model).

Pre-LayerNorm blocks, rotary position embeddings computed from the attention mask (so left padding does not
shift positions), tied input/output embeddings. One token per word: every name is a single token.
"""
from __future__ import annotations

import json
import math
import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backends import _Common, _pad_left, _pad_right
from .primitives import PRIMITIVES
from .world import World

SPECIALS = ['<pad>', '<bos>', '<eos>', '<unk>']
SYNTAX = ['(', ')', ':', ';', '.', '@', '|', 'x', 'return']
_PROMPT_TOK = re.compile(r'[A-Za-z]+|[^\sA-Za-z]')


def prompt_words():
    words = {'Task', 'then', 'Program', ',', '.', ':'}
    for p in PRIMITIVES:
        for s in p.phrasings:
            words.update(_PROMPT_TOK.findall(s))
    return sorted(words)


def build_vocab(world: World):
    v = list(SPECIALS)
    for w in SYNTAX + prompt_words() + sorted(world.all_names()):
        if w not in v:
            v.append(w)
    return v


def rope(x, pos, base=10000.0):
    # x: (B, h, T, d), pos: (B, T)
    d = x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    ang = pos[:, None, :, None].float() * inv[None, None, None, :]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
    return out.type_as(x)


class Block(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x, pos, attn_mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, pos), rope(k, pos)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class TinyLM(nn.Module):
    def __init__(self, vocab, d, n_layers, n_heads, ff):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, n_heads, ff) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d)
        nn.init.normal_(self.emb.weight, std=0.02)
        for b in self.blocks:
            for lin in (b.qkv, b.up):
                nn.init.normal_(lin.weight, std=0.02)
            for lin in (b.o, b.down):
                nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2 * n_layers))

    def forward(self, ids, mask, return_hidden=False):
        B, T = ids.shape
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        causal = torch.ones(T, T, dtype=torch.bool, device=ids.device).tril()
        attn = causal[None, None] & mask.bool()[:, None, None, :]
        attn = attn | torch.eye(T, dtype=torch.bool, device=ids.device)[None, None]   # pads attend to self
        x = self.emb(ids)
        hs = [x]
        for b in self.blocks:
            x = b(x, pos, attn)
            hs.append(x)
        logits = self.ln(x) @ self.emb.weight.T
        return (logits, hs) if return_hidden else logits


class ScratchLM(_Common):
    def __init__(self, world: World, d=320, n_layers=6, n_heads=5, ff_mult=4, seed=0, device='cuda'):
        self.device = device
        self.vocab = build_vocab(world)
        self.stoi = {w: i for i, w in enumerate(self.vocab)}
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = 0, 1, 2, 3
        self.n_layers = n_layers
        self.arch = {'d': d, 'n_layers': n_layers, 'n_heads': n_heads, 'ff': ff_mult * d, 'vocab': len(self.vocab)}
        torch.manual_seed(seed)
        self.model = TinyLM(len(self.vocab), d, n_layers, n_heads, ff_mult * d).to(device)

    def describe(self):
        return {'arch': self.arch, 'params': sum(p.numel() for p in self.model.parameters()),
                'eos_id': self.eos_id, 'pad_id': self.pad_id}

    def trainable_parameters(self):
        return list(self.model.parameters())

    def grad_groups(self):
        g = {}
        for n, p in self.model.named_parameters():
            key = 'emb' if n.startswith('emb') else ('attn' if ('qkv' in n or '.o.' in n) else
                                                     ('mlp' if ('up' in n or 'down' in n) else 'norm'))
            g.setdefault(key, []).append(p)
        return g

    def _id(self, w):
        return self.stoi.get(w, self.unk_id)

    def encode_words(self, text):
        words = text.split()
        return [self._id(w) for w in words], list(range(len(words)))

    def prefix_ids(self, prompt):
        return [self.bos_id] + [self._id(w) for w in _PROMPT_TOK.findall(prompt)]

    def _forward_logits(self, ids, mask):
        return self.model(ids, mask)

    def generate(self, prefixes, max_new_tokens):
        ids, mask = _pad_left(prefixes, self.pad_id)
        ids, mask = ids.to(self.device), mask.to(self.device)
        done = torch.zeros(len(prefixes), dtype=torch.bool, device=self.device)
        outs = [[] for _ in prefixes]
        with torch.no_grad():
            for _ in range(max_new_tokens):
                nxt = self.model(ids, mask)[:, -1].argmax(-1)
                for i, t in enumerate(nxt.tolist()):
                    if not done[i]:
                        outs[i].append(t)
                done |= nxt == self.eos_id
                if bool(done.all()):
                    break
                ids = torch.cat([ids, nxt[:, None]], 1)
                mask = torch.cat([mask, torch.ones_like(nxt)[:, None]], 1)
        return outs

    def decode(self, ids):
        return ' ' + ' '.join(self.vocab[i] for i in ids)

    def hidden_states(self, seqs):
        ids, mask = _pad_right(seqs, self.pad_id)
        with torch.no_grad():
            _, hs = self.model(ids.to(self.device), mask.to(self.device), return_hidden=True)
        return hs

    def save_checkpoint(self, path):
        os.makedirs(path, exist_ok=True)
        tmp = os.path.join(path, 'model.pt.tmp')
        torch.save({'state_dict': self.model.state_dict(), 'arch': self.arch, 'vocab': self.vocab}, tmp)
        os.replace(tmp, os.path.join(path, 'model.pt'))

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()
