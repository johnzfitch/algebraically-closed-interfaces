"""Tinker helpers (WSL side). The API key is read from the key file at run time and handed to the client only;
it is never written to disk, logged or printed."""
from __future__ import annotations

import os

KEY_PATHS = ('/mnt/c/Users/johnz/Desktop/tinker-api-key.txt', r'C:\Users\johnz\Desktop\tinker-api-key.txt')
INKLING = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'


def _read_key() -> str:
    for p in KEY_PATHS:
        if os.path.exists(p):
            with open(p, encoding='utf-8') as f:
                return f.read().strip()
    raise FileNotFoundError('Tinker key file not found')


def service_client(**kw):
    import tinker
    return tinker.ServiceClient(api_key=_read_key(), **kw)
