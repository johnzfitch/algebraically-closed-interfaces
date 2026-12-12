"""Process environment for local GPU work. Call configure_env() before importing torch or transformers.

* USE_HUB_KERNELS=NO: transformers otherwise downloads kernel code from the Hub at run time (not pinned).
* CC: triton-windows looks for its bundled TinyCC under the *venv's* site-packages, but triton lives in the user
  site-packages, so it falls back to a MinGW gcc that cannot read the \\\\?\\ long-path prefix triton uses.
  Point CC at the bundled tcc.exe. (Without this, Qwen3.5's flash-linear-attention kernels fail to build.)
"""
from __future__ import annotations

import importlib.util
import os
import sys


def configure_env() -> dict:
    os.environ.setdefault('USE_HUB_KERNELS', 'NO')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    if sys.platform == 'win32' and 'CC' not in os.environ:
        spec = importlib.util.find_spec('triton')
        if spec and spec.origin:
            tcc = os.path.join(os.path.dirname(spec.origin), 'runtime', 'tcc', 'tcc.exe')
            if os.path.exists(tcc):
                os.environ['CC'] = tcc
    return {k: os.environ.get(k) for k in ('USE_HUB_KERNELS', 'CC', 'TOKENIZERS_PARALLELISM')}
