"""Puts trained networks where the engine reads them, at half size.   python tools/pack_ears.py notes=<file.pt> drums=<file.pt> cut=<file.pt>"""
import sys
from pathlib import Path
import numpy as np
import torch
out = Path(__file__).resolve().parent.parent / 'engine' / 'beatdecon' / 'ears'; out.mkdir(exist_ok=True)
for a in sys.argv[1:]:
    name, f = a.split('=', 1); w = torch.load(f, map_location='cpu', weights_only=True); d = {k: v.numpy().astype(np.float16) if v.is_floating_point() and 'running' not in k else v.numpy() for k, v in w.items()}; np.savez_compressed(out / f'{name}.npz', **d); print(name, (out / f'{name}.npz').stat().st_size // 1000, 'kB')
