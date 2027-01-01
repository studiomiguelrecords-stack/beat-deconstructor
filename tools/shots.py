"""Sorts a folder of drum one-shots by kind, for the practice pieces. Every 4th file is kept for the tests."""
import re
from pathlib import Path
import numpy as np
from beatdecon.audio import SR, load


def cls(p):
    n = p.stem.lower(); d = str(p.parent).lower()
    if re.search(r'crash|splash|china', n): return 'crash'
    if re.search(r'\boh\b|open|ophh|opn', n): return 'open'
    if re.search(r'hat|hh|\bch\b|closed', n) or 'hats' in d: return 'closed'
    if re.search(r'snare|snr|clap|rim|\bsd\b', n) or 'snare' in d: return 'snare'
    if re.search(r'kick|\bbd\b|bass ?drum', n) or 'kick' in d: return 'kick'
    if re.search(r'tom|perc|conga|bongo|cowb|clav|tamb|shak', n) or re.search(r'tom|perc', d): return 'perc'


def files(folder):
    """(for the averages, for the tests)"""
    out = {c: [] for c in ('kick', 'snare', 'closed', 'open', 'crash', 'perc')}
    for p in sorted(Path(folder).rglob('*.wav')):
        if 'Drums' in str(p) and cls(p) and p.stat().st_size < 1_500_000: out[cls(p)].append(p)
    return {c: [p for i, p in enumerate(v) if i % 4] for c, v in out.items()}, {c: v[::4] for c, v in out.items()}


def shot(p):
    try: x = load(p)
    except Exception: print('unreadable', p.name); return None
    top = np.abs(x).max()
    if top < 1e-3: return None
    x = x / top; a = max(0, int(np.argmax(np.abs(x) > .05)) - 60)
    return x[a:a + SR]
