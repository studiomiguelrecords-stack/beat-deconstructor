"""Builds drums.npz, the average drums the engine starts from. Only averages are kept, no sound can be rebuilt from them.
    python tools/make_drums.py <folder with one-shots> ; every 4th file is left out and kept for the tests."""
import sys, re
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(root / 'engine'))
from beatdecon import drums as D
from beatdecon.audio import load, SR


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
    out = {c: [] for c in D.CLASSES}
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


if __name__ == '__main__':
    B = D.bank(); W, C = [], []; rng = np.random.default_rng(1)
    for ci, (c, ps) in enumerate(files(sys.argv[1])[0].items()):
        X = []
        for p in ps:
            x = shot(p)
            if x is None or len(x) < 800: continue
            v = (np.abs(D.stft(np.pad(x, (0, SR // 2)))) @ B.T)[:D.LEN] ** .8
            X.append(v / v.sum())
        X = np.array(X); F = np.sqrt(X.reshape(len(X), -1)); k = dict(kick=4, snare=4, closed=3, open=2, crash=1, perc=3)[c]
        M = F[rng.choice(len(F), k, replace=False)]
        for _ in range(40):
            g = ((F[:, None] - M) ** 2).sum(2).argmin(1); M = np.array([F[g == j].mean(0) if (g == j).any() else M[j] for j in range(k)])
        for j in range(k):
            if (g == j).any(): W.append(X[g == j].mean(0)); C.append(ci)
        print(c, len(X), np.bincount(g))
    W = np.array(W, np.float32) + 1e-6; W /= W.sum((1, 2), keepdims=True)
    np.savez_compressed(root / 'engine/beatdecon/drums.npz', W=W, cls=np.array(C))
