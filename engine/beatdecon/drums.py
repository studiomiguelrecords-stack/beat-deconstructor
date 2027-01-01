"""Drum stem to hits and to kick, snare, hats and percussion stems.
The song is explained as a sum of short drum sounds (NMFD). It starts from average real drums in drums.npz and adapts to the drums of this song."""
from pathlib import Path
import numpy as np
from .audio import SR
from .notes import flux

HOP, N, BANDS, LEN, EARLY = 441, 2048, 72, 14, 20            # 10 ms steps, 140 ms per drum
CLASSES = ['kick', 'snare', 'closed', 'open', 'crash', 'perc']
GROUP = dict(kick='kick', snare='snare', closed='hats', open='hats', crash='percussion', perc='percussion')
NOTE = dict(kick=36, snare=38, closed=42, open=46, crash=49, perc=47)
APART = dict(kick=.06, snare=.05, closed=.035, open=.07, crash=.3, perc=.06)


def bank():
    """Triangular bands, narrow at the bottom where the kick lives."""
    edge = 700 * (10 ** (np.linspace(np.log10(1 + 30 / 700), np.log10(1 + 17000 / 700), BANDS + 2)) - 1)
    edge = np.maximum.accumulate(np.maximum(edge, (np.arange(BANDS + 2) + 1) * SR / N))
    f = np.fft.rfftfreq(N, 1 / SR); lo, c, hi = edge[:-2, None], edge[1:-1, None], edge[2:, None]
    return np.maximum(0, np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c))).astype(np.float32)


def stft(x):
    v = np.lib.stride_tricks.sliding_window_view(np.pad(x, (N // 2, N)), N)[::HOP][:len(x) // HOP + 1]
    w = np.sqrt(np.hanning(N + 1)[:N]).astype(np.float32); out = np.empty((len(v), N // 2 + 1), np.complex64)
    for a in range(0, len(v), 2048): out[a:a + 2048] = np.fft.rfft(v[a:a + 2048] * w, axis=1)
    return out


def istft(S, n):
    w = np.sqrt(np.hanning(N + 1)[:N]).astype(np.float32); y = np.zeros(n + 3 * N, np.float32); k = np.zeros(n + 3 * N, np.float32)
    f = np.fft.irfft(S, N, axis=1).astype(np.float32) * w; w2 = w * w
    for i in range(len(S)): y[i * HOP:i * HOP + N] += f[i]; k[i * HOP:i * HOP + N] += w2
    return (y / np.maximum(k, 1e-3))[N // 2:N // 2 + n]


def templates():
    z = np.load(Path(__file__).with_name('drums.npz'))
    return z['W'], [CLASSES[i] for i in z['cls']]              # (parts, LEN, BANDS)


def _conv(W, H):
    out = np.zeros((H.shape[1], W.shape[2]), np.float32)
    for k in range(W.shape[1]): out[k:] += H[:, :H.shape[1] - k].T @ W[:, k]
    return out


def explain(V, W0, turns=50, learn=.7):
    """V (frames, bands) as the drums W played at H. KL distance, multiplicative steps."""
    W = W0.copy(); R, L, _ = W.shape; n = len(V)
    H = np.full((R, n), V.mean() / R + 1e-6, np.float32)
    for it in range(turns):
        Q = V / (_conv(W, H) + 1e-6)
        up = np.zeros_like(H)
        for k in range(L): up[:, :n - k] += (Q[k:] @ W[:, k].T).T
        H *= up / (W.sum((1, 2))[:, None] + 1e-3)
        if it >= 12 and it % 2 == 0:
            Q = V / (_conv(W, H) + 1e-6); hs = H.sum(1)[:, None] + 1e-6
            new = np.stack([W[:, k] * (H[:, :n - k] @ Q[k:]) / hs for k in range(L)], 1)
            new /= new.sum((1, 2), keepdims=True) + 1e-9
            W = (1 - learn) * W0 + learn * new                    # never forgets what a kick is
    return W, H


def analyse(stereo):
    x = stereo.mean(1) if stereo.ndim > 1 else stereo
    S = stft(np.pad(x, (EARLY * HOP, 0))); B = bank(); V = (np.abs(S) @ B.T) ** .8
    V = (V / (np.percentile(V.sum(1), 99) + 1e-9)).astype(np.float32)
    W0, cls = templates(); W, H = explain(V, W0)
    return x, V, W, H, cls, B


def hits(an, sens=.5, bpm=None, raw=False):
    """With the song's tempo the hits are also judged (judge.py). raw: everything that could be a hit, for the judge."""
    from . import judge
    if bpm and not raw and judge.ready('drums'): return judge.settle_drums(hits(an, .8, raw=True), an, bpm, sens)
    x, V, W, H, cls, _ = an; fps = SR / HOP; f = flux(x); ff = SR / 128; dur = len(x) / SR
    of = {c: [i for i in range(len(cls)) if cls[i] == c] for c in CLASSES}
    act = {c: np.convolve(H[of[c]].sum(0), [.25, 1, .25], 'same') for c in CLASSES}
    ref = max(np.percentile(a, 99.7) for a in act.values()); peaks = {}
    for c, a in act.items():
        if np.percentile(a, 99.7) < .06 * ref: continue            # this drum is not in the song
        base = np.array([np.percentile(a[max(0, i - 25):i + 26], 35) for i in range(0, len(a), 10)]).repeat(10)[:len(a)]
        i = np.flatnonzero((a[1:-1] >= a[:-2]) & (a[1:-1] > a[2:])) + 1
        peaks[c] = [(j, float(a[j]), float(a[j] - base[j])) for j in i if a[j] - base[j] > .05 * a.max()]
    loud = {c: np.percentile([v for _, _, v in p], 97 if c in ('kick', 'snare') else 90) if p else 1 for c, p in peaks.items()}
    strong = {c: np.array([j for j, _, v in p if v > .45 * loud[c]]) for c, p in peaks.items()}
    notes = []; whole = _conv(W, H)
    for c, p in peaks.items():
        others = np.concatenate([strong[d] for d in strong if d != c] + [np.array([-999])])
        alone = [v for j, _, v in p if np.abs(others - j).min() > 4 and v > .15 * loud[c]]
        top = np.percentile(alone, 85) if len(alone) >= 6 and GROUP[c] == 'hats' else loud[c]   # how loud this drum is when nothing hides it
        top = min(top, loud[c]); need = top * (.1 if raw else .45 - .36 * sens); gap = int(APART[c] * fps); mine = []
        part = _conv(W[of[c]], H[of[c]]) if c not in ('kick', 'snare') else None
        own = (W[of[c]].sum(1) * H[of[c]].sum(1)[:, None]).sum(0); own /= own.sum() + 1e-9
        for j, a, v in p:
            if v < need: continue
            sure = np.clip((v / need - 1) / 1.2 + .15, 0, 1)
            if not raw and np.abs(others - j).min() <= 3:                      # together with another drum: a weak one is only its echo in this sound
                if v < (.62 - .3 * sens) * top: continue
                if part is not None and ((part[j:j + 8] / (whole[j:j + 8] + 1e-6)) @ own).mean() < .46 - .2 * sens: sure = min(sure, .3)
                if v > 1.7 * top: sure = min(sure, .3)
            if not raw and c in ('perc', 'crash') and part[j:j + 8].sum() < (.33 if c == 'perc' else .25) * V[j:j + 8].sum(): continue
            if mine and j - mine[-1][0] <= gap:
                if a > mine[-1][1]: mine.pop()
                else: continue
            mine.append((j, a, v, sure))
        weak = [m for m in mine if m[2] < .6 * loud[c]]
        other = 'closed' if c == 'snare' and len(weak) > 2 * (len(mine) - len(weak)) and len(weak) > 8 else c    # many weak snares are hats
        for j, a, v, sure in mine:
            name = other if v < .6 * loud[c] else c
            t = (j - EARLY) / fps; k = max(0, int((t - .025) * ff)); w = f[k:max(k, int((t + .03) * ff) + 1)]
            if len(w) > 2: t = (k + int(w.argmax())) / ff + .003
            t = max(0., t) if t > .02 or w.argmax() > 2 else 0.
            if t < dur: notes.append(dict(t=float(t), end=float(min(dur, t + .1)), pitch=NOTE[name], c=name, a=a, vel=int(np.clip(round(120 * (v / top) ** .55), 15, 127)), sure=round(float(sure), 2), v=v / top, j=int(j)))
    return _tidy(notes, raw)


def _tidy(notes, raw=False):
    """One stroke is not two drums of the same family: closed or open, crash or open."""
    notes.sort(key=lambda q: q['t']); out = []
    family = dict(closed=1, open=1, crash=1, perc=2, snare=3, kick=4)
    for q in notes:
        twin = next((p for p in out[-6:] if abs(p['t'] - q['t']) < .03 and family[p['c']] == family[q['c']]), None)
        if twin is None: out.append(q)
        elif q['a'] > twin['a']: out[out.index(twin)] = q
    return out if raw else clean(out)


def clean(notes):
    for q in notes:
        for k in ('a', 'v', 'j'): q.pop(k, None)
    return notes


def stems(an, stereo):
    """The drum stem in four, which add up to it exactly."""
    x, V, W, H, cls, B = an; groups = ['kick', 'snare', 'hats', 'percussion']
    parts = [sum((_conv(W[i:i + 1], H[i:i + 1]) for i in range(len(cls)) if GROUP[cls[i]] == g), 0 * V) ** 2 for g in groups]
    total = sum(parts) + 1e-12; spread = B / (B.sum(0) + 1e-9)
    edge = B.sum(0) < 1e-6; f = np.fft.rfftfreq(N, 1 / SR); out = {}
    S = [stft(np.pad(stereo[:, c], (EARLY * HOP, 0))) for c in range(2)]
    for g, p in zip(groups, parts):
        m = (p / total) @ spread
        m[:, edge & (f < 100)] = 1. if g == 'kick' else 0.
        m[:, edge & (f > 10000)] = 1. if g == 'hats' else 0.
        out[g] = np.stack([istft(s * m, len(stereo) + EARLY * HOP)[EARLY * HOP:] for s in S], 1)
    out['percussion'] = stereo - out['kick'] - out['snare'] - out['hats']
    return out
