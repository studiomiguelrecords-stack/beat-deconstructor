"""The note judge. A beat is made of loops, so every round of a loop is another recording of the same notes.
Each found note is judged by its own sound, by the overtones of its neighbours and by what the other rounds play at that place.
The weights in judge.npz were learned by tools/make_judge.py from beats made with real instruments whose notes are known."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from .audio import SR

FILE = Path(__file__).with_name('judge.npz'); HALF = SR // 2


@lru_cache(1)
def _weights(): return dict(np.load(FILE)) if FILE.is_file() else {}


def ready(name): return f'{name}_m' in _weights()


def score(name, F):
    """How likely each row is a real note, 0..1. A few small nets vote."""
    w = _weights(); x = (F - w[f'{name}_m']) / w[f'{name}_s']; x = np.clip(x, -5, 5)
    h = np.einsum('nf,kfh->knh', x, w[f'{name}_a']) + w[f'{name}_b'][:, None]; h = np.maximum(h, 0)
    h = np.maximum(np.einsum('knh,khj->knj', h, w[f'{name}_c']) + w[f'{name}_d'][:, None], 0)
    e, f = w[f'{name}_e'], w[f'{name}_f']; z = np.einsum('knh,kh->kn', h, e) + f[:, None] if e.ndim == 2 else np.einsum('knh,kho->kno', h, e) + f[:, None]
    return (1 / (1 + np.exp(-z))).mean(0)


def bars_alike(x, bpm):
    """(bars, bars): how much two bars sound the same, 0..1."""
    bar = 240 / bpm; n = max(1, int(np.ceil(len(x) / SR / bar - .05))); y = resample_poly(x, 1, 4); sr = SR / 4; N = 2048; f = []
    edge = np.unique(np.round(np.geomspace(60, 4500, 49) * N / sr).astype(int))
    for b in range(n):
        row = []
        for k in range(16):
            a = int((b + k / 16) * bar * sr); s = y[a:a + N]; s = np.pad(s, (0, N - len(s)))
            p = np.abs(np.fft.rfft(s * np.hanning(N))); c = np.concatenate([[0], np.cumsum(p)]); row.append(np.sqrt(c[edge[1:]] - c[edge[:-1]]))
        f.append(np.concatenate(row))
    f = np.array(f); f = f - f.mean(0) * .5; q = np.linalg.norm(f, axis=1, keepdims=True); f = f / (q + 1e-6 * q.max() + 1e-12)
    return np.clip(f @ f.T, 0, 1)


def agree(t, pitch, weight, x, bpm, near=.045):
    """For each note: what the bars that sound the same say about it."""
    bar = 240 / bpm; S = bars_alike(x, bpm); n = len(S); t, pitch, weight = map(np.asarray, (t, pitch, weight)); b = np.minimum((t + near) // bar, n - 1).astype(int); ph = t - b * bar
    hit = np.zeros((len(t), n))
    by = {p: np.flatnonzero(pitch == p) for p in set(pitch.tolist())}
    for p, i in by.items():
        d = np.abs(ph[i][:, None] - ph[i][None]) < near; w = np.where(d, weight[i][None], 0)
        for c in range(n): m = b[i] == c; hit[i, c] = w[:, m].max(1) if m.any() else 0
    me = np.eye(n, dtype=bool)[b]; W = np.where(me, 0, np.maximum(0, S[b] - .45) ** 2); tot = W.sum(1)
    best = np.where(me, -1, S[b]); k = best.argmax(1); r = np.arange(len(t)); far = np.abs(np.arange(n)[None] - b[:, None]); out = [np.where(tot > 0, (W * hit).sum(1) / (tot + 1e-9), .5), np.minimum(tot, 3), best[r, k].clip(0), np.where(best[r, k] > 0, hit[r, k], .5)]
    for lag in (1, 2, 4): m = (far % lag == 0) & ~me; out.append(np.where(m.any(1), (m * hit).sum(1) / (m.sum(1) + 1e-9), .5))
    return np.stack(out, 1)


def features(notes, x, bpm):
    """Notes from notes.candidates: one row of facts per note."""
    y = resample_poly(x, 1, 2).astype(np.float32); y = y / (np.percentile(np.abs(y), 99.9) + 1e-9); mags = []; hop = 256
    for N in (2048, 8192):
        v = np.lib.stride_tricks.sliding_window_view(np.pad(y, (N // 2, N)), N)[::hop]; w = np.hanning(N).astype(np.float32); M = np.empty((len(v), N // 2 + 1), np.float32)
        for a in range(0, len(v), 1024): M[a:a + 1024] = np.abs(np.fft.rfft(v[a:a + 1024] * w, axis=1)) / N * 4
        mags.append(M)
    t = np.array([q['t'] for q in notes]); end = np.array([q['end'] for q in notes]); p = np.array([q['pitch'] for q in notes]); am = np.array([q['amp'] for q in notes]); on = np.array([q['on'] for q in notes])

    def at(when, pit, h, long):
        M = mags[long]; N = 8192 if long else 2048; i = np.clip((when * HALF / hop).round().astype(int), 0, len(M) - 1); f = 440 * 2 ** ((pit - 69) / 12) * h * N / HALF
        k = np.clip(f.round().astype(int), 1, M.shape[1] - 2); return 20 * np.log10(np.maximum(np.maximum(M[i, k - 1], M[i, k]), M[i, k + 1]) + 1e-5)
    seen = np.array([q['seen'] for q in notes]); F = [am, on, seen[:, 0], (seen > 0).sum(1), seen.mean(1), seen.min(1), np.minimum(end - t, 2), np.log(end - t + .02)]
    a = [at(t + .055, p, h, 0) for h in (1, 2, 3, 4, 5)]; b = [at(np.maximum(0, t - .055), p, h, 0) for h in (1, 2, 3, 4, 5)]
    F += [a[0], a[1] - a[0], a[2] - a[0], a[3] - a[0]] + [u - v for u, v in zip(a, b)]
    mid = np.minimum(t + .11, (t + end) / 2); c = at(mid, p, 1, 1)
    F += [c, c - np.maximum(at(mid, p - 1, 1, 1), at(mid, p + 1, 1, 1)), at(mid, p, .5, 1) - c, at(mid, p, 1 / 3, 1) - c, at(mid, p, 1.5, 1) - c, at(mid, p, 2, 1) - c, at(mid, p, 3, 1) - c]
    F += [at(np.minimum(t + .25, end), p, 1, 0) - a[0]]
    lower = []                                                                  # the strongest note below whose overtone this could be
    for d in (12, 19, 24, 28, 31): lower.append([max((am[j] + on[j] for j in np.flatnonzero((p == p[i] - d) & (t < t[i] + .05) & (end > t[i] + .05))), default=0) for i in range(len(t))])
    F += [np.array(v) for v in lower] + [np.max(lower, 0) - am - on]
    last = {}; gap = np.full(len(t), 2.); cut = np.zeros(len(t))
    for i in np.argsort(t, kind='stable'):
        j = last.get(p[i])
        if j is not None: gap[i] = min(2, max(-.1, t[i] - end[j])); cut[i] = am[j]
        last[p[i]] = i
    F += [gap, cut]
    together = np.abs(t[:, None] - t[None]) < .035; F += [np.minimum(together.sum(1), 8), np.where(together, on[None], 0).sum(1) - on, np.where(together, a[0][None], -99).max(1) - a[0]]
    g = 60 / bpm / 4; o = np.abs((t / g + .5) % 1 - .5) * g; F += [np.minimum(o, .06)]
    A = agree(t, p, np.minimum(1, on * .8 + am * .6), x, bpm); return np.column_stack(F + [A]).astype(np.float32)


FAMILY = dict(kick=0, snare=1, closed=2, open=2, crash=3, perc=3)


def drum_features(h, an, bpm):
    """Hits from drums.hits(raw=True): one row of facts per hit."""
    x, V, W, H, cls, _ = an; n = len(h); t = np.array([q['t'] for q in h]); fam = np.array([FAMILY[q['c']] for q in h]); v = np.array([q['v'] for q in h]); j = np.array([q['j'] for q in h])
    act = np.stack([sum((H[i] for i in range(len(cls)) if FAMILY[cls[i]] == f and (f != 2 or cls[i] == c)), 0 * H[0]) for f, c in ((0, ''), (1, ''), (2, 'closed'), (2, 'open'), (3, ''))], 1); act = act / (np.percentile(act, 99.5, 0) + .02 * act.max() + 1e-9)
    wide = np.pad(act, ((4, 4), (0, 0))); F = [(fam == f).astype(float) for f in range(4)] + [np.array([q['c'] == 'open' for q in h], float), np.minimum(v, 3)]
    F += list(np.max([wide[4 + j + d] for d in (-1, 0, 1)], 0).clip(0, 3).T)
    B = np.stack([V[:, a:b].sum(1) for a, b in ((0, 8), (8, 24), (24, 44), (44, 60), (60, 72))], 1); B = np.pad(B, ((8, 24), (0, 0)), 'edge'); top = np.percentile(B, 99, 0) + .02 * B.max() + 1e-6
    now = np.max([B[8 + j + d] for d in (0, 1, 2)], 0); old = np.mean([B[8 + j - d] for d in (3, 4, 5)], 0)
    F += list((now / top).clip(0, 2).T) + list(np.log((now + .02 * top) / (old + .02 * top)).T)
    for d in (6, 12, 20): F += list(np.log((B[8 + j + d] + .02 * top) / (now + .02 * top)).T[2:])
    gap = np.full(n, 1.); rel = np.ones(n); same = np.zeros(n); alone = np.zeros(n)
    for f in range(4):
        i = np.flatnonzero(fam == f)
        if len(i) < 2: continue
        ti, vi = t[i], v[i]; D = ti[:, None] - ti[None]; main = vi > .35
        for a, k in enumerate(i):
            b = [c for c in range(a) if .02 < D[a, c] < .4 and vi[c] > .8 * vi[a]]
            if not b: continue
            c = b[-1]; lag = D[a, c]; gap[k] = min(1, lag); rel[k] = vi[a] / vi[c]
            first = main & (ti + lag < ti[-1] + .1); hit = (np.abs(D.T - lag) < .009)                # does every stroke have this one behind it, at the same distance?
            same[k] = (hit.any(1) & first).sum() / max(1, first.sum()); alone[k] = (first & (np.array([(D[:, c2] > .02).any() and D[:, c2][D[:, c2] > .02].min() for c2 in range(len(i))]) > lag + .02)).sum() / max(1, first.sum())
    F += [gap, rel, same, alone]; g = 60 / bpm / 4; F += [np.minimum(np.abs((t / g + .5) % 1 - .5) * g, .06), np.minimum(np.abs((gap / g + .5) % 1 - .5) * g, .06), gap / g]
    with_ = np.abs(t[:, None] - t[None]) < .035; F += [np.where(with_ & (fam[None] == f), v[None], 0).max(1) * (fam != f) for f in range(3)]
    for f in range(3):                                                                            # a sound that is always inside another drum belongs to that drum
        i = np.flatnonzero((fam == f) & (v > .35)); share = np.zeros(n)
        for e in range(4):
            k = np.flatnonzero(fam == e)
            if e != f and len(i) and len(k): share[k] = (np.abs(t[i][:, None] - t[k][None]) < .035).any(1).mean()
        F.append(np.where((with_ & (fam[None] == f)).any(1), share, 0))
    return np.column_stack(F + [agree(t, fam, np.minimum(1, v), x, bpm, .03)]).astype(np.float32)


KINDS = ['kick', 'snare', 'closed', 'open', 'crash', 'perc']
PIECES = [(-4, -1), (0, 1), (1, 2), (2, 3), (3, 5), (5, 8), (8, 13), (13, 20)]          # of 10 ms, around the stroke


def strokes(h, an, bpm):
    """(times, one row per stroke, the best found hit per stroke and kind). A row: how the stroke sounds, how the same place sounds
    on average in the bars that are alike, and the facts of the hits found there."""
    x, V = an[0], an[1]; facts = drum_features(h, an, bpm); order = sorted(range(len(h)), key=lambda i: -h[i]['v']); at = []
    for i in order:
        if all(abs(h[i]['t'] - h[k]['t']) > .022 for k in at): at.append(i)
    at.sort(key=lambda i: h[i]['t']); t = np.array([h[i]['t'] for i in at]); n = len(t); near = [[i for i in range(len(h)) if abs(h[i]['t'] - q) <= .022] for q in t]
    from .drums import EARLY
    L = np.log1p(40 * V); L = L / (np.percentile(L, 99.5, 0) * .5 + .5 * np.percentile(L, 99.5)); j = np.round(t * 100).astype(int) + EARLY; P = np.pad(L, ((8, 32), (0, 0)))
    own = np.stack([np.mean([P[8 + j + d] for d in range(a, b)], 0) for a, b in PIECES], 1).reshape(n, -1)
    bar = 240 / bpm; S = bars_alike(x, bpm); m = len(S); b = np.minimum((t + .03) // bar, m - 1).astype(int); mean = np.zeros_like(own); got = np.zeros(n)
    for c in range(m):
        w = np.where(b == c, 0, np.maximum(0, S[b, c] - .45) ** 2); k = np.round((t + (c - b) * bar) * 100).astype(int) + EARLY; ok = (w > 0) & (k + 20 < len(L)); k = np.where(ok, k, 0); w = w * ok
        if ok.any(): mean += w[:, None] * np.stack([np.mean([P[8 + k + d] for d in range(u, v)], 0) for u, v in PIECES], 1).reshape(n, -1); got += w
    mean = np.where(got[:, None] > 1e-3, mean / (got[:, None] + 1e-9), own)
    F = np.zeros((n, 4, facts.shape[1]), np.float32); hit = [{} for _ in t]
    for r, ks in enumerate(near):
        for i in sorted(ks, key=lambda i: h[i]['v']): F[r, FAMILY[h[i]['c']]] = facts[i]; hit[r][FAMILY[h[i]['c']]] = h[i]
    return t, np.concatenate([own, mean, F.reshape(n, -1), np.minimum(got, 2)[:, None]], 1).astype(np.float32), hit


def _same_name(X, S, near=.03):
    """A beat plays the same few samples again and again: strokes that sound the same are the same drum, so they decide together."""
    Q = X[:, :len(PIECES) * 72]; Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9); w = np.clip((Q @ Q.T - 1 + near) / near, 0, 1) ** 2 + np.eye(len(Q)) * 1e-6; return w @ S / w.sum(1, keepdims=True)


def settle_drums(h, an, bpm, sens=.5):
    from .drums import NOTE, EARLY
    if not h: return h
    t, X, hit = strokes(h, an, bpm); S = _same_name(X, score('drums', X)); need = .78 - .56 * sens; out = []; V = an[1]; dur = len(an[0]) / SR
    S[:, 2], S[:, 3] = (np.where(a >= b, np.maximum(a, 1 - (1 - a) * (1 - b)), 0) for a, b in ((S[:, 2], S[:, 3]), (S[:, 3], S[:, 2] + 1e-9)))      # one hat at a time, as sure as both together
    bands = dict(kick=(0, 14), snare=(16, 56), closed=(48, 72), open=(48, 72), crash=(40, 72), perc=(10, 56)); j = np.round(t * 100).astype(int) + EARLY
    for k, c in enumerate(KINDS):
        i = np.flatnonzero(S[:, k] >= need)
        if not len(i): continue
        lo, hi = bands[c]; e = np.array([V[q:q + 4, lo:hi].sum(1).max(initial=0) for q in j[i]]); e = e / (np.percentile(e, 90) + 1e-9)
        for r, v in zip(i, e): out.append(dict(t=float(t[r]), end=float(min(dur, t[r] + .1)), pitch=NOTE[c], c=c, vel=int(np.clip(round(112 * v ** .8), 15, 127)), sure=round(float(np.clip((S[r, k] - .15) / .8, 0, 1)), 2)))
    return sorted(out, key=lambda q: (q['t'], q['pitch']))


def settle(notes, x, bpm, sens=.5):
    """Keeps what the judge believes. A note that was cut in two by mistake becomes one again."""
    if not notes: return notes
    s = score('notes', features(notes, x, bpm)); need = .78 - .56 * sens; out, last = [], {}
    for q, v in zip(notes, s):
        p = last.get(q['pitch'])
        if v < need:
            if p and q['t'] - p['end'] < .1 and q['amp'] > .3: p['end'] = max(p['end'], q['end'])
            continue
        if p and p['end'] > q['t']: p['end'] = max(p['t'] + .03, q['t'])
        q['sure'] = round(float(np.clip((v - .15) / .8, 0, 1)), 2); last[q['pitch']] = q; out.append(q)
    from .notes import loudness_of
    return loudness_of(out, x)
