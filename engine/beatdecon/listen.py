"""From stems to notes with the trained ears (ears.py) and the votes of YourMT3+ (ymt.py), and the drum stem in four."""
import json
from functools import lru_cache
import numpy as np
import torch
from scipy.signal import resample_poly
from . import ears, pace
from .audio import ENGINE, SR, Problem
from .notes import flux, track

FOLDER = ears.HERE / 'ears'
NAMES = ['kick', 'snare', 'closed', 'open', 'crash', 'perc']
GROUP = dict(kick='kick', snare='snare', closed='hats', open='hats', crash='percussion', perc='percussion')
NOTE = dict(kick=36, snare=38, closed=42, open=46, crash=49, perc=47)
NEED = dict(notes=.45, bass=.45, drums=(.6, .55, .5, .5, .3, .6))          # how sure the ear must be at sensitivity 0.5, set on test pieces


def card(need=1.0e9): return pace.device(need)


@lru_cache(None)
def ear(name, dev):
    f = FOLDER / f'{name}.npz'
    if not f.is_file(): raise Problem(f'The file {f} is missing.')
    d = np.load(f); m = ears.NoteEar(*(d[k].shape[0] for k in ('first.weight', 'down.weight'))) if name == 'notes' else dict(drums=ears.DrumEar, cut=ears.DrumCut)[name](); m.load_state_dict({k: torch.from_numpy(d[k].astype(np.float32) if d[k].dtype == np.float16 else d[k]) for k in d.files}); return m.eval().to(dev)


def _hear(name, x, rate, hop, long=12., edge=1.):
    """What the ear says at every moment: (heads, time, keys). In pieces that overlap, so that no note falls between two.
    Full precision: GTX 16 cards make NaN of half precision, and notes would vanish without a word."""
    dev = card(); m = ear(name, dev); n = len(x); L, E = int(long * rate) // hop * hop, int(edge * rate) // hop * hop; frames = n // hop + 1; out = None; y = np.pad(x, (E, E + L)); starts = list(range(0, max(1, n), L - 2 * E)); two = 2 if dev == 'cuda' else 1
    with torch.inference_mode():
        for i in range(0, len(starts), two):
            pace.breathe(dev); p = np.stack([y[a:a + L] for a in starts[i:i + two]]); top = np.abs(p).max(1, keepdims=True)
            o = torch.sigmoid(m(torch.from_numpy(p.astype(np.float32)).to(dev))).cpu().numpy() * (top > 1e-4)[:, None, None]
            if out is None: out = np.zeros((o.shape[1], frames, o.shape[3]), np.float32)
            for a, q in zip(starts[i:i + two], o): f = a // hop; e = E // hop; k = min((L - 2 * E) // hop, frames - f); out[:, f:f + k] = q[:, e:e + k]
    return out


def _tops(p, need):
    """Where the hills stand: (time in frames with a fraction, key, height)."""
    q = np.pad(p, ((2, 2), (0, 0))); c = q[2:-2]; top = (c >= need) & (c >= q[1:-3]) & (c > q[3:-1]) & (c >= q[:-4]) & (c > q[4:]); out = []
    for f, k in zip(*np.nonzero(top)):
        a, b, d = q[f + 1, k], q[f + 2, k], q[f + 3, k]; s = a - 2 * b + d; out.append((f + (float(np.clip(.5 * (a - d) / s, -.5, .5)) if s < -1e-6 else 0.), int(k), float(b)))
    return out


def tidy(ns, bpm, steady=1., drums=False):
    """Starts the way they stand in a DAW. A sound that swells is heard late, all its notes by the same bit: the whole part moves back onto the grid.
    Notes of a chord start together. What is less than 15 ms off the grid of 1/32 or triplets goes onto it; real swing and slides are left alone."""
    if not ns or steady < .6: return ns
    step = 15 / bpm; t = np.array([q['t'] for q in ns])
    if not drums and len(ns) > 7:
        z = np.exp(2j * np.pi * t / step); m = z.mean(); late = float(np.angle(m)) / 2 / np.pi * step
        if late < -.3 * step: late += step
        if abs(m) > .55 and .02 < late < min(.13, .75 * step): t = np.maximum(0, t - late)
    o = np.argsort(t, kind='stable'); i = 0
    while i < len(o) and not drums:
        j = i + 1
        while j < len(o) and t[o[j]] - t[o[j - 1]] < .028 and t[o[j]] - t[o[i]] < .06: j += 1
        g = o[i:j]; t[g] = np.median(t[g]); i = j
    a = np.round(t / (step / 2)) * step / 2; b = np.round(t / (step * 4 / 3 / 2)) * step * 4 / 3 / 2; near = np.where(np.abs(a - t) <= np.abs(b - t) + .004, a, b); t = np.where(np.abs(near - t) < .015, near, t)
    for q, v in zip(ns, t):
        move = float(v) - q['t']; q['t'] = float(v); q['end'] = max(q['end'] + (move if drums else min(0, move)), q['t'] + .04)
    ns.sort(key=lambda q: (q['t'], q['pitch'])); last = {}; out = []
    for q in ns:
        p = last.get(q['pitch'])
        if p and q['t'] - p['t'] < .03: p['end'] = max(p['end'], q['end']); continue                # two that met on one place are one
        if p and p['end'] > q['t']: p['end'] = q['t']
        out.append(q); last[q['pitch']] = q
    return out


def _level(x, t, far=.05):
    a = int(t * SR); s = x[max(0, a - 100):a + int(far * SR)]; return float(np.sqrt(np.mean(s ** 2))) if len(s) else 0.


def _need(base, sens): return float(np.clip(base + (.5 - sens) * .7, .08, .93))


KIT = {35: 36, 36: 36, 37: 38, 38: 38, 39: 38, 40: 38, 42: 42, 44: 42, 46: 46, 49: 49, 51: 49, 52: 49, 53: 49, 55: 49, 57: 49, 59: 49}        # General MIDI drums in our six; the rest is percussion


@lru_cache(None)
def _rules(): return json.loads((FOLDER / 'judge.json').read_text('utf8'))


def _once(N, gap=.03):
    """A hit written down as two drums of our six at once (snare 38 and 40, say) is one hit."""
    out = []
    for q in sorted(N):
        if not out or q[0] - out[-1][0] > gap: out.append(q)
    return out


def _same(a, b, tol=.05):
    """How far two ears agree, 0 to 1. a, b: [(start, pitch)]."""
    by = {}; n = 0
    for t, k in sorted(b): by.setdefault(k, []).append(t)
    for t, k in sorted(a):
        c = [v for v in by.get(k, ()) if abs(v - t) <= tol]
        if c: by[k].remove(min(c, key=lambda v: abs(v - t))); n += 1
    return (2 * n + 1) / (len(a) + len(b) + 2)


def _pairs(ears_): return [(a, b) for i, a in enumerate(ears_) for b in ears_[i + 1:]]


def accord(mine, theirs):
    """Who agrees with whom in one part. mine: our notes, theirs: {letter: [(start, end, pitch)]}."""
    E = dict(o=[(q['t'], q['pitch']) for q in mine], **{c: [(a, k) for a, _, k in N] for c, N in theirs.items()})
    return [_same(E[a], E[b]) for a, b in _pairs('o' + _rules()['ears'])], min(len(E['w']), 60) + min(len(E['o']), 60) + 1


def overall(parts):
    """The same over all parts of a song. parts: what `accord` said for each."""
    return [float(v) for v in np.average([a for a, _ in parts], axis=0, weights=[n for _, n in parts])] if parts else None


def _share(all_, rule, here, song):
    """How likely each candidate is a true note. 'mono' rules: a further vote never counts against a note, and an ear counts by how far it agrees with the others."""
    L = 'o' + rule['hears']; n = len(L); P = _pairs('o' + _rules()['ears']); own = [P.index(p) for p in _pairs(L)]; look = rule['looks_at']; at = [z for w, z in (('part', here), ('song', song)) if w in look]
    v = np.array([[c in p['by'] for c in L] for p in all_], float).reshape(-1, n); sure = np.array([[p['sure'] if 'o' in p['by'] else 0] for p in all_]).reshape(-1, 1); both = np.stack([v[:, L.index(a)] * v[:, L.index(b)] for a, b in _pairs(L)], 1); one = np.ones((len(v), 1))
    if 'mono' in look: X = [v - .5, sure] + [(v - .5) * [np.mean([z[P.index(p)] for p in _pairs(L) if c in p]) for c in L] for z in at] + [both] * ('pairs' in look)
    else:
        X = [v, sure, both, (v.sum(1, keepdims=True) >= 3) * 1., one]
        for z in at: z = 2 * np.array(z)[own] - 1; X += [c[:, None] * z for c in np.concatenate([v, sure], 1).T] + [one * z]
    return 1 / (1 + np.exp(-np.concatenate(X + [one] * ('mono' in look), 1) @ np.array(rule['weights'])))


def agree(part, mine, theirs, sens=.5, alone=None, song=None):
    """What several ears agree on. part: bass, other or a drum of NAMES. mine: what our own ear heard at sensitivity .5, alone: what it heard at `sens`.
    theirs: {letter: [(start, end, pitch)]}, YourMT3+ on the whole song (w) and on the stem (s), dettato on the stem (d), the sister of YourMT3+ on the whole song (m). song: how far the ears agree over all parts (`overall`).
    judge.json holds for every part either the weights of a judge that looks at who heard the note and how far the ears agree here and in the song,
    or a table of votes (O: our ear was sure, o: less sure). All learnt on songs that are in no test."""
    rule = _rules()['parts'][part]; all_ = []; by = {}; alone = mine if alone is None else alone; here = accord(mine, theirs)[0]
    for c, N in [('o', mine)] + [(c, [dict(t=a, end=b, pitch=k) for a, b, k in theirs[c]]) for c in rule['hears']]:
        for q in N:
            near = [p for p in by.get(q['pitch'], ()) if abs(p['t'] - q['t']) <= .05]; p = min(near, key=lambda p: abs(p['t'] - q['t'])) if near else None
            if p is None or c in p['by']: p = dict(q, by=''); all_.append(p); by.setdefault(q['pitch'], []).append(p)
            p['by'] += c
    out = []; word = lambda p: ''.join(sorted(p['by'].replace('o', 'O') if p.get('sure', 0) >= .6 else p['by']))
    if 'weights' in rule: P = [(float(v), v >= rule['need']) for v in _share(all_, rule, here, song or here)]
    else:
        own = [len(p['by']) > 1 for p in all_ if 'o' in p['by']]
        if own and np.mean(own) < rule['limit']: return [dict(q) for q in alone]
        P = [rule['votes'].get(word(p), (.5, 0)) for p in all_]
    low = rule.get('need', .5); base = rule.get('need', 0)
    for q, (share, yes) in zip(all_, P):
        q.pop('by')
        if yes and (sens >= .5 or share >= base + 1.8 * (.5 - sens) * (1 - base)) or not yes and sens > .5 and share >= 2 * low * (1 - sens): out.append(dict(q, sure=round(float(np.clip((share - .35) / .6, 0, 1)), 2)))
    if sens > .5: out += [dict(q, sure=min(q['sure'], .3)) for q in alone if not any(p['pitch'] == q['pitch'] and abs(p['t'] - q['t']) <= .05 for p in all_)]
    return sorted(out, key=lambda q: (q['t'], q['pitch']))


def notes_of_all(part, x, theirs, sens=.5, song=None, mine=None, **how):
    """Notes of a stem (mono) from all ears. part: bass or other. mine: our ear's notes at .5, if known."""
    out = agree(part, mine or notes(x, .5, **how), theirs, sens, None if sens == .5 else notes(x, sens, **how), song)
    for q, p in zip(out, out[1:] if part == 'bass' else ()):
        if q['t'] + .03 < p['t'] < q['end']: q['end'] = p['t']             # a bass plays one note at a time
    for q in out: q['end'] = max(q['end'], q['t'] + .05)
    return _loud(out, x)


def by_drum(hits, c): return _once([(a, a + .1, NOTE[c]) for a, d in hits if KIT.get(d, 47) == NOTE[c]])


def drums_of_all(x, four, theirs, sens=.5, song=None, mine=None):
    """Hits of the drum stem (mono) from all ears, by part. theirs: {letter: [(start, General MIDI drum)]}."""
    mine = mine or drums(x, four); alone = mine if sens == .5 else drums(x, four, sens); res = {g: [] for g in mine}; mono = {g: four[g].mean(1) for g in mine}
    for c in NAMES:
        g, k = GROUP[c], NOTE[c]; pick = lambda d: [q for q in d.get(g, ()) if q['pitch'] == k]; old = {q['t']: q['vel'] for q in pick(mine) + pick(alone)}
        N = agree(c, pick(mine), {w: by_drum(H, c) for w, H in theirs.items()}, sens, pick(alone), song)
        v = np.array([_level(mono[g], q['t'], .03) for q in N]) + 1e-9; top = np.percentile(v, 90) if N else 1
        for q, a in zip(N, v): q['vel'] = old.get(q['t'], int(np.clip(round(112 * (a / top) ** .6), 12, 127))); res[g].append(q)
    return {g: sorted(N, key=lambda q: q['t']) for g, N in res.items()}


def notes(x, sens=.5, single=False, low=21, high=108):
    """Notes of a stem (mono, 44.1 kHz) from our own ear. single: one voice, a new note ends the one before."""
    y = resample_poly(x, 1, 2).astype(np.float32); top = np.abs(y).max(initial=0)
    if top < 1e-4: return []
    o = _hear('notes', y / top * .7, ears.RATE, ears.HOP)
    need = _need(NEED['bass' if single else 'notes'], sens); S = o[1]; out = []; fps = ears.FPS; dur = len(x) / SR; found = [q for q in _tops(o[0], need) if low <= q[1] + ears.LOW <= high]
    if single:
        keep = []
        for q in sorted(found):                                       # two starts at once: the surer one
            if keep and q[0] - keep[-1][0] < .045 * fps:
                if q[2] > keep[-1][2]: keep[-1] = q
            else: keep.append(q)
        found = keep
    starts = {}
    for f, k, _ in found: starts.setdefault(k, []).append(f)
    when = sorted(f for f, _, _ in found)
    for f, k, p in sorted(found):
        i = int(round(f)); after = [g for g in (when if single else starts[k]) if g > f + 1]; stop = int(after[0]) if after else len(S); s = S[i:stop, k]; quiet = np.flatnonzero((s[3:-1] < .4) & (s[4:] < .4)) if len(s) > 5 else []; e = i + 3 + int(quiet[0]) if len(quiet) else stop
        t = f / fps; end = min(dur, max(e / fps, t + .05)); near = o[0][max(0, i - 2):i + 3]
        out.append(dict(t=float(t), end=float(end), pitch=k + ears.LOW, sure=round(float(np.clip(.2 + .8 * (p - need) / (1 - need), 0, 1)), 2)))
    return _loud(settle(out, x, low, high) if single else _join(out, x), x)


def settle(ns, x, low, high):
    """A second opinion for one voice. The ear says when a note starts, a pitch meter says where it settles and how long it holds:
    a note that clearly stands on another pitch is put right, one that still sounds is held on, a clear long sound without a note gets one."""
    if not ns or len(x) < SR // 2: return ns
    hz = lambda p: 440 * 2 ** ((p - 69) / 12); t, pit, c, r = track(x, max(24., hz(low - 1)), hz(high + 1)); fps = 100; top = np.percentile(r, 97); ok = (c > .88) & (r > .08 * top); ns = sorted(ns, key=lambda q: q['t'])
    more = []
    for q in ns:                                                       # an 808 struck again inside a note: the steady pitch jumps up and dives back
        a, b = int(q['t'] * fps), min(int(q['end'] * fps), len(t) - 12); j = a + 6
        while j < b - 6:
            v = pit[max(a, j - 9):j]; v = v[ok[max(a, j - 9):j]]; d = pit[j:j + 12]; d = d[(d > q['pitch'] - 1) & (d < q['pitch'] + 22)]
            if len(v) > 4 and np.ptp(v[-5:]) < .5 and len(d) > 7 and d[:5].max() - v[-1] > 3 and np.mean(np.diff(d[int(d.argmax()):]) < .4) > .8 and d.max() - d[-1] > 2 and j > a and r[j:j + 12].max() > 1.3 * r[max(a, j - 6):j].mean():
                j += int(np.argmax(np.diff(r[j:j + 14]) / (r[j:j + 13] + .1 * top))); end = q['end']; first = int(round(np.median(v))); z = dict(q, t=j / fps, sure=min(q['sure'], .7)); q['end'] = j / fps; q['pitch'] = first if low <= first <= high else q['pitch']; more.append(z); z['end'] = end; q = z; a = j; j += 12
            else: j += 1
    ns = sorted(ns + more, key=lambda q: q['t'])
    for q, nxt in zip(ns, ns[1:] + [None]):
        a, b = int(q['t'] * fps), min(int(q['end'] * fps), len(t) - 1); m = np.arange(a + max(5, (b - a) // 4), b); m = m[ok[m]]
        if len(m) > 7:
            p = float(np.median(pit[m])); d = p - q['pitch']
            if abs(d) >= .75 and np.mean(np.abs(pit[m] - p) < .5) > .8 and abs(p - round(p)) < .35 and min(abs(abs(d) - h) for h in (12, 19, 24)) > .6: q['pitch'] = int(round(p)); q['sure'] = min(q['sure'], .6)
        stop = int(nxt['t'] * fps) if nxt else len(t); e = b; gap = 0
        while e < stop - 1 and gap < 4: gap = 0 if ok[e] and abs(pit[e] - q['pitch']) < .7 else gap + 1; e += 1
        e -= gap + 8                                                    # the meter hears everything about 0.08 s late
        if e > b: q['end'] = float(e / fps)
    free = ok.copy()
    for q in ns: free[max(0, int((q['t'] - .03) * fps)):int((q['end'] + .03) * fps) + 1] = False
    edge = np.flatnonzero(np.diff(np.concatenate([[0], free.astype(int), [0]])))
    for a, b in zip(edge[::2], edge[1::2]):
        v = pit[a:b]; p = np.median(v) if b - a > 14 else 0
        if b - a > 14 and np.mean(np.abs(v - p) < .4) > .85 and low <= round(p) <= high and r[a:b].mean() > .2 * top: ns.append(dict(t=a / fps, end=b / fps, pitch=int(round(p)), sure=.3))
    return sorted(ns, key=lambda q: q['t'])


def _join(ns, x):
    """A held note that only wavers was not played again: to start anew it has to get louder at its own pitch."""
    N = 2048; w = np.hanning(N); y = np.pad(x, (N, 2 * N)); out = []; last = {}

    def energy(t, f):
        i = int(t * SR) + N; r = np.abs(np.fft.rfft(y[max(0, i):max(0, i) + N] * w, 2 * N)); j = np.round(f * np.arange(1, 7) * 2 * N / SR).astype(int); return sum(r[max(0, k - 2):k + 3].max() ** 2 for k in j if k < len(r) - 3) + 1e-9

    for q in ns:
        p = last.get(q['pitch'])
        if p and q['t'] - p['end'] < .03:
            f = 440 * 2 ** ((q['pitch'] - 69) / 12); rise = 10 * np.log10(energy(q['t'] + .015, f) / energy(q['t'] - .065, f))
            if rise < (-1. if q['sure'] > .8 else 1.5): p['end'] = q['end']; continue
        out.append(q); last[q['pitch']] = q
    return out


def _loud(ns, x):
    """How hard each note is played: the energy at its own pitch just after the start, against the others."""
    if not ns: return ns
    N = 4096; w = np.hanning(N); y = np.pad(x, (0, N)); f0 = 440 * 2 ** ((np.array([q['pitch'] for q in ns]) - 69) / 12); v = []
    for a in range(0, len(ns), 512):
        b = ns[a:a + 512]; P = np.abs(np.fft.rfft(np.stack([y[int(q['t'] * SR):int(q['t'] * SR) + N] for q in b]) * w, axis=1))
        for r, f in zip(P, f0[a:a + 512]): i = np.round(f * np.arange(1, 5) * N / SR).astype(int); v.append(np.sqrt(sum(r[max(0, j - 2):j + 3].max() ** 2 for j in i if j < len(r) - 3)))
    v = np.array(v) + 1e-9; top = np.percentile(v, 90); db = 20 * np.log10(v / top)
    for q, d in zip(ns, db): q['vel'] = int(np.clip(round(105 * 10 ** (d / 45)), 20, 127))
    return ns


def cut(stereo):
    """The drum stem in kick, snare, hats and percussion. Together they are exactly the stem."""
    dev = card(); m = ear('cut', dev); H, F = m.HOP, m.FFT; n = len(stereo); t = torch.from_numpy(stereo.T.copy()).float(); long = H * 1200; edge = H * 60; step = long - 2 * edge; out = np.zeros((4, n, 2), np.float32); t = torch.nn.functional.pad(t, (edge, edge + long)); top = float(t.abs().max()) + 1e-6; fade = torch.ones(long, device=dev); r = torch.linspace(0, 1, edge, device=dev); fade[:edge], fade[-edge:] = r, r.flip(0)
    with torch.inference_mode():
        for a in range(0, n + edge, step + edge):
            pace.breathe(dev); p = t[:, a:a + long]
            if p.shape[1] < long: p = torch.nn.functional.pad(p, (0, long - p.shape[1]))
            p = p.to(dev); S = m.spectrum(p / top)
            M = m(m.spectrum(p.mean(0, keepdim=True) / top))[0]
            y = torch.istft((M[:, None] * S[None]).flatten(0, 1).transpose(1, 2), F, H, window=m.win, length=long).view(4, 2, long) * top * fade; lo, hi = max(0, a - edge), min(n, a - edge + long)
            if hi > lo: out[:, lo:hi] += y[:, :, lo - a + edge:hi - a + edge].permute(0, 2, 1).cpu().numpy()
    out[3] = stereo - out[0] - out[1] - out[2]; return dict(zip(('kick', 'snare', 'hats', 'percussion'), out))


def drums(x, four, sens=.5):
    """Hits of the whole drum stem (mono), by part. four: the stems of cut(), they say how loud each hit is."""
    top = np.abs(x).max(initial=0); res = {g: [] for g in ('kick', 'snare', 'hats', 'percussion')}
    if top < 1e-4: return res
    o = _hear('drums', x / top * .7, SR, 441)[0]; get = lambda g: sens.get(g, .5) if isinstance(sens, dict) else sens; fl = flux(x); ff = SR / 128; out = []
    for k, c in enumerate(NAMES):
        need = _need(NEED['drums'][k], get(GROUP[c])); gap = .03 if c == 'closed' else .05; last = None
        for f, _, p in _tops(o[:, k:k + 1], need):
            t = f / 100; i = max(0, int((t - .015) * ff)); w = fl[i:int((t + .02) * ff) + 1]
            if len(w) > 2 and w.max() > 0: t = max(0., (i + int(w.argmax())) / ff + .003)                       # the sharpest moment near it
            if last and t - last['t'] < gap:
                if p > last['p']: last.update(t=t, p=p)
                continue
            last = dict(t=float(t), c=c, p=p, need=need); out.append(last)
    for g in res:
        y = four[g].mean(1); mine = sorted((q for q in out if GROUP[q['c']] == g), key=lambda q: q['t']); keep = []
        for q in mine:                                                 # closed or open, crash or percussion: one stroke is one of them
            if keep and q['t'] - keep[-1]['t'] < .03:
                if q['p'] - q['need'] > keep[-1]['p'] - keep[-1]['need']: keep[-1] = q
            else: keep.append(q)
        v = np.array([_level(y, q['t'], .03) for q in keep]) + 1e-9; loud = {c: np.percentile(v[[q['c'] == c for q in keep]], 90) for c in {q['c'] for q in keep}}
        for q, a in zip(keep, v): res[g].append(dict(t=q['t'], end=q['t'] + .1, pitch=NOTE[q['c']], vel=int(np.clip(round(112 * (a / loud[q['c']]) ** .6), 12, 127)), sure=round(float(np.clip(.2 + .8 * (q["p"] - q["need"]) / (1 - q["need"]), 0, 1)), 2)))
    return res


def rest():
    """Gives the graphics card back."""
    ear.cache_clear(); torch.cuda.is_available() and torch.cuda.empty_cache()
