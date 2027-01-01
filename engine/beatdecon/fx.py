"""Sounds that are not notes: sirens, risers, hits, shouts. They become samples, and what was written for them as notes leaves the MIDI."""
import numpy as np
from scipy.ndimage import binary_closing, median_filter, uniform_filter1d
from .audio import SR
from .notes import track

N, HOP, STEP = 4096, 882, .02                       # 50 pictures a second


def _picture(x):
    y = np.pad(x, (N // 2, N)); f = np.lib.stride_tricks.sliding_window_view(y, N)[::HOP][:len(x) // HOP + 1]
    return np.concatenate([np.abs(np.fft.rfft(f[a:a + 512] * np.hanning(N).astype(np.float32), axis=1)).astype(np.float32) for a in range(0, len(f), 512)])


def _glide(x, n):
    """Semitones a second where one clear pitch is sliding, else 0."""
    t, p, c, r = track(x, 90, 2500); p = median_filter(p, 9); k = 8; v = np.zeros(len(p)); v[k:-k] = (p[2 * k:] - p[:-2 * k]) / (t[2 * k] - t[0]); jump = np.zeros(len(p), bool); jump[1:] = np.abs(np.diff(p)) > 1.2
    ok = (uniform_filter1d(c, 9) > .75) & (uniform_filter1d(jump.astype(float), 2 * k + 1) < .01); v = np.where(ok, v, 0); return v[np.minimum(np.arange(n) * 2, len(v) - 1)]


def _runs(m):
    d = np.flatnonzero(np.diff(np.concatenate([[0], m.astype(int), [0]]))); return list(zip(d[::2], d[1::2]))


def find(part, x, notes, song_level):
    """[dict(t, end, kind, slides)] in a stem (mono)."""
    lev = np.sqrt(np.maximum(0, uniform_filter1d(x.astype(np.float64) ** 2, HOP)))[::HOP]; n = len(lev)
    if n < 20 or lev.max() < 1e-4: return []
    db = 20 * np.log10(lev + 1e-7); loud = db > max(np.percentile(db, 97) - 26, 20 * np.log10(song_level + 1e-7) - 32); out = []
    if part == 'vocals':                                       # shouts and tags: short and alone
        on = binary_closing(loud, np.ones(13)); runs = _runs(on)
        for i, (a, b) in enumerate(runs):
            before = a - (runs[i - 1][1] if i else -99); after = (runs[i + 1][0] if i + 1 < len(runs) else n + 99) - b
            if .14 < (b - a) * STEP < 2.6 and min(before, after) * STEP > .3: out.append(dict(t=a * STEP, end=b * STEP, kind='Voice', slides=False))
        return out
    P = _picture(x)[:n]; P = np.pad(P, ((0, n - len(P)), (0, 0))); g = _glide(x, n)
    slide = loud & binary_closing(np.abs(g) > 3.5, np.ones(15)) 
    floor = uniform_filter1d(np.median(P[:, 190:900].reshape(n, -1, 71), axis=2), 5, axis=0).min(1); usual = np.percentile(floor, 30); hiss = floor * np.sqrt(1700) * 2 / N          # between the overtones there is only noise
    noise = loud & (floor > 5 * usual + 1e-4) & (hiss > .07 * np.percentile(lev, 97))
    for a, b in _runs(binary_closing(slide, np.ones(11))):
        v = g[a:b]; way = np.abs(np.sum(v) * STEP); total = np.sum(np.abs(v)) * STEP
        if (b - a) * STEP < .35 or total < 4 or np.mean(np.abs(v) > 3.5) < .6: continue
        out.append(dict(t=a * STEP, end=b * STEP, kind='Siren' if way < .6 * total else 'Riser' if np.sum(v) > 0 else 'Drop', slides=True))
    for a, b in _runs(binary_closing(noise, np.ones(11))):
        if (b - a) * STEP < .35 or any(q['t'] < b * STEP and a * STEP < q['end'] for q in out): continue
        while a > 0 and floor[a - 1] > 1.5 * usual + 2e-5: a -= 1              # a riser begins far below the music
        half = (a + b) // 2; out.append(dict(t=a * STEP, end=b * STEP, kind='Riser' if (b - a) * STEP > .8 and floor[half:b].mean() > 1.6 * floor[a:half].mean() else 'Effect', slides=False))
    for q in out:                                              # let it ring out
        e = int(q['end'] / STEP); top = db[int(q['t'] / STEP):e + 1].max()
        while e < n - 1 and db[e] > top - 34 and e * STEP < q['end'] + .8 and not any(z['t'] - .05 < e * STEP < z['t'] + .05 for z in notes if z['t'] > q['end']): e += 1
        q['ring'] = e * STEP
    return sorted(out, key=lambda q: q['t'])


def _print(x):
    """A small picture of a sound, to tell the same one again."""
    P = _picture(x[:int(3 * SR)]); e = np.geomspace(4, 1800, 33).astype(int); B = np.log(np.stack([P[:, a:b + 1].mean(1) for a, b in zip(e, e[1:])], 1) + 1e-3); return B - B.mean()


def _same(a, b):
    n = min(len(a), len(b))
    if n < 6 or abs(len(a) - len(b)) > .35 * max(len(a), len(b)) + 5: return False
    best = 0
    for s in range(-4, 5):
        p, q = a[max(0, s):], b[max(0, -s):]; k = min(len(p), len(q)); p, q = p[:k], q[:k]; best = max(best, float((p * q).sum() / (np.linalg.norm(p) * np.linalg.norm(q) + 1e-9)))
    return best > .86


def without(notes, spans):
    return [z for z in notes if not any(min(z['end'], b) - max(z['t'], a) > .6 * (z['end'] - z['t']) for a, b in spans)]


def samples(stems, notes, most=12):
    """stems: {part: stereo}. ([sample: kind, part, t, seconds, times, sound], {part: notes without those of the sliding sounds}, {part: [(from, to) of those]})"""
    whole = sum(stems.values()); level = float(np.sqrt(np.mean(whole ** 2))) + 1e-9; got = []; left = dict(notes); spans = {}
    for p in ('other', 'guitar', 'piano', 'vocals'):
        if p not in stems: continue
        x = stems[p].mean(1); ev = find(p, x, notes.get(p, []), level)
        for q in ev:
            a, b = max(0, int((q['t'] - .01) * SR)), int(q.get('ring', q['end'] + .06) * SR); s = stems[p][a:b].copy(); rest = whole[a:b] - s; clean = float(np.sqrt(np.mean(s ** 2)) / (np.sqrt(np.mean(rest ** 2)) + 1e-4)); k = min(len(s) // 4, 660); s[:60] *= np.linspace(0, 1, 60)[:, None]; s[-k:] *= np.linspace(1, 0, k)[:, None]
            f = _print(s.mean(1)); twin = next((z for z in got if z['part'] == p and _same(z['print'], f)), None)
            if twin:
                twin['times'].append(round(q['t'], 2))
                if clean > 1.15 * twin['clean']: twin.update(clean=clean, sound=s, print=f, t=q['t'], seconds=len(s) / SR)
            else: got.append(dict(kind=q['kind'], part=p, t=q['t'], seconds=len(s) / SR, times=[round(q['t'], 2)], sound=s, print=f, clean=clean, loud=float(np.abs(s).max())))
        spans[p] = [(round(q['t'] - .05, 2), round(q['end'] + .05, 2)) for q in ev if q['slides']]
        if p in left: left[p] = without(left[p], spans[p])
    got.sort(key=lambda q: (q['part'] == 'vocals', -q['loud'] * len(q['times']) ** .3)); got = sorted(got[:most], key=lambda q: q['t']); return got, left, {p: v for p, v in spans.items() if v}
