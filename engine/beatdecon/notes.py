"""Stems with notes to MIDI notes. Chords through Basic Pitch (Spotify, Apache 2.0), single lines through a pitch tracker."""
import numpy as np
from scipy.signal import argrelmax, resample_poly
from .audio import ENGINE, SR

# A note: dict(t, end, pitch, vel 1..127, sure 0..1)
BP, WIN, HOP = 22050, 43844, 256


def _model():
    import onnxruntime as o
    return o.InferenceSession(str(ENGINE / 'env/Lib/site-packages/basic_pitch/saved_models/icassp_2022/nmp.onnx'), providers=['CPUExecutionProvider'])


def flux(x, hop=128, n=1024):
    """Attack strength of the sound, one value per `hop` samples at 44.1 kHz."""
    v = np.lib.stride_tricks.sliding_window_view(np.pad(x, (n // 2, n)), n)[::hop]
    w = np.hanning(n).astype(np.float32); out = np.empty(len(v), np.float32); last = None
    for a in range(0, len(v), 4096):
        s = np.log1p(300 * np.abs(np.fft.rfft(v[a:a + 4096] * w, axis=1)) / n)
        p = np.concatenate([(last if last is not None else s[:1].repeat(3, 0)), s]); last = s[-3:]
        out[a:a + 4096] = np.maximum(0, p[3:] - p[:-3]).sum(1)
    return out


def snap(times, x, reach=.04):
    """Moves note starts to the attack next to them."""
    f = flux(x); fps = SR / 128; out = []
    for t in times:
        a, b = max(0, int((t - reach) * fps)), min(len(f), int((t + reach) * fps) + 1)
        if b - a < 3: out.append(t); continue
        w = f[a:b]; i = int(w.argmax())
        out.append(max(0., (a + i) / fps + .004) if w[i] > 2.5 * np.median(w) + 1e-6 else t)
    return out


def loud_at(x, a, b):
    s = x[int(a * SR):max(int(a * SR) + 64, int(b * SR))]
    return float(np.sqrt(np.mean(s ** 2))) if len(s) else 0.


def velocities(notes, x):
    if not notes: return notes
    v = np.array([loud_at(x, n['t'], min(n['end'], n['t'] + .12)) for n in notes])
    db = 20 * np.log10(v / (np.percentile(v, 95) + 1e-9) + 1e-6)
    for n, d in zip(notes, db): n['vel'] = int(np.clip(round(112 + 2.4 * d), 20, 127))
    return notes


def chords(x, sens=.5, low=28, high=100, bpm=None):
    """With the song's tempo every note is also judged (judge.py): by its sound and by what the other rounds of the loop play."""
    from . import judge
    if bpm and judge.ready('notes'): return judge.settle(candidates(x, low, high), x, bpm, sens)
    return _found(x, sens, low, high, _decode)


def candidates(x, low=28, high=100):
    """Every note that could be there. The song is listened to at three pitches: what the model misses at one it often hears at another."""
    out = []
    for n, k in enumerate((0, 3, -3)):
        f = 2 ** (k / 12); i = np.arange(0, len(x) - 1, f); got = _found(np.interp(i, np.arange(len(x)), x).astype(np.float32) if k else x, .68, low + k, high + k, _decode, True)
        by = {}
        for q in out: by.setdefault(q['pitch'], []).append(q)
        for q in got:
            q['t'] *= f; q['end'] *= f; q['pitch'] -= k
            old = min((o for o in by.get(q['pitch'], []) if abs(o['t'] - q['t']) < .04), key=lambda o: abs(o['t'] - q['t']), default=None)
            if old is None: q['seen'] = [0.] * 3; q['seen'][n] = q['amp'] + q['on']; out.append(q)
            elif not old['seen'][n]: old['seen'][n] = q['amp'] + q['on']; old['end'] = max(old['end'], q['end']); old['amp'] = max(old['amp'], q['amp']); old['on'] = max(old['on'], q['on'])
    return sorted(out, key=lambda q: (q['t'], q['pitch']))


def _found(x, sens, low, high, decode, raw=False):
    y = resample_poly(x, 1, 2).astype(np.float32)
    top = np.percentile(np.abs(y), 99.9)
    if top < 1e-4: return []
    y = y / top * .7
    step = WIN - 30 * HOP; pad = np.pad(y, (15 * HOP, WIN)); m = _model(); name = m.get_inputs()[0].name
    outs = [o.name for o in m.get_outputs()]; order = [outs.index(f'StatefulPartitionedCall:{k}') for k in (1, 2)]
    starts = list(range(0, len(y) + 1, step)); F, O, T = [], [], []
    for a in range(0, len(starts), 8):
        r = m.run(None, {name: np.stack([pad[s:s + WIN] for s in starts[a:a + 8]])[..., None]})
        F += list(r[order[0]][:, 15:-15]); O += list(r[order[1]][:, 15:-15])
    for s in starts: T.append((s + np.arange(142) * HOP) / BP)
    return decode(np.concatenate(F), np.concatenate(O), np.concatenate(T), x, sens, low, high, len(x) / SR, raw)


def _decode(frames, onsets, times, x, sens, low, high, dur, raw=False):
    frames, onsets = frames.copy(), onsets.copy()
    for a in (frames, onsets): a[:, :max(0, low - 21)] = 0; a[:, high - 20:] = 0
    d = np.min([np.concatenate([np.zeros((k, 88), frames.dtype), frames[k:] - frames[:-k]]) for k in (1, 2)], 0)   # attacks the model only shows in the notes
    d[d < 0] = 0; d[:2] = 0
    d = onsets.max() * d / (d.max() + 1e-9); on = np.maximum(onsets, d)
    ot, ft = .72 - .44 * sens, .42 - .24 * sens                 # 0.5 is Basic Pitch's own 0.5 and 0.3
    pk = np.zeros_like(on); i = argrelmax(on, axis=0); pk[i] = on[i]
    left = frames.copy(); n = len(frames); notes = []; shortest, tol = 5, 9
    ts, fs = np.where(pk >= ot)
    for s, f in zip(ts[::-1], fs[::-1]):
        if s >= n - 1: continue
        i, k = s + 1, 0
        while i < n - 1 and k < tol:
            k = k + 1 if left[i, f] < ft else 0; i += 1
        i -= k
        if i - s <= shortest: continue
        left[s:i, max(0, f - 1):f + 2] = 0
        notes.append([s, i, f, float(frames[s:i, f].mean()), float(on[max(0, s - 1):s + 2, f].max())])
    while True:                                                  # held notes without a clear start
        s, f = np.unravel_index(left.argmax(), left.shape)
        if left[s, f] <= ft + .08: break
        i, k = s + 1, 0
        while i < n - 1 and k < tol: k = k + 1 if left[i, f] < ft else 0; left[i, max(0, f - 1):f + 2] = 0; i += 1
        e = i - 1 - k; i, k = s - 1, 0
        while i > 0 and k < tol: k = k + 1 if left[i, f] < ft else 0; left[i, max(0, f - 1):f + 2] = 0; i -= 1
        b = max(0, i + 1 + k); left[s, max(0, f - 1):f + 2] = 0
        if e - b > shortest + 3: notes.append([b, e, f, float(frames[b:e, f].mean()), 0.])
    out = [dict(t=float(times[s]), end=float(min(dur, times[min(e, n - 1)])), pitch=int(f) + 21, vel=80, amp=a, on=o) for s, e, f, a, o in notes]
    if raw:
        for q, t in zip(out, snap([q['t'] for q in out], x)):
            if t < q['end'] - .03: q['t'] = t
        return sorted(out, key=lambda q: (q['t'], q['pitch']))
    out = _ghosts(out)
    for q, t in zip(out, snap([q['t'] for q in out], x)):
        if t < q['end'] - .03: q['t'] = t
        q['sure'] = round(float(np.clip(.55 * (q.pop('amp') - .25) / .35 + .45 * (q.pop('on') - .2) / .5, 0, 1)), 2)
    out.sort(key=lambda q: (q['t'], q['pitch']))
    return _by_pitch(out, x)


def _at(x, q, a, b):
    """How loud pitch q is between two moments."""
    s = x[max(0, int(a * SR)):max(0, int(b * SR))]
    if len(s) < 600: return 0.
    n = np.arange(len(s)); w = np.hanning(len(s)); f = 440 * 2 ** ((q - 69) / 12)
    return float(sum(abs(np.dot(s * w, np.exp(-2j * np.pi * f * h / SR * n))) for h in (1, 2)) / w.sum())


def loudness_of(out, x):
    for q in out: q['amp'] = _at(x, q['pitch'], q['t'] + .015, q['t'] + .085); q.pop('on', None); q.pop('seen', None)
    top = np.percentile([q['amp'] for q in out], 90) + 1e-9 if out else 1
    for q in out: q['vel'] = int(np.clip(round(108 + 2. * 20 * np.log10(q.pop('amp') / top + 1e-6)), 20, 127))
    return out


def _by_pitch(notes, x):
    """Listens at the note's own frequency: joins a held note that was cut when something else started, and sets how loud each note is."""
    at = lambda q, a, b: _at(x, q, a, b)
    out, last = [], {}
    for q in notes:
        w = max(.06, 3.5 / (440 * 2 ** ((q['pitch'] - 69) / 12) * .06)) if q['pitch'] < 50 else .07
        after = at(q['pitch'], q['t'] + .015, q['t'] + .015 + w); p = last.get(q['pitch'])
        if p and q['t'] - p['end'] < .1 and after < 1.35 * at(q['pitch'], q['t'] - .01 - w, q['t'] - .01):
            p['end'] = max(p['end'], q['end']); p['sure'] = max(p['sure'], q['sure']); continue
        q['amp'] = after; last[q['pitch']] = q; out.append(q)
    if out:
        top = np.percentile([q['amp'] for q in out], 90) + 1e-9
        for q in out: q['vel'] = int(np.clip(round(108 + 2. * 20 * np.log10(q.pop('amp') / top + 1e-6)), 20, 127))
    return out


def _ghosts(notes):
    """An overtone heard as a note: exactly 12, 19, 24 or 28 above a stronger note that starts together and lasts at least as long."""
    keep = []
    for q in notes:
        ghost = any(q['pitch'] - p['pitch'] in (12, 19, 24, 28) and abs(p['t'] - q['t']) < .05 and p['end'] >= q['end'] - .08
                    and q['amp'] < .62 * p['amp'] and q['on'] < .75 * max(p['on'], .3) for p in notes)
        if not ghost: keep.append(q)
    return keep


def track(x, fmin, fmax, sr=11025, hop=110, win=.093):
    """YIN. (time, semitone, clarity, loudness) per 10 ms."""
    y = resample_poly(x, 1, SR // sr).astype(np.float64)
    W = int(max(win, 2.2 / fmin) * sr); L = int(sr / fmin) + 2; N = 1 << int(np.ceil(np.log2(W + L + 1)))
    y = np.pad(y, (W // 2, W + L)); fr = np.lib.stride_tricks.sliding_window_view(y, W + L)[::hop]
    fr = fr[:len(x) // (SR // sr) // hop + 1]; pit = np.zeros(len(fr)); cl = np.zeros(len(fr)); rms = np.zeros(len(fr))
    lo = max(2, int(sr / fmax))
    for a in range(0, len(fr), 1024):
        b = fr[a:a + 1024]; A = np.fft.rfft(b[:, :W], N); B = np.fft.rfft(b, N)
        c = np.fft.irfft(np.conj(A) * B, N)[:, :L]
        e = np.concatenate([np.zeros((len(b), 1)), np.cumsum(b ** 2, 1)], 1)
        d = e[:, W:W + 1] + (e[:, W:W + L] - e[:, :L]) - 2 * c
        d[:, 0] = 0; cm = d[:, 1:] * np.arange(1, L) / (np.cumsum(d[:, 1:], 1) + 1e-12); cm = np.concatenate([np.ones((len(b), 1)), cm], 1)
        s = cm[:, lo:L - 1]; best = s.min(1)
        good = s <= np.maximum(.12, best + .1)[:, None]              # the first dip that is nearly the deepest: avoids an octave too low
        inner = np.ones_like(good); inner[:, 1:] &= s[:, 1:] <= s[:, :-1]; inner[:, :-1] &= s[:, :-1] <= s[:, 1:]
        k = np.where((good & inner).any(1), (good & inner).argmax(1), s.argmin(1)) + lo
        r = np.arange(len(b)); p, q, z = cm[r, k - 1], cm[r, k], cm[r, np.minimum(k + 1, L - 1)]
        den = p - 2 * q + z; sh = np.where(np.abs(den) > 1e-9, .5 * (p - z) / np.where(np.abs(den) > 1e-9, den, 1), 0).clip(-.5, .5)
        pit[a:a + 1024] = 69 + 12 * np.log2(sr / (k + sh) / 440); cl[a:a + 1024] = 1 - q
        mid = b[:, W // 2 - hop:W // 2 + hop]; rms[a:a + 1024] = np.sqrt((mid ** 2).mean(1))
    return np.arange(len(fr)) * hop / sr, pit, cl.clip(0, 1), rms


def line(x, low=28, high=400, sens=.5, shortest=.06):
    """One note at a time: bass, 808, a voice."""
    from scipy.ndimage import median_filter, uniform_filter1d
    t, p, c, r = track(x, low, high)
    if r.max() < 1e-4: return []
    top = np.percentile(r, 97); r = uniform_filter1d(r, 5)
    on = (r > top * 10 ** (-(18 + 20 * sens) / 20)) & (c > .75 - .4 * sens)
    p = median_filter(p, 7); fps = 1 / (t[1] - t[0])
    f = flux(x); f = f / (np.percentile(f, 99) + 1e-9)
    att = np.array([f[max(0, int((q - .012) * SR / 128)):int((q + .012) * SR / 128) + 1].max(initial=0) for q in t])
    db = 20 * np.log10(r + 1e-7); look = int(.04 * fps)
    rise = np.zeros(len(db)); rise[look:-look] = db[2 * look:] - db[:-2 * look]
    notes, i, n = [], 0, len(t)
    while i < n:
        if not on[i]: i += 1; continue
        s = i; ref = p[s:s + 5].mean(); gap = 0; e = i + 1
        while e < n:
            gap = 0 if on[e] else gap + 1
            if gap > 4: e -= gap - 1; break
            if e - s > 7:
                hit = rise[e] > 5 and att[e] > .25 and rise[e] >= rise[max(0, e - 4):e + 5].max()
                a = p[e:e + 6]
                step = len(a) == 6 and np.all(np.abs(a - ref) > .7) and a.std() < .35
                blip = e + 3 < n and p[e:e + 3].min() - ref > .7 and att[max(0, e - 3):e + 4].max() > .2     # an 808 struck again
                if hit or step or blip: break
            if e - s < 40 and on[e] and c[e] > .6: ref = np.median(p[s:e + 1])
            e += 1
        if (e - s) / fps >= shortest:
            q = p[s:e][on[s:e]]; q = q[len(q) // 5:] if len(q) > 10 else q
            if len(q):
                m = float(np.median(q)); wobble = float(np.mean(np.abs(q - m)))
                notes.append(dict(t=float(t[s]), end=float(t[min(e, n - 1)]), pitch=int(round(m)), vel=80,
                                  sure=round(float(np.clip(c[s:e].mean() * 1.25 - .3 - wobble * .8 - abs(m - round(m)) * .5, 0, 1)), 2)))
        i = max(e, i + 1)
    whole = []                                         # an 808 starts with a quick drop or slide in pitch: that is the attack of the note, not a note
    for q in notes[::-1]:
        z = whole[-1] if whole else None
        if z and q['end'] - q['t'] < .11 and (q['sure'] < .35 or q['end'] - q['t'] < .09 and 0 < abs(q['pitch'] - z['pitch']) < 12) and z['t'] - q['end'] < .06 and z['end'] - z['t'] > q['end'] - q['t']: z['t'] = q['t']
        else: whole.append(q)
    notes = whole[::-1]
    for q, s in zip(notes, snap([q['t'] for q in notes], x, .05)):
        if s < q['end'] - .03: q['t'] = s
    for q in notes if high < 400 else ():                          # low sounds swell: the note starts where the swell does
        n = int(SR / (440 * 2 ** ((q['pitch'] - 69) / 12)))        # measured over whole waves: a deep wave is quiet twice in every turn
        a, b = max(0, int((q['t'] - .07) * SR) - n), min(len(x), int((q['t'] + .1) * SR) + n)
        e = uniform_filter1d(np.abs(x[a:b]), n)[n:-n]; w = e[:int(.12 * SR)]
        if len(w) > 2000 and w[0] < .3 * e.max():
            s = (a + n + int(np.argmax(w >= .3 * e.max()))) / SR if w.max() >= .3 * e.max() else q['t']
            if abs(s - q['t']) > .02 and s < q['end'] - .03: q['t'] = s   # a sharp start is already right
    for a, b in zip(notes, notes[1:]): a['end'] = min(a['end'], max(a['t'] + .03, b['t']))
    # a short note next to a longer one of the same pitch without its own attack is the same note
    out = []
    for q in notes:
        if out and q['pitch'] == out[-1]['pitch'] and q['t'] - out[-1]['end'] < .03 and rise[max(0, int(q['t'] * fps) - 3):int(q['t'] * fps) + 6].max(initial=0) < 3: out[-1]['end'] = q['end']
        else: out.append(q)
    return velocities(out, x)
