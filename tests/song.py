"""Makes test beats whose notes are known: held-back FL one-shots, an 808, chords and a melody."""
import json, os, re, sys, zlib
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import fftconvolve
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'engine'), str(ROOT / 'tools')]
from beatdecon.audio import SR, load
from beatdecon.listen import NOTE
from beatdecon.notes import track
from beatdecon.sounds import trim
import shots
PACKS = r'C:\Program Files\Image-Line\FL Studio 20\Data\Patches\Packs'
_held = None


def held():
    global _held, _learn
    if _held is None: _learn, _held = shots.files(PACKS)
    return _held


def put(y, x, t, g=1., pan=0.):
    i = int(t * SR); x = x[:max(0, len(y) - i)]
    y[i:i + len(x), 0] += x * g * (1 - max(0, pan)); y[i:i + len(x), 1] += x * g * (1 + min(0, pan))


def synth(pitch, dur, kind, rng):
    n = int((dur + .25) * SR); t = np.arange(n) / SR; f = 440 * 2 ** ((pitch - 69) / 12)
    if kind == '808':
        x = np.tanh(2.2 * np.sin(2 * np.pi * (f * t + 1.2 * (1 - np.exp(-t * 45)))) * np.exp(-t * 1.6)); a = .004
    elif kind == 'pluck':
        x = sum(np.sin(2 * np.pi * f * k * t + k) / k * np.exp(-t * (2.5 + 1.8 * k)) for k in range(1, 9)); a = .003
    elif kind == 'pad':
        x = sum(np.sin(2 * np.pi * f * k * (1 + d) * t + k * d * 900) / k ** 1.3 for k in range(1, 8) for d in (-.002, .0023)) * .5; a = .06
    else:                                             # lead
        x = sum(np.sin(2 * np.pi * f * k * t + .15 * np.sin(2 * np.pi * 5 * t)) / k for k in range(1, 12, 2)); a = .008
    env = np.minimum(1, t / a) * np.clip((dur - t) / .05 + 1, 0, 1)
    return (x * env).astype(np.float32)


_tonal = None


def in_tune(x, root):
    """Is this really one note, at this pitch and not an octave off? Its energy must sit on the overtones, on the odd ones too, and not between them."""
    if len(x) < .3 * SR: return False
    _, pit, clear, _ = track(x[:int(.5 * SR)], 40, 1500); early = pit[4:30][clear[4:30] > .7]
    if len(early) < 10 or abs(np.median(early) - root) > .6: return False
    s = x[int(.04 * SR):int(.44 * SR)]; n = 1 << 17; P = np.abs(np.fft.rfft(s * np.hanning(len(s)), n)) ** 2; f0 = 440 * 2 ** ((root - 69) / 12) * n / SR; w = max(4 * n / len(s), .03 * f0)
    at = lambda h: P[max(0, int(h * f0 - w)):int(h * f0 + w) + 1].sum()
    full = [at(h) for h in range(1, 13)]; all_ = P[:int(13 * f0)].sum() + 1e-12
    return sum(full) > .8 * all_ and full[0] > .03 * sum(full) and full[0] + full[2] + full[4] > .08 * sum(full) and sum(at(h + .5) for h in range(6)) < .05 * all_


def sampled(rng, learn):
    """A real instrument sound from FL's packs: pitch -> sound. A quarter of them is only used in tests."""
    global _tonal
    if _tonal is None:
        d = json.loads((ROOT / 'engine' / 'my sounds.json').read_text('utf8')).values()
        _tonal = sorted((q['path'], q['root']) for q in d if q and q['kind'] == 'tonal' and q.get('root') and 45 < q['root'] < 84 and q['seconds'] > .5 and os.path.isfile(q['path']))
    while True:
        path, root = _tonal[rng.integers(len(_tonal))]
        if (zlib.crc32(Path(path).stem.encode()) % 4 > 0) != learn: continue
        x = trim(load(path))
        if x is not None and np.abs(x[:int(.05 * SR)]).max() > .25 and in_tune(x, root): break       # starts at once: otherwise the true start of a note is a matter of taste

    def play(pitch, dur):
        k = 2 ** ((pitch - root) / 12); n = min(int((dur + .1) * SR), int(len(x) / k) - 2)
        y = np.interp(np.arange(n) * k, np.arange(len(x)), x).astype(np.float32); t = np.arange(n) / SR
        return y * np.clip((dur - t) / .06 + 1, 0, 1).astype(np.float32) * np.minimum(1, (n - np.arange(n)) / 200)
    play.name = Path(path).stem; return play


def rich_drums(seed, n, s, bars, each=None):
    """Drums of every kind: loops of 1, 2 or 4 bars with small changes, rolls, triplets, swing, quiet strokes, percussion, crashes, a dirty bus.
    each: an empty dict, gets every drum alone; together they make the same sound."""
    rng = np.random.default_rng(seed + 9000); one = {}; learn = seed >= 1000; held()
    for c in ('kick', 'snare', 'closed', 'open', 'crash', 'perc'):
        fs = [f for f in held()[c] if zlib.crc32(str(f).encode()) % 3 > 0] + _learn[c] if learn else [f for f in held()[c] if zlib.crc32(str(f).encode()) % 3 == 0] or held()[c]
        while True:
            x = shots.shot(fs[rng.integers(len(fs))])
            if x is not None and len(x) > 1000: break
        if seed >= 4000:                                             # to learn from: every sample in another pitch, colour and length, so there are thousands of them
            r = float(np.exp(rng.uniform(-.3, .3))); i = np.arange(0, len(x) - 1, r); x = np.interp(i, np.arange(len(x)), x).astype(np.float32)
            Z = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR) + 20; Z *= (f / 1000) ** rng.uniform(-.35, .35) * 10 ** (rng.uniform(-9, 9) / 20 * np.exp(-np.log2(f / np.exp(rng.uniform(np.log(80), np.log(9000)))) ** 2))
            x = np.fft.irfft(Z, len(x)).astype(np.float32) * np.exp(-np.arange(len(x)) / SR * rng.choice([0, 0, 3, 8])).astype(np.float32); x /= np.abs(x).max() + 1e-9
        m = int((1.6 if c == 'crash' else .5) * SR); x = x[:m]; one[c] = x * np.minimum(1, (len(x) - np.arange(len(x))) / 2000)
    L = int(rng.choice([1, 2, 2, 4])); loop = []; G = 16 * L; add = lambda c, k, v: loop.append((c, float(k), float(v)))
    four = rng.random() < .3
    for b in range(L):
        z = 16 * b
        for k in range(16):
            if k == 0 or four and k % 4 == 0 or not four and rng.random() < (.22 if k % 2 == 0 else .08) and k not in (4, 12): add('kick', z + k, rng.uniform(.75, 1))
        for k in ([8] if rng.random() < .3 else [4, 12]): add('snare', z + k, rng.uniform(.85, 1))
        if rng.random() < .35: add('snare', z + rng.choice([7, 9, 14, 15]), rng.uniform(.25, .55))
    way = rng.choice(['8', '16', '4', 'off', 'some', 'none'], p=[.35, .25, .08, .1, .17, .05])
    ks = dict([('8', range(0, G, 2)), ('16', range(G)), ('4', range(0, G, 4)), ('off', range(2, G, 4)), ('some', sorted(rng.choice(G, G // 3, replace=False))), ('none', [])])[str(way)]; acc = rng.uniform(.4, 1)
    for k in ks:
        if rng.random() < .08: continue
        v = (1 if k % 4 == 0 else acc) * rng.uniform(.8, 1)
        if rng.random() < .1: q = int(rng.choice([2, 3, 4])); [add('closed', k + j * 2 / q, v * (.6 + .4 * j / q)) for j in range(q)]
        else: add('closed', k, v)
    for k in range(G):
        if k % 4 in (2, 3) and rng.random() < rng.choice([0, 0, .25]): add('open', k, rng.uniform(.6, 1))
    for k in rng.choice(G, int(rng.choice([0, 0, 2, 4, 6]) * L) % G, replace=False): add('perc', k, rng.uniform(.4, 1))
    swing = float(rng.choice([0, 0, 0, .15, .33])); hand = float(rng.choice([0, 0, .004])); gain = dict(kick=.8, snare=rng.uniform(.4, .7), closed=rng.uniform(.12, .35), open=rng.uniform(.12, .35), crash=rng.uniform(.15, .35), perc=rng.uniform(.15, .45)); pan = dict(perc=rng.uniform(-.4, .4), closed=rng.uniform(-.2, .2))
    d = np.zeros((n, 2), np.float32); truth = []; crash = rng.random() < .4
    for r in range(bars // L):
        gone = set(rng.choice(['kick', 'closed', 'snare', 'perc'], 1)) if rng.random() < .15 else set()
        for c, k, v in loop + ([('crash', 0., 1.)] if crash and r * L % 8 == 0 else []):
            if c in gone or rng.random() < .03: continue
            t = max(0, (r * G + k + (swing if k % 2 == 1 else 0)) * s + rng.normal() * hand)
            if any(a[1] == NOTE[c] and abs(a[0] - t) < .03 for a in truth[-40:]) or c == 'closed' and any(a[1] == 46 and abs(a[0] - t) < .03 for a in truth[-40:]): continue
            put(d, one[c] * v * gain[c], t, 1., pan.get(c, 0)); truth.append((t, NOTE[c], .1))
            if each is not None: put(each.setdefault(c, np.zeros_like(d)), one[c] * v * gain[c], t, 1., pan.get(c, 0))
    if rng.random() < .4:
        k = rng.uniform(1, 3); w = np.tanh(d * k) / k
        for c in each or (): each[c] *= np.where(np.abs(d) > 1e-5, w / np.where(d == 0, 1, d), 1)
        d = w
    return d.astype(np.float32), sorted(truth)


def real(seed, bars=16):
    """Closer to a released beat: sampled instruments, four-bar loops with small changes, parts that drop out, a room and a loud master.
    Returns the same as make(); the bass comes from make()."""
    parts, truth, bpm = make(seed, bars); rng = np.random.default_rng(seed + 5000); s = 60 / bpm / 4; n = len(parts['drums'])
    parts['drums'], truth['drums'] = rich_drums(seed, n, s, bars)
    learn = seed >= 1000; a, b = sampled(rng, learn), sampled(rng, learn); y = np.zeros((n, 2), np.float32); truth['other'] = []
    low = [q for q in truth['bass'] if q[0] < 64 * s]; roots = [next(q[1] for q in low if q[0] >= bar * 16 * s - .01) % 12 for bar in range(4)]
    key = [(roots[0] + k) % 12 for k in (0, 2, 3, 5, 7, 8, 10)]; line = []; up = int(rng.choice([-12, 0, 0, 12])); top = int(rng.integers(57, 79))
    way = rng.choice(['held', 'stabs', 'broken', 'rhythm']); strum = float(rng.choice([0, 0, .012, .025])); swing = float(rng.choice([0, 0, .15, .3])); voices = int(rng.integers(2, 5)); every = int(rng.choice([1, 2, 2, 4]))
    chordal = dict(held=[(0, 15)], stabs=[(0, 5), (6, 5), (12, 3)], rhythm=sorted((int(k), 2) for k in rng.choice(np.arange(0, 16, 2), 5, replace=False)), broken=[])[way]
    for bar in range(4):
        r = 53 + up + (roots[bar] - 5) % 12; tones = [q for q in range(r, r + 24) if q % 12 in key]; ch = [tones[i] for i in (0, 2, 4, 6)[:voices]]
        for k, l in chordal: line += [(a, bar * 16 + k, q, l, .1, -.2, strum * i) for i, q in enumerate(ch)]
        if way == 'broken': line += [(a, bar * 16 + k, ch[k // 2 % len(ch)], float(rng.choice([2, 4, 8])), .11, -.2, 0) for k in range(0, 16, 2)]
        for k in sorted(rng.choice(np.arange(0, 16, every), min(16 // every, int(rng.integers(2, 8))), replace=False)):
            q = [v for v in range(top, top + 15) if v % 12 in key]; line.append((b, bar * 16 + int(k), int(q[rng.integers(len(q))]), float(rng.choice([.9, 1.8, 3.5, 7])), float(rng.uniform(.05, .11)), .2, 0))
    quiet = {(int(rng.integers(0, 4)), int(rng.integers(0, 2))) for _ in range(2)}       # (part of the song, instrument) that is silent
    for rep in range(bars // 4):
        for who, k, q, l, g, pan, late in line:
            if (rep, int(who is b)) in quiet or who is b and rng.random() < .07: continue
            t = (rep * 64 + k + swing * (k % 2)) * s + late; z = who(q, l * s)
            if any(r[1] == q and abs(r[0] - t) < .05 for r in truth['other']): continue      # both instruments on one note: one note in the MIDI
            put(y, z * g * float(rng.uniform(.75, 1.1)), t, 1., pan); truth['other'].append((t, q, l * s))
    room = rng.standard_normal((int(.9 * SR), 2)) * np.exp(-np.arange(int(.9 * SR)) / SR * 7)[:, None]; room /= np.sqrt((room ** 2).sum(0))
    parts['other'] = (y + .16 * np.stack([fftconvolve(y[:, c], room[:, c])[:n] for c in range(2)], 1)).astype(np.float32)
    mix = sum(parts.values()); e = maximum_filter1d(np.abs(mix).max(1), int(.006 * SR)); top = .55 * e.max()      # a limiter: every part ducks together
    gain = uniform_filter1d(np.minimum(1, top / np.maximum(e, 1e-9)), int(.006 * SR))[:, None].astype(np.float32)
    truth['other'].sort(); return {k: v * gain for k, v in parts.items()}, truth, bpm


def make(seed, bars=8):
    """(parts: name -> stereo, truth: name -> [(t, pitch, dur)], bpm)"""
    rng = np.random.default_rng(seed); style = ('trap', 'boombap', 'house')[seed % 3]
    bpm = float(rng.integers(*dict(trap=(130, 156), boombap=(82, 98), house=(120, 129))[style])); s = 60 / bpm / 4
    n = int((bars * 16 * s + 1) * SR); parts = {}; truth = {}; one = {}
    for c in ('kick', 'snare', 'closed', 'open'):
        while True:
            x = shots.shot(held()[c][rng.integers(len(held()[c]))])
            if x is not None and len(x) > 1000: break
        m = int(.5 * SR); one[c] = x[:m] * np.minimum(1, np.linspace(6, 0, m))[:len(x[:m])]
    pat = {c: [] for c in one}
    for b in range(bars):
        z = b * 16
        if style == 'trap':
            pat['kick'] += [(z, 1.)] + [(z + k, .95) for k in (3, 6, 10, 11, 14) if rng.random() < .4]; pat['snare'] += [(z + 8, 1.)]
            for k in range(0, 16, 2):
                if rng.random() < .15: pat['closed'] += [(z + k + j * .5, .6 + .1 * j) for j in range(4)]
                else: pat['closed'] += [(z + k, .9)]
            if b % 2: pat['open'] += [(z + 15, .8)]
        elif style == 'boombap':
            pat['kick'] += [(z, 1.), (z + 10, .95)] + ([(z + 7, .8)] if rng.random() < .5 else []); pat['snare'] += [(z + 4, 1.), (z + 12, 1.)]
            pat['closed'] += [(z + k + (.18 if k % 2 else 0), .9 if k % 4 == 0 else .6) for k in range(0, 16, 2)] + ([(z + 13.18, .5)] if rng.random() < .5 else [])
        else:
            pat['kick'] += [(z + k, 1.) for k in (0, 4, 8, 12)]; pat['snare'] += [(z + 4, .9), (z + 12, .9)]
            pat['open'] += [(z + k, .8) for k in (2, 6, 10, 14)]; pat['closed'] += [(z + k, .5) for k in (1, 3, 5, 7, 9, 11, 13, 15) if rng.random() < .8]
    d = np.zeros((n, 2), np.float32); truth['drums'] = []
    for c, g in (('kick', .8), ('snare', .6), ('closed', .28), ('open', .28)):
        for k, v in pat[c]: put(d, one[c], k * s, g * v); truth['drums'].append((k * s, NOTE[c], .1))
    parts['drums'] = d
    root = int(rng.integers(0, 12)); steps = [[0, 5, 7, 3], [0, 8, 3, 10], [0, 3, 5, 5]][rng.integers(3)]
    y = np.zeros((n, 2), np.float32); truth['bass'] = []; k808 = '808' if style == 'trap' else 'pluck'
    for b in range(bars):
        p = 28 + (root + steps[b % 4] - 4) % 12
        for k, l in ([(0, 6), (6, 4), (10, 5)] if style != 'house' else [(2, 2), (6, 2), (10, 2), (14, 2)]):
            q = p + (12 if k == 10 and rng.random() < .3 else 0); put(y, synth(q, l * s * .95, k808, rng), (b * 16 + k) * s, .35); truth['bass'].append(((b * 16 + k) * s, q, l * s * .95))
    parts['bass'] = y
    y = np.zeros((n, 2), np.float32); truth['other'] = []; kind = ('pluck', 'pad')[seed % 2]
    minor = [0, 2, 3, 5, 7, 8, 10]
    for b in range(bars):
        r = 55 + (root + steps[b % 4] - 7) % 12
        for q in (r, r + (4 if steps[b % 4] in (3, 8, 10) else 3), r + 7):
            put(y, synth(q, 15 * s, kind, rng), b * 16 * s, .09, -.2); truth['other'].append((b * 16 * s, q, 15 * s))
        for k in sorted(rng.choice(np.arange(0, 16, 2), 5, replace=False)):
            q = 72 + root % 12 + minor[rng.integers(7)] - (12 if root > 6 else 0); put(y, synth(q, 1.8 * s, 'lead', rng), (b * 16 + k) * s, .07, .2); truth['other'].append(((b * 16 + k) * s, q, 1.8 * s))
    parts['other'] = y
    return parts, truth, bpm


def score(found, truth, tol=.05):
    """(precision, recall, F). found: notes; truth: (t, pitch, dur)."""
    left = sorted(truth); ok = 0
    for q in sorted(found, key=lambda q: q['t']):
        m = [r for r in left if r[1] == q['pitch'] and abs(r[0] - q['t']) <= tol]
        if m: left.remove(min(m, key=lambda r: abs(r[0] - q['t']))); ok += 1
    p, r = ok / max(1, len(found)), ok / max(1, len(truth))
    return p, r, 2 * p * r / max(1e-9, p + r)
