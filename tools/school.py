"""Makes practice pieces for the ears: stems as they come out of the splitter, with known notes. Every piece has other instruments, effects and leaks.
    python tools/school.py notes|bass|drums|parts <out folder> <first seed> <count>"""
import json, os, struct, sys, zlib
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / 'engine'), str(ROOT / 'tests'), str(ROOT / 'tools')]
SR, LONG = 22050, 12.
SF, SURGE = os.environ.get('BEATDECON_SF2', ''), os.environ.get('BEATDECON_SURGE', '')
PACKS = Path('C:/Program Files/Image-Line/FL Studio 20/Data/Patches/Packs')
part = lambda name: zlib.crc32(str(name).encode()) % 5                      # 0: only for tests


class Font:
    """Reads an SF2 file: preset -> zones with their samples."""
    def __init__(s, path):
        b = np.memmap(path, np.uint8, 'r'); raw = lambda a, n: bytes(b[a:a + n]); ck = {}
        def walk(a, e):
            while a + 8 <= e:
                k = raw(a, 4); n = struct.unpack('<I', raw(a + 4, 4))[0]
                if k == b'LIST': walk(a + 12, a + 8 + n)
                else: ck[k] = (a + 8, n)
                a += 8 + n + (n & 1)
        walk(12, len(b)); s.pcm = np.memmap(path, '<i2', 'r', offset=ck[b'smpl'][0], shape=(ck[b'smpl'][1] // 2,)) if ck[b'smpl'][0] % 1 == 0 else None
        R = lambda k, t: np.frombuffer(raw(*ck[k]), np.dtype(t))
        ph = R(b'phdr', [('n', 'S20'), ('p', '<u2'), ('b', '<u2'), ('z', '<u2'), ('x', '<u4', 3)]); ins = R(b'inst', [('n', 'S20'), ('z', '<u2')]); sh = R(b'shdr', [('n', 'S20'), ('a', '<u4'), ('e', '<u4'), ('ls', '<u4'), ('le', '<u4'), ('r', '<u4'), ('k', 'u1'), ('c', 'i1'), ('l', '<u2'), ('t', '<u2')])
        def zones(bag, gen, i, j):
            out, base = [], {}
            for z in range(i, j):
                g = {int(o): int(v) for o, v in zip(gen['o'][bag['g'][z]:bag['g'][z + 1]], gen['v'][bag['g'][z]:bag['g'][z + 1]])}; end = 41 if gen is pg else 53
                if end in g: out.append({**base, **g})
                elif z == i: base = g
            return out
        bagt = [('g', '<u2'), ('m', '<u2')]; gt = [('o', '<u2'), ('v', '<i2')]; pb, pg, ib, ig = R(b'pbag', bagt), R(b'pgen', gt), R(b'ibag', bagt), R(b'igen', gt); s.sh = sh; s.presets = []
        for i in range(len(ph) - 1):
            if ph['b'][i] != 0 or ph['p'][i] > 111: continue                                     # drums and sound effects are left out
            zs = [(p, q) for p in zones(pb, pg, ph['z'][i], ph['z'][i + 1]) for q in zones(ib, ig, ins['z'][p[41]], ins['z'][p[41] + 1])]; s.presets.append((int(ph['p'][i]), ph['n'][i].decode('latin1'), zs))

    def play(s, zs, pitch, dur, vel):
        rng_ = lambda g, k: ((g.get(k, 0x7f00) & 255), (g.get(k, 0x7f00) >> 8) & 255); hit = lambda g, k, v: rng_(g, k)[0] <= v <= rng_(g, k)[1]; out = None
        for p, q in [(p, q) for p, q in zs if all(hit(g, 43, pitch) and hit(g, 44, vel) for g in (p, q))][:4]:
            h = s.sh[q[53]]; root = q.get(58, -1); root = int(h['k']) if root < 0 else root; add = lambda k, d=0: q.get(k, d) + p.get(k, 0)
            st = (pitch - root) * q.get(56, 100) / 100 + add(51) + add(52) / 100 + h['c'] / 100; k = 2 ** (st / 12) * h['r'] / SR; a = int(h['a']); rel = .08; n = int((dur + rel) * SR); pos = np.arange(n) * k
            x = np.asarray(s.pcm[a:int(h['e'])], np.float32) / 32768; ls, le = int(h['ls']) - a, int(h['le']) - a
            if q.get(54, 0) & 1 and le - ls > 8: over = pos >= le - 1; pos[over] = ls + (pos[over] - ls) % (le - ls)
            else: pos = pos[pos < len(x) - 2]
            if len(pos) < 200: continue
            y = np.interp(pos, np.arange(len(x)), x); t = np.arange(len(y)) / SR; tc = lambda c: 2 ** (max(-12000, c) / 1200); at = min(.4, tc(add(34, -12000))); dec = tc(add(36, -12000)); sus = 10 ** (-min(1000, max(0, add(37))) / 200)
            env = np.minimum(1, t / max(at, .001)) * np.maximum(sus, 10 ** (-np.maximum(0, t - at) * 5 / max(dec, .01) * .6)) * np.clip((dur - t) / rel + 1, 0, 1) * 10 ** (-max(0, add(48)) * .4 / 200)
            y = y * env; out = y if out is None else (out + np.pad(y, (0, len(out) - len(y))) if len(out) >= len(y) else y + np.pad(out, (0, len(y) - len(out))))
        return None if out is None else out.astype(np.float32)


_c = {}


def font():
    if 'f' not in _c: _c['f'] = Font(SF) if SF else None
    return _c['f']


def from_font(rng, test):
    f = font()
    while True:
        prog, name, zs = f.presets[rng.integers(len(f.presets))]
        if (part(name) == 0) == test and zs: break
    return lambda pitch, dur, vel=90: f.play(zs, pitch, dur, vel)


def from_pack(rng, test):
    from song import in_tune, load, trim
    if 't' not in _c:
        d = json.loads((ROOT / 'engine' / 'my sounds.json').read_text('utf8')).values(); _c['t'] = sorted((q['path'], q['root']) for q in d if q and q['kind'] in ('tonal', 'bass') and q.get('root') and q['seconds'] > .4 and os.path.isfile(q['path'])); _c['ok'] = {}
    while True:
        path, root = _c['t'][rng.integers(len(_c['t']))]
        if (part(Path(path).stem) == 0) != test: continue
        if path not in _c['ok']: x = trim(load(path)); _c['ok'][path] = resample_poly(x, 1, 2).astype(np.float32) if x is not None and np.abs(x[:2200]).max() > .25 and in_tune(x, root) else None
        x = _c['ok'][path]
        if x is not None: break

    def play(pitch, dur, vel=90):
        k = 2 ** ((pitch - root) / 12); n = min(int((dur + .08) * SR), int(len(x) / k) - 2)
        if n < 200: return None
        t = np.arange(n) / SR; return (np.interp(np.arange(n) * k, np.arange(len(x)), x) * np.clip((dur - t) / .06 + 1, 0, 1) * np.minimum(1, (n - np.arange(n)) / 150)).astype(np.float32)
    return play


def from_surge(rng, test, bass=False):
    """A preset of the Surge synthesizer (pitch-audio-dataset-surge-synthesizer, Turian, CC BY 4.0), prepared as surge-*.npy."""
    if 's' not in _c: _c['s'] = [(np.load(f, mmap_mode='r'), q) for f in sorted(Path(SURGE).glob('surge-*.npy')) for q in json.loads(f.with_suffix('.json').read_text('utf8'))]
    while True:
        X, (a, n, root, cat, name) = _c['s'][rng.integers(len(_c['s']))]
        if (part(name) == 0) == test and (root < 52 if bass else root > 44): break
    x = X[a:a + n].astype(np.float32) / 30000

    def play(pitch, dur, vel=90):
        k = 2 ** ((pitch - root) / 12); m = min(int((dur + .1) * SR), int(len(x) / k) - 2)
        if m < 200: return None
        t = np.arange(m) / SR; return (np.interp(np.arange(m) * k, np.arange(len(x)), x) * np.clip((dur - t) / .08 + 1, 0, 1) * np.minimum(1, (m - np.arange(m)) / 150)).astype(np.float32)
    return play


def synth(rng, kind, dive=False):
    """A random synthesizer. kind: 'bass' or 'any'. Brightness moves between two waves; several voices, a pitch drop at the start, vibrato, noise.
    dive: an 808 that falls far and slowly into its note, like a kick."""
    N = 2048; h = np.arange(1, 129); slope = rng.uniform(.5, 2.6); amp = h ** -slope * np.exp(rng.normal(0, rng.choice([0, .3, .8]), 128))
    way = rng.choice(['full', 'odd', 'few', 'sine', 'organ', 'fm'], p=[.35, .15, .15, .15, .08, .12] if kind != 'bass' else [.25, .1, .1, .42, .03, .1])
    if way == 'odd': amp[1::2] *= rng.uniform(0, .15)
    if way == 'few': amp[int(rng.integers(3, 10)):] = 0
    if way == 'sine': amp[1:] *= rng.choice([0, .02, .1])
    if way == 'organ': amp = np.where(np.isin(h, (1, 2, 3, 4, 6, 8)), rng.uniform(.1, 1, 128), 0)
    ph = rng.uniform(0, 2 * np.pi, 128) * rng.choice([0, 1]); cut = rng.uniform(2, 40); dull = amp * np.exp(-h / cut * rng.uniform(1, 6)); ratio, depth = int(rng.integers(1, 6)), rng.uniform(.3, 4)
    a = float(rng.choice([.001, .003, .01, .04, .12, .3], p=[.35, .25, .15, .12, .08, .05])) if kind != 'bass' else float(rng.choice([.001, .004, .015])); d = float(np.exp(rng.uniform(np.log(.12), np.log(6)))); sus = float(rng.choice([0, .2, .6, 1.])); rel = float(rng.choice([.02, .06, .2, .5])) if kind != 'bass' else float(rng.choice([.01, .03, .08]))
    voices = int(rng.choice([1, 1, 2, 3, 5])) if kind != 'bass' or rng.random() < .15 else 1; tune = np.linspace(-1, 1, voices) * rng.uniform(2, 22) / 1200 if voices > 1 else np.zeros(1); tune = tune + rng.normal(0, 4) / 1200
    drop, dt = (rng.choice([0, 0, 2, 4, 7, 12, 24, 36]), np.exp(rng.uniform(np.log(.006), np.log(.16)))) if kind == 'bass' else (rng.choice([0, 0, 0, 0, 0, 0, -1, 2, 12]), rng.uniform(.005, .04)); bd = float(np.exp(rng.uniform(np.log(.05), np.log(2)))); vib = rng.choice([0, 0, 0, rng.uniform(.05, .5)]); vr = rng.uniform(3, 7); nz = rng.choice([0, 0, 0, rng.uniform(.01, .15)]);
    if dive: drop, dt = float(rng.choice([7, 12, 19, 24, 36, 48])), float(np.exp(rng.uniform(np.log(.015), np.log(.2)))); a = float(rng.choice([.001, .003]))
    drive = rng.choice([0, 0, rng.uniform(1, 8)]) if kind == 'bass' else 0; cache = {}

    def play(pitch, dur, vel=90, frm=None):
        f = 440 * 2 ** ((pitch - 69) / 12); n = int((dur + rel) * SR); t = np.arange(n) / SR; top = int(SR * .47 / f); key = min(128, max(1, top))
        if key not in cache:
            z = np.arange(N + 1) * 2 * np.pi / N; w = [sum(am[i] * np.sin(h[i] * z + ph[i]) for i in range(key) if am[i] > 1e-4) for am in (amp, dull)]; cache[key] = [np.asarray(v + 0 * z, np.float32) / (np.abs(v).max() + 1e-6) for v in w]
        st = drop * np.exp(-t / dt) + vib * np.sin(2 * np.pi * vr * t) * np.minimum(1, t * 3)
        if frm is not None: st = st * 0 + (frm - pitch) * np.exp(-t / .03)                              # a slide from the note before
        y = np.zeros(n, np.float32); mix = np.exp(-t / bd)
        for u in tune:
            p = np.cumsum(f * 2 ** (st / 12 + u)) / SR + rng.random() * (voices > 1)
            if way == 'fm': y += np.sin(2 * np.pi * p + depth * mix * np.sin(2 * np.pi * ratio * p)).astype(np.float32); continue
            q = (p % 1) * N; i = q.astype(np.int32); r = (q - i).astype(np.float32); A, B = cache[key]; y += ((A[i] * (1 - r) + A[i + 1] * r) * mix + (B[i] * (1 - r) + B[i + 1] * r) * (1 - mix)).astype(np.float32)
        if nz: y += nz * rng.standard_normal(n).astype(np.float32) * voices
        if drive: y = np.tanh(y / voices * (1 + drive))
        env = np.minimum(1, t / a) if frm is None else np.ones(n); env = env * (sus + (1 - sus) * np.exp(-np.maximum(0, t - a) / d)) * np.clip((dur - t) / rel + 1, 0, 1); return (y * env / max(1, voices ** .7)).astype(np.float32)
    play.slides = kind == 'bass'; return play


def instrument(rng, test, kind='any'):
    """One in four wobbles: a held note that gets louder, softer and out of tune is still one note."""
    ins = _instrument(rng, test, kind)
    if kind == 'bass' or rng.random() > .28: return ins
    deep, rate, sharp, warp = rng.uniform(.2, .95), np.exp(rng.uniform(np.log(.7), np.log(11))), rng.random() < .3, rng.choice([0, rng.uniform(.0005, .004)])

    def play(pitch, dur, vel=90):
        x = ins(pitch, dur, vel)
        if x is None: return None
        t = np.arange(len(x)) / SR; w = .5 + .5 * np.sin(2 * np.pi * rate * t + 1.57); w = np.clip((w - .5) * 6 + .5, 0, 1) * .7 if sharp else w
        if warp: x = np.interp(np.arange(len(x)) + warp * SR * np.sin(2 * np.pi * rate * .5 * t), np.arange(len(x)), x)
        return (x * (1 - deep * (1 - w))).astype(np.float32)
    return play


def _instrument(rng, test, kind):
    r = rng.random()
    if SURGE and rng.random() < .35: return from_surge(rng, test, kind == 'bass')
    if kind == 'bass':
        if r < .72: return synth(rng, 'bass')
        return from_pack(rng, test) if r < .82 or not SF else from_font(rng, test)
    if r < .36: return synth(rng, 'any')
    return from_font(rng, test) if SF and r < .76 else from_pack(rng, test)


def room(rng, x, most=.5):
    n = int(rng.uniform(.3, 2.5) * SR); h = rng.standard_normal(n) * np.exp(-np.arange(n) / n * 6.9); h[:int(rng.uniform(0, .02) * SR)] = 0; h /= np.sqrt((h ** 2).sum()); m = len(x) + n; N = 1 << int(np.ceil(np.log2(m)))
    return x + rng.uniform(.05, most) * np.fft.irfft(np.fft.rfft(x, N) * np.fft.rfft(h, N), N)[:len(x)]


def colour(rng, x, much=8):
    Z = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR) + 10; g = (f / 800) ** rng.uniform(-.3, .3)
    for _ in range(3): g *= 10 ** (rng.uniform(-much, much) / 20 * np.exp(-(np.log2(f / np.exp(rng.uniform(np.log(50), np.log(8000)))) / rng.uniform(.4, 1.5)) ** 2))
    if rng.random() < .25: c = np.exp(rng.uniform(np.log(700), np.log(9000))); g /= np.sqrt(1 + (f / c) ** 8)
    if rng.random() < .15: c = np.exp(rng.uniform(np.log(80), np.log(500))); g /= np.sqrt(1 + (c / f) ** 6)
    return np.fft.irfft(Z * g, len(x))


def holes(rng, x):
    """What a splitter leaves of a sound that should be gone: pieces of its spectrum."""
    n, h = 1024, 256; v = np.lib.stride_tricks.sliding_window_view(np.pad(x, (n, n)), n)[::h]; w = np.sin(np.pi * (np.arange(n) + .5) / n); S = np.fft.rfft(v * w, axis=1); M = rng.random((len(S) // 6 + 2, 20)) ** rng.uniform(1, 5)
    M = np.repeat(np.repeat(M, 6, 0)[:len(S)], 26, 1)[:, :S.shape[1]]; y = np.zeros(len(v) * h + n); s = np.fft.irfft(S * M, n, axis=1) * w / 2
    for k in range(4): z = s[k::4]; y[k * h:k * h + z.size] += z.ravel()
    return y[n:n + len(x)]


def noise_shots(rng, test):
    if 'x' not in _c: _c['x'] = sorted(p for d in ('SFX', 'Risers', 'Vocals') for p in (PACKS / d).rglob('*.wav'))
    from beatdecon.audio import load
    fs = [f for f in _c['x'] if (part(f.stem) == 0) == test]
    for _ in range(4):
        x = load(fs[rng.integers(len(fs))])
        if len(x) > 4000: x = x[:int(8 * 44100)]; return resample_poly(x, 1, 2) / (np.abs(x).max() + 1e-6)
    return np.zeros(100)


def grid(rng):
    bpm = rng.uniform(70, 180); s = 60 / bpm / 4; off = rng.uniform(0, 4 * s); sw = float(rng.choice([0, 0, 0, .15, .33])); hand = float(rng.choice([0, 0, .004, .012])); return s, lambda k: off + (k + sw * (k % 2 == 1)) * s + rng.normal() * hand


def drums_at(rng, test, n, s):
    import song; seed = int(rng.integers(1, 900)) if test else int(rng.integers(4000, 1 << 30)); d, tr = song.rich_drums(seed, n * 2, s, 2 * max(2, int(n / SR / (32 * s)) + 1)); return resample_poly(d.mean(1)[:2 * n], 1, 2), tr


def piece(seed, test=False, kind=None, dive=0.):
    """(sound, notes (t, end, pitch), kind)"""
    rng = np.random.default_rng(seed); n = int(LONG * SR); kind = kind or str(rng.choice(['other', 'bass'], p=[.72, .28])); s, at = grid(rng); K = int(LONG / s) + 1; y = np.zeros(n); notes = []; kicks = [at(k) for k in range(K) if k % 4 == 0 and rng.random() < .7]
    def add(ins, t, p, dur, g, **w):
        if t < 0 or t > LONG - .15 or not 21 <= p <= 100: return
        x = ins(int(p), float(min(dur, LONG - t)), int(rng.integers(50, 125)), **w)
        if x is None or not np.isfinite(x).all() or np.abs(x).max() < 1e-4: return
        x = x / (np.sqrt(np.mean(x[:int(.25 * SR)] ** 2)) + 1e-3); i = int(t * SR); x = x[:n - i]; y[i:i + len(x)] += x * g
        e = np.sqrt(np.convolve(x ** 2, np.ones(441) / 441, 'same')); live = np.flatnonzero(e > .04 * e.max()); notes.append((t, min(t + dur, t + max(.05, live[-1] / SR)), int(p), g))      # a note ends when it is no longer heard
    scale = np.sort((np.array([0, 2, 3, 5, 7, 8, 10] if rng.random() < .7 else [0, 2, 4, 5, 7, 9, 11]) + rng.integers(12)) % 12); inkey = lambda a, b: [q for q in range(a, b) if q % 12 in scale]
    if kind == 'bass':
        ins = synth(rng, 'bass', True) if rng.random() < dive else instrument(rng, test, 'bass'); lo = int(rng.integers(24, 40)); tones = inkey(lo, lo + 15); tones = [tones[i] for i in rng.choice(len(tones), min(len(tones), int(rng.integers(2, 6))), replace=False)]; L = int(rng.choice([16, 32])); ks = np.flatnonzero(rng.random(L) < rng.uniform(.1, .5)); pat = [(k, tones[rng.integers(len(tones))]) for k in ks] or [(0, tones[0])]; full = rng.random() < .6; slide = rng.random() < .35 and getattr(ins, 'slides', 0); last = None
        seq = [(r * L + k, p) for r in range(K // L + 1) for k, p in pat if r * L + k < K and rng.random() > .05]; rest = rng.random() < .3
        for (k, p), (k2, _) in zip(seq, seq[1:] + [(K, 0)]):
            if rest and (k // 32) % 2: last = None; continue
            dur = (k2 - k) * s * (1 if full else rng.uniform(.3, .95)); w = {}
            if slide and last is not None and full and last != p and rng.random() < .4: w = dict(frm=last)
            add(ins, at(k), p, dur, .3, **w); last = p
    else:
        for _ in range(int(rng.choice([1, 2, 3, 4], p=[.3, .4, .22, .08]))):
            ins = instrument(rng, test); role = str(rng.choice(['chords', 'line', 'arp', 'pad', 'stab', 'low'], p=[.24, .32, .14, .14, .08, .08])); g = float(10 ** (rng.uniform(-14, 0) / 20)) * .2; L = int(rng.choice([16, 32, 64])); up = int(rng.integers(45, 68)); pat = []
            if role in ('chords', 'pad', 'stab'):
                step = {'chords': int(rng.choice([2, 4, 8, 16])), 'pad': int(rng.choice([16, 32, 64])), 'stab': int(rng.choice([3, 4, 6, 8]))}[role]; v = int(rng.integers(2, 6)); strum = float(rng.choice([0, 0, 0, .012, .03]))
                for k in range(0, L, step):
                    if rng.random() < .15: continue
                    q = inkey(up, up + 30); r = int(rng.integers(0, 7)); ch = [q[i] for i in range(r, r + 2 * v, 2) if i < len(q)]; ch = ch if rng.random() < .8 else sorted(set(int(c) for c in rng.integers(up, up + 24, v))); pat += [(k, c, step * (1 if role != 'stab' else .5), i * strum) for i, c in enumerate(ch)]
            elif role == 'arp': q = inkey(up, up + 19); ch = [q[int(i)] for i in rng.choice(len(q), int(rng.integers(3, 6)), replace=False)]; st = int(rng.choice([1, 2])); pat = [(k, ch[k // st % len(ch)], st * rng.choice([.7, 1, 3]), 0) for k in range(0, L, st)]
            else:
                up = up - 22 if role == 'low' else up + int(rng.integers(0, 14)); q = inkey(up, up + 16); i = len(q) // 2; k = int(rng.integers(0, 8))
                while k < L: d = int(rng.choice([1, 2, 2, 3, 4, 8])); i = int(np.clip(i + rng.integers(-3, 4), 0, len(q) - 1)); pat.append((k, q[i], d * rng.uniform(.5, 1), 0)); k += d + int(rng.choice([0, 0, 2, 6]))
            mute = rng.random() < .25; part_ = np.zeros(n); y_, y[:] = y.copy(), 0
            for r in range(K // L + 1):
                if mute and r % 2: continue
                for k, p, d, late in pat:
                    if r * L + k < K and rng.random() > .04: add(ins, at(r * L + k) + late, p, d * s, g * rng.uniform(.6, 1.1))
            z = y.copy(); z = colour(rng, z, 6) if rng.random() < .6 else z; z = room(rng, z) if rng.random() < .55 else z
            if rng.random() < .2: d = int(s * rng.choice([2, 3, 4]) * SR); e = z.copy(); [e.__setitem__(slice(j * d, None), e[j * d:] + z[:-j * d] * rng.uniform(.15, .45) ** j) for j in (1, 2, 3) if j * d < n]; z = e
            y = y_ + z
    lv = np.sqrt(np.mean(y ** 2)) + 1e-6
    if rng.random() < .35:
        t = np.arange(n) / SR; duck = np.ones(n)
        for k in kicks: duck = np.minimum(duck, 1 - rng.uniform(.3, .95) * np.exp(-np.maximum(0, t - k) / .09) * (t >= k))
        y = y * duck
    if rng.random() < .55: d, _ = drums_at(rng, test, n, s); d = d[:n] if len(d) >= n else np.pad(d, (0, n - len(d))); y = y + holes(rng, d) * lv / (np.sqrt(np.mean(d ** 2)) + 1e-6) * 10 ** (rng.uniform(-26, -5) / 20)
    if kind == 'other' and rng.random() < .3:
        x = noise_shots(rng, test); i = int(rng.integers(0, n // 2)); x = x[:n - i]; y[i:i + len(x)] += x * lv * 10 ** (rng.uniform(-10, 8) / 20)
    y = colour(rng, y) if rng.random() < .7 else y; y = room(rng, y, .2) if rng.random() < .2 else y
    if rng.random() < .3: y = y + rng.standard_normal(n) * lv * 10 ** (rng.uniform(-50, -22) / 20)
    if rng.random() < .3: k = rng.uniform(.5, 4) / (np.abs(y).max() + 1e-6); y = np.tanh(y * k) / k
    y = y / (np.abs(y).max() + 1e-6) * 10 ** (rng.uniform(-12, 0) / 20); return y.astype(np.float32), notes, kind


def drum_piece(seed, test=False):
    """A drum stem: (sound at 44.1 kHz, hits (t, note)). Leaks of bass and music in it."""
    rng = np.random.default_rng(seed); import song; bpm = rng.uniform(70, 180); s = 60 / bpm / 4; n = int(LONG * 44100); bars = max(4, int(LONG / (16 * s)) // 4 * 4 + 4); d, tr = song.rich_drums(int(rng.integers(1, 900)) if test else int(rng.integers(4000, 1 << 30)), int(bars * 16 * s * 44100) + 44100, s, bars)
    cut = int(rng.uniform(0, max(1, len(d) - n))); x = d.mean(1)[cut:cut + n].astype(np.float64); x = np.pad(x, (0, n - len(x))); tr = [(t - cut / 44100, p) for t, p, _ in tr if cut / 44100 - .005 <= t < (cut + n) / 44100 - .03]; lv = np.sqrt(np.mean(x ** 2)) + 1e-6
    for kind, p in (('bass', .5), ('other', .5)):
        if rng.random() < p: y, _, _ = piece(int(rng.integers(1 << 31)), test, kind); y = resample_poly(holes(rng, y.astype(np.float64)), 2, 1)[:n]; y = np.pad(y, (0, n - len(y))); x = x + y * lv / (np.sqrt(np.mean(y ** 2)) + 1e-6) * 10 ** (rng.uniform(-28, -8) / 20)
    global SR; was, SR = SR, 44100
    try:
        x = colour(rng, x, 6) if rng.random() < .6 else x; x = room(rng, x, .25) if rng.random() < .4 else x
    finally: SR = was
    x = x / (np.abs(x).max() + 1e-6); return (x * 10 ** (rng.uniform(-12, 0) / 20)).astype(np.float32), tr


def drum_parts(seed, test=False):
    """(kick, snare, hats, percussion) alone, mono at 44.1 kHz."""
    import song; rng = np.random.default_rng(seed); s = 15 / rng.uniform(70, 180); n = int(LONG * 44100); each = {}; song.rich_drums(int(rng.integers(1, 900)) if test else int(rng.integers(4000, 1 << 30)), n + 44100, s, 2 * max(2, int(LONG / (32 * s)) + 1), each); z = np.zeros((n, 2)); g = lambda *k: sum((each.get(c, z)[:n] for c in k), z).mean(1)
    return np.stack([g('kick'), g('snare'), g('closed', 'open'), g('perc', 'crash')]).astype(np.float32)


if __name__ == '__main__':
    what, out, first, count = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); test = 'test' in sys.argv; out.mkdir(parents=True, exist_ok=True); G = 50; file = 'notes' if what == 'bass' else what
    if what == 'parts':
        X = np.lib.format.open_memmap(out / f'parts-{first}.part.npy', 'w+', np.int16, (count, 4, int(LONG * 44100)))
        for i in range(count): X[i] = np.clip(drum_parts(first + i, test), -1.9, 1.9) * 17000
        X.flush(); del X; os.replace(out / f'parts-{first}.part.npy', out / f'parts-{first}.npy'); sys.exit()
    for a in range(first, first + count, G):
        X, Y = [], []
        for sd in range(a, min(a + G, first + count)):
            try: r = piece(sd, test) if what == 'notes' else piece(sd, test, 'bass', .65) if what == 'bass' else drum_piece(sd, test)
            except Exception as e: print(sd, type(e).__name__, e, flush=True); continue
            X.append((r[0] * 32000).astype(np.int16)); Y.append(json.dumps([[round(float(v), 4) for v in q] for q in r[1]]))
        t = out / f'{file}-{a}.part.npz'; np.savez(t, x=np.stack(X), y=np.array(Y)); os.replace(t, out / f'{file}-{a}.npz'); print(a, len(X), flush=True)
