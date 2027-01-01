"""The ears: tempo, beat grid, bar 1, phrases, key, energy."""
import hashlib, json, os
from pathlib import Path
import numpy as np
from . import audio

VERSION = 9
SR, HOP, NFFT = 22050, 128, 1024
FPS = SR / HOP
NAMES = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
ONSET_LAG = 0.0104       # an attack shows up this much early in the analysis window (measured on known songs)


def _bands(x):
    """Log energy in 30 log-spaced bands, frame by frame."""
    edges = np.unique(np.round(np.geomspace(30, 10000, 31) * NFFT / SR).astype(int))
    win = np.hanning(NFFT).astype(np.float32)
    x = np.pad(x, (NFFT // 2, NFFT))
    n = (len(x) - NFFT) // HOP
    view = np.lib.stride_tricks.sliding_window_view(x, NFFT)[::HOP][:n]
    out = np.empty((n, len(edges) - 1), np.float32)
    for a in range(0, n, 4096):
        p = np.abs(np.fft.rfft(view[a:a + 4096] * win, axis=1)) ** 2
        c = np.concatenate([np.zeros((len(p), 1)), np.cumsum(p, 1)], 1)
        out[a:a + 4096] = c[:, edges[1:]] - c[:, edges[:-1]]
    return out, edges[:-1] * SR / NFFT


def _smooth(x, n):
    n = max(1, int(n)) | 1
    return np.convolve(np.pad(x, n // 2, mode='edge'), np.ones(n) / n, 'valid')


def _flux(logb):
    d = np.maximum(0, logb[2:] - logb[:-2])
    f = np.concatenate([[0], d.mean(1), [0]])
    return np.maximum(0, f - _smooth(f, FPS * 0.8))


def _tempo(f):
    n = 1 << 20
    spec = np.abs(np.fft.rfft(f - f.mean(), n))
    ac = np.fft.irfft(np.abs(np.fft.rfft(f - f.mean(), 1 << int(np.ceil(np.log2(2 * len(f)))))) ** 2)
    ac = ac[:len(f)] / ac[0]
    ac = _smooth(ac, 5)
    at = lambda b, m=1: spec[np.clip(np.round(np.asarray(b) * m / 60 / FPS * n).astype(int), 0, len(spec) - 1)]
    acat = lambda b, m: np.interp(60 * m * FPS / np.asarray(b), np.arange(len(ac)), ac)
    bpm = np.arange(68, 182, 0.02)
    comb = at(bpm) + 0.6 * at(bpm, 2) + 0.4 * at(bpm, 4)
    comb = comb / comb.max()
    rep = 0.5 * acat(bpm, 1) + 0.7 * acat(bpm, 2) + 1.2 * acat(bpm, 4) + 1.0 * acat(bpm, 8)
    rep = np.maximum(rep, 0) / max(rep.max(), 1e-9)
    prior = np.exp(-0.5 * (np.log2(bpm / 118) / 0.75) ** 2)
    b = float(bpm[np.argmax((comb + 1.3 * rep) * prior)])
    fine = np.arange(b * 0.994, b * 1.006, 0.004)
    score = lambda q: at(q) + at(q, 2) + at(q, 4)
    s = score(fine)
    b = float(fine[np.argmax(s)])
    r = round(b * 2) / 2                      # music made in a DAW nearly always sits on a round tempo
    if abs(r - b) < 0.07 and score(np.array([r]))[0] >= 0.95 * s.max():
        b = r
    return b


def _fold(f, per, bins=192):
    ph = (np.arange(len(f)) / FPS / per) % 1
    h = np.bincount((ph * bins).astype(int) % bins, f, bins)
    k = np.exp(-0.5 * (np.arange(-12, 13) / 3.0) ** 2)
    return np.convolve(np.concatenate([h[-12:], h, h[:12]]), k / k.sum(), 'valid')


def _phase(f, per):
    h = _fold(f, per)
    h = h + 0.35 * np.roll(h, len(h) // 2)
    i = int(np.argmax(h)); a, b, c = h[i - 1], h[i], h[(i + 1) % len(h)]
    d = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0
    return ((i + 0.5 + d) / len(h)) * per % per


def _steady(f, per, t0):
    """Share of the song where the beats really sit on one fixed grid."""
    size = int(per * 16 * FPS); ok = tot = 0
    for a in range(0, len(f) - size, size):
        w = f[a:a + size]
        if w.mean() < 0.25 * f.mean():
            continue
        ph = (np.arange(a, a + size) / FPS - t0) / per
        z = np.sum(w * np.exp(-2j * np.pi * ph * 2))      # half beats, so off-beat hats count too
        tot += 1; ok += abs(np.angle(z)) / (4 * np.pi) * per < 0.035 and abs(z) > 0.08 * w.sum()
    return ok / tot if tot else 0.0


def _chroma(x):
    """12 notes per frame. Drums are flat across notes, so each note is judged against its neighbours."""
    n, hop = 16384, 4096
    fr = np.fft.rfftfreq(n, 1 / SR)
    notes = np.arange(46, 100)                            # from 116 Hz: 808 overtones below fake a major key
    pos = 12 * np.log2(np.maximum(fr, 1) / 440) + 69
    m = np.maximum(0, 1 - np.abs(pos[:, None] - notes) / 0.6).astype(np.float32); m /= m.sum(0)
    v = np.lib.stride_tricks.sliding_window_view(np.pad(x, (n // 2, n // 2)), n)[::hop]
    out = np.empty((len(v), 12), np.float32); w = np.hanning(n).astype(np.float32)
    core = slice(3, -3)                                   # 48 notes, exactly 4 octaves
    weight = np.exp(-0.5 * ((notes[core] - 62) / 12.0) ** 2)
    fold = np.zeros((48, 12)); fold[np.arange(48), notes[core] % 12] = weight; fold /= fold.sum(0)
    for a in range(0, len(v), 256):
        s = np.log1p(np.abs(np.fft.rfft(v[a:a + 256] * w, axis=1)) @ m)
        pad = np.pad(s, ((0, 0), (3, 3)), mode='edge')
        base = np.mean([pad[:, k:k + s.shape[1]] for k in range(7)], 0)
        out[a:a + 256] = np.maximum(0, s - base)[:, core] @ fold
    return out, SR / hop


def _key(c):
    maj = np.array([.238, .006, .111, .006, .137, .094, .016, .214, .009, .080, .008, .081])   # Albrecht & Shanahan 2013
    mi = np.array([.220, .006, .104, .123, .019, .103, .012, .214, .062, .022, .061, .052])
    v = c.mean(0)
    s = [(np.corrcoef(np.roll(p, k), v)[0, 1], k, m) for m, p in ((0, maj), (1, mi)) for k in range(12)]
    s.sort(reverse=True)
    r, k, m = s[0]
    num = (k * 7 + (4 if m else 7)) % 12 + 1
    return NAMES[k] + ('m' if m else ''), f'{num}{"A" if m else "B"}', float(r - s[1][0])


def _voice(x, t0, per, bars, loud):
    """How much singing or rap each bar holds, 0 to 1. A beat repeats itself exactly, a voice does not:
    take away what comes back in the most similar bars, and look at what is left."""
    J, N = 48, 2048
    s = np.clip(((t0 + (np.arange(bars * J) + .5) / J * 4 * per) * SR).astype(int) - N // 2, 0, max(0, len(x) - N))
    w = np.hanning(N).astype(np.float32); V = np.empty((bars, J, 392), np.float32)
    for b in range(bars):
        V[b] = np.abs(np.fft.rfft(np.stack([x[i:i + N] for i in s[b * J:b * J + J]]) * w, axis=1))[:, 28:420]
    F = V.reshape(bars, -1); n = np.linalg.norm(F, axis=1) + 1e-9
    D = (F @ F.T) / (n[:, None] * n); np.fill_diagonal(D, -1)
    out = np.zeros(bars); k = min(bars - 1, max(6, int(bars * .3)))
    if k < 4: return out
    q = int(k * .35)
    for b in range(bars):
        if loud[b] < -18: continue
        bg = np.partition(V[np.argpartition(-D[b], k)[:k]], q, axis=0)[q]
        out[b] = np.maximum(0, V[b] - bg).sum() / (V[b].sum() + 1e-9)
    out = np.clip((out - .38) / .17, 0, 1)
    return np.convolve(np.pad(out, 1, mode='edge'), [.2, .6, .2], 'valid')


def _hook(loud, low, voc, chroma, phrase):
    """First bar of the part everyone waits for: full, with the voice, and it comes back later."""
    n = len(loud); st = list(range(phrase % 4 + 4, n - 8, 4))
    if len(st) < 3: return 0
    blk = np.array([chroma[i:i + 8].ravel() for i in st]); blk /= np.linalg.norm(blk, axis=1, keepdims=True) + 1e-9
    sim = blk @ blk.T
    sc = []
    for a, i in enumerate(st):
        far = [sim[a, b] for b, j in enumerate(st) if abs(j - i) >= 8]
        sc.append(np.mean(loud[i:i + 8]) / 6 + np.mean(low[i:i + 8]) / 14 + .5 * np.mean(voc[i:i + 8]) + (max(far) if far else 0))
    top = max(sc)
    return next(i for i, v in zip(st, sc) if v >= top - .12)


def analyze_audio(x):
    dur = len(x) / SR
    b, fr = _bands(x)
    logb = np.log1p(b / (np.percentile(b.sum(1), 90) * 1e-4 + 1e-9))
    low, mid = fr < 160, (fr >= 300) & (fr < 4000)
    f, fl, fm = _flux(logb), _flux(logb[:, low]), _flux(logb[:, (fr > 1200)])
    bpm = _tempo(f); per = 60 / bpm
    raw = _phase(f / (f.mean() + 1e-9) + 0.5 * fl / (fl.mean() + 1e-9), per)
    steady = _steady(f, per, raw)
    level = 10 * np.log10(b.sum(1) + 1e-9); top = np.percentile(level, 95)
    heard = np.flatnonzero(level > top - 45)
    first, last = heard[0] / FPS, heard[-1] / FPS

    # bar 1: kick and chord change land on it, the snare never does
    nb = int((dur - raw) / per)
    ch, cf = _chroma(x)
    def peak(v, t, w=0.05):
        i = np.round((t[:, None] + np.linspace(-w, w, 9)) * FPS).astype(int)
        return v[np.clip(i, 0, len(v) - 1)].max(1)
    t = raw + np.arange(nb) * per
    cum = np.concatenate([np.zeros((1, 12)), np.cumsum(ch, 0)])
    def cmean(a, z):
        ia = np.clip((a * cf).astype(int), 0, len(ch) - 1); iz = np.clip((z * cf).astype(int), ia + 1, len(ch))
        v = (cum[iz] - cum[ia]) / (iz - ia)[:, None]
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    change = 1 - (cmean(np.maximum(t - 2 * per, 0), t) * cmean(t, t + 2 * per)).sum(1)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    s = z(peak(fl, t)) + 1.2 * z(change) - 0.7 * z(peak(fm, t))
    bar = int(np.argmax([s[p::4].mean() for p in range(4)]))
    t0 = raw + bar * per + ONSET_LAG
    t0 -= 4 * per * np.floor(t0 / (4 * per))

    # one row of features per bar
    bars = max(1, int((dur - t0) / (4 * per)))
    e = np.concatenate([np.zeros((1, 3)), np.cumsum(np.stack([b.sum(1), b[:, low].sum(1), b[:, mid].sum(1)], 1), 0)])
    idx = np.clip(np.round((t0 + np.arange(bars + 1) * 4 * per) * FPS).astype(int), 0, len(b))
    db = 10 * np.log10((e[idx[1:]] - e[idx[:-1]]) / np.maximum(1, idx[1:] - idx[:-1])[:, None] + 1e-9)
    db = np.maximum(db - np.percentile(db, 95, axis=0), -40)
    dens = np.array([f[a:c].mean() if c > a else 0 for a, c in zip(idx[:-1], idx[1:])])
    gap = np.array([np.mean(level[a:c] < top - 22) if c > a else 1 for a, c in zip(idx[:-1], idx[1:])])   # chopped bars have holes
    feat = np.column_stack([db / 8, dens / (dens.std() + 1e-9) * 0.5])
    nov = np.zeros(bars)
    for i in range(1, bars):
        a, c = feat[max(0, i - 4):i].mean(0), feat[i:i + 4].mean(0)
        nov[i] = np.linalg.norm(c - a) * (1 if i >= 2 else 0.5)
    nov /= nov.max() + 1e-9
    pk = nov.copy(); pk[1:-1] *= (nov[1:-1] >= nov[:-2]) & (nov[1:-1] >= nov[2:])     # only real changes vote
    pk[:3] = 0; pk[max(3, bars - 3):] = 0
    phr = int(np.argmax([(pk[p::4] ** 2).sum() + (0.15 if p == 0 else 0) for p in range(4)]))
    key, cam, kconf = _key(ch)
    bt = t0 + np.arange(bars + 1) * 4 * per
    bc = cmean(np.maximum(bt[:-1], 0), bt[1:])                 # the notes of every bar
    voc = _voice(x, t0, per, bars, db[:, 0])
    hook = _hook(db[:, 0], db[:, 1], voc, bc, phr)
    ph8 = max((phr, phr + 4), key=lambda p: (pk[p::8] ** 2).sum() + (0.1 if p < 4 else 0))
    drive = float(np.clip(dens.mean() / (f.max() + 1e-9) * 6, 0, 1))
    energy = float(np.clip(0.5 * drive + 0.35 * np.mean(db[:, 1] > -9) + 0.15 * (bpm - 70) / 100, 0, 1))
    r3 = lambda v: [round(float(q), 3) for q in v]
    return dict(dur=dur, bpm=round(bpm, 3), t0=float(t0), steady=round(float(steady), 3), first=float(first),
                last=float(last), key=key, camelot=cam, keyconf=round(kconf, 3), energy=round(energy, 3), bars=bars,
                phrase=phr, phrase8=int(ph8), hook=int(hook), voc=r3(voc), gap=r3(gap), notes=[r3(v) for v in bc], nov=r3(nov), loud=r3(db[:, 0]), low=r3(db[:, 1]), mid=r3(db[:, 2]))


def cache_dir():
    d = Path(os.environ.get('AUTODJ_HOME') or Path(os.environ.get('APPDATA', Path.home())) / 'Auto DJ Flash')
    (d / 'cache').mkdir(parents=True, exist_ok=True)
    return d


def analyze(path):
    path = str(Path(path).resolve()); st = os.stat(path)
    h = hashlib.sha1(f'{VERSION}|{path}|{st.st_size}|{st.st_mtime_ns}'.encode()).hexdigest()
    c = cache_dir() / 'cache' / f'{h}.json'
    if c.is_file():
        try:
            return json.loads(c.read_text('utf8'))
        except ValueError:
            pass
    a = analyze_audio(audio.decode(path, SR, 1))
    a['lufs'], a['peak'] = audio.loudness(path)
    ar, ti = audio.tags(path)
    a.update(path=path, artist=ar, title=ti or Path(path).stem)
    c.write_text(json.dumps(a, ensure_ascii=False), 'utf8')
    return a
