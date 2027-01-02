"""Streams the real trackouts of Slakh2100 (Manilow et al., CC BY 4.0) and keeps one short piece of every part, with the notes that were played.
    python trackouts.py <folder> [gigabytes at most]
    python trackouts.py pair <folder> <learn> <test> <weights.pt> <songs>
    python trackouts.py octaves <learn or test> <songs>        after pair
    python trackouts.py left <folder> <learn> <songs>          after pair, before octaves
The archive holds its files in no order, so sound and MIDI are matched later, by `pair`. Nothing else of the 104 GB stays on the disk."""
import io, re, shutil, sys, tarfile, time, urllib.request
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
LINK = 'https://huggingface.co/datasets/projectlosangeles/Slakh2100/resolve/main/slakh2100_flac_redux.tar.gz'; SIZE = 104322767708; RATE = 22050; LONG = 12; FREE = 10e9
NAME = re.compile(r'^(?:[\w.-]+/)*?(train|validation|test|omitted)/(Track\d{5})/(?:stems/(S\d\d)\.flac|MIDI/(S\d\d)\.mid)$')


class Line:
    """The download as one long file. When the connection breaks it goes on from the same byte."""
    def __init__(s, most): s.n = 0; s.most = most; s.f = None

    def read(s, k=-1):
        if s.n >= s.most: return b''
        for wait in (0, 2, 5, 15, 30, 60, 120, 300, 600, 600):
            try:
                time.sleep(wait)
                if s.f is None: s.f = urllib.request.urlopen(urllib.request.Request(LINK, headers={'User-Agent': 'python', 'Range': f'bytes={s.n}-'}), timeout=60); assert s.f.status == 206
                d = s.f.read(k)
                if not d and s.n < SIZE: raise OSError('cut off')
                s.n += len(d); return d
            except Exception as e: print('  again from', s.n, type(e).__name__, flush=True); s.f = None
        raise OSError('no connection')


def piece(data, name):
    """The twelve seconds where most is going on, as 16 bit mono; with where they start."""
    x, sr = sf.read(io.BytesIO(data), dtype='float32', always_2d=True); x = x.mean(1); n = LONG * sr
    if len(x) < n: return None
    e = np.add.reduceat(x ** 2, np.arange(0, len(x) - sr + 1, sr)); loud = np.convolve(np.minimum(e, np.percentile(e, 80) + 1e-9), np.ones(LONG), 'valid')
    if len(loud) < 1 or e.max() < 1e-3: return None
    good = np.flatnonzero(loud > .7 * loud.max()); a = int(good[sum(map(ord, name)) % len(good)]) * sr; y = resample_poly(x[a:a + n], RATE, sr) if sr != RATE else x[a:a + n]
    return (y / (np.abs(y).max() + 1e-9) * 29000).astype(np.int16), a / sr


KIT = {35: 36, 36: 36, 37: 38, 38: 38, 39: 38, 40: 38, 42: 42, 44: 42, 46: 46, 49: 49, 51: 49, 52: 49, 53: 49, 55: 49, 57: 49, 59: 49}        # the rest is percussion


def hits_of(path, a, number=None):
    """The hits of a drum kit in the piece that starts at `a`: (time, drum). None if the part is no kit."""
    import warnings; warnings.filterwarnings('ignore'); import pretty_midi
    parts = pretty_midi.PrettyMIDI(str(path)).instruments; parts = parts if number is None else parts[number:number + 1]
    if not parts or not all(i.is_drum for i in parts): return None
    return [list(h) for h in sorted({(round(q.start - a, 4), KIT.get(q.pitch, 47)) for i in parts for q in i.notes if 0 <= q.start - a < LONG - .03})]


def notes_of(path, a, number=None, bent=False):
    """The notes played in the piece that starts at `a`: (start, end, pitch). None for drums and for parts that bend.
    A song's whole MIDI holds its parts in the order of their numbers. bent: take bending parts too, with the pitch as written."""
    import warnings; warnings.filterwarnings('ignore'); import pretty_midi
    parts = pretty_midi.PrettyMIDI(str(path)).instruments; out = []
    if number is not None: parts = parts[number:number + 1]
    if not parts or any(i.is_drum for i in parts) or not bent and sum(abs(b.pitch) > 700 and a < b.time < a + LONG for i in parts for b in i.pitch_bends) > 3: return None
    for i in parts:
        pedal = [(c.time, c.value >= 64) for c in i.control_changes if c.number == 64]; up = [t for t, on in pedal if not on] + [1e9]; again = {}
        for q in sorted(i.notes, key=lambda q: -q.start):
            e = q.end; last = [on for t, on in pedal if t <= e]
            if last and last[-1]: e = min(min(t for t in up if t > e), e + 8, again.get(q.pitch, 1e9))
            again[q.pitch] = q.start; out.append((q.start, e, q.pitch))
    return sorted((s - a, e - a, k) for s, e, k in out if s < a + LONG and e > a and e - s > .02)


def _partials(x, s, e, k, hs):
    """How strong the partials hs of pitch k are in the note from s to e, and the strongest of all."""
    w = x[int((s + .04) * RATE):int(min(e + .05, s + .5) * RATE)]
    if len(w) < 2000: return None
    n = 32768; S = np.abs(np.fft.rfft(w * np.hanning(len(w)), n)); f = 440 * 2 ** ((k - 69) / 12); out = []
    for h in hs: d = max(f * h * .02, min(RATE / len(w), f * .2)); out.append(S[max(0, int((f * h - d) * n / RATE)):int((f * h + d) * n / RATE) + 2].max())
    return np.array(out), S.max()


def octaves(x, notes):
    """A bass sampler plays what is below its range an octave higher, and the MIDI does not say so. A sound that has only the even partials of
    the written pitch is an octave above it. Each pitch is decided by all its notes. Returns (notes, how many were put right)."""
    ns = [list(q) for q in notes]; moved = 0
    for _ in range(2):
        v = {}
        for s, e, k in ns:
            r = _partials(x, s, e, k, (1, 3, 5, 2, 4, 6))
            if r and r[1] > 1e-3 and r[0][3:].max() > .05 * r[1]: v.setdefault(k, []).append(r[0][:3].max() < .063 * r[0][3:].max())         # 24 dB
        up = {k for k, q in v.items() if np.mean(q) > .6}
        if not up: break
        up |= {k for _, _, k in ns if k < max(up) and np.mean(v.get(k, [1])) > .3}
        for q in ns:
            if q[2] in up: q[2] += 12; moved += 1
    return sorted(tuple(q) for q in ns), moved


def right_octaves(folder, songs, part=0, of=1):
    """Puts the written octave right in the bass parts of stored pieces. What was written before stays in the file as y0."""
    import json, warnings; warnings.filterwarnings('ignore'); import pretty_midi
    n = [0, 0, 0, 0]
    for f in sorted(Path(folder).glob('notes-8' + '[0-9]' * 8 + '.npz'))[int(part)::int(of)]:
        z = np.load(f); d = {k: z[k] for k in z.files}; z.close()
        if 'y0' in d: continue
        y = list(d['y'])
        for j, name in enumerate(d['names']):
            _, track, k = str(name).split('-'); i = pretty_midi.PrettyMIDI(str(Path(songs) / (track + '.mid'))).instruments[int(k[1:]):int(k[1:]) + 1]
            if not i or i[0].is_drum or not 32 <= i[0].program < 40: continue
            q, m = octaves(d['x'][j].astype(np.float32) / 32000, json.loads(str(y[j]))); y[j] = json.dumps(q); n[0] += 1; n[1] += m > 0; n[2] += len(q); n[3] += m
        t = f.with_name(f.name + '.part.npz'); np.savez_compressed(t, **dict(d, y=np.array(y), y0=d['y'])); t.replace(f)
    print('bass parts %d, put right in %d; notes %d, moved %d' % tuple(n))


def belongs(x, notes):
    """Do sound and notes belong together? Asked of the sound alone: the partials of the written notes must rise when the notes start, more than
    those of other pitches. So slow strings, pads and distorted guitars, which a young ear does not hear yet, are not lost to it."""
    N, H = 4096, 256; y = np.pad(x, (N // 2, N)); S = np.abs(np.fft.rfft(y[np.arange(0, len(x), H)[:, None] + np.arange(N)[None]] * np.hanning(N))); L = np.log(S + 3e-4 * S.max()); w = int(.1 * RATE / H); ns = [q for q in notes if q[0] > .1][:60]

    def rise(up, late):
        v = []
        for s, _, k in ns:
            b = np.round(440 * 2 ** ((k + up - 69) / 12) * np.arange(1, 6) * N / RATE).astype(int); b = b[b < N // 2 - 2]; i = int((s + late) * RATE / H)
            if len(b) > 1 and i >= w and i + w < len(L): v.append(np.clip(np.max([L[i + w, b + d] - L[i - w, b + d] for d in (-1, 0, 1)], 0), -3, 3).mean())
        return np.mean(v) if len(v) > 2 else 0.
    here, late = max((rise(0, d), d) for d in (0, .03, .06, .1, .15, .2)); all_ = [rise(u, late) for u in range(-24, 25)]
    return bool(here > np.median(all_) + .4 and here > .85 * max(all_))


def left_out(folder, learn, songs, part=0, of=1):
    """Gives `learn` the set-aside pieces whose notes do belong to the sound. Pieces marked test stay out of it, and nothing is taken away."""
    import json; box = []; n = [0, 0]; first = 830000000 + int(part) * 1000000
    for f in sorted((Path(folder) / 'aside').glob('*-S??.npz'))[int(part)::int(of)]:
        if f.name.startswith('test'): continue
        m = Path(folder) / 'midi' / (f.stem + '.mid'); own = m.exists(); _, track, k = f.stem.split('-'); z = np.load(f); x = z['x']
        try: q = notes_of(m if own else Path(songs) / (track + '.mid'), float(z['at']), None if own else int(k[1:]))
        except Exception as e: print('  MIDI not read', m.name, type(e).__name__); continue
        if not q or len(q) < 4: continue
        n[0] += 1
        if belongs(x.astype(np.float32) / 32000, q): box.append((x, json.dumps([(round(s, 4), round(e, 4), k) for s, e, k in q]), f.stem)); n[1] += 1
    if box: np.savez_compressed(Path(learn) / f'notes-{first}.npz', x=np.stack([b[0] for b in box]), y=np.array([b[1] for b in box]), names=np.array([b[2] for b in box]))
    print('left-out pieces %d, %d of them belong together' % tuple(n))


def pair(folder, learn, test, weights, songs):
    """Matches sound and MIDI, and asks the ear whether they belong together: some instruments play an octave away from their MIDI.
    `songs` holds the whole MIDI of every song (<track>.mid), for parts whose own MIDI has not come yet.
    Good pieces go to `learn` (the ones marked test to `test`) in files of 50, the rest is set aside, nothing is thrown away."""
    import json, torch
    sys.path[:0] = [str(Path(__file__).resolve().parent.parent / 'engine')]
    from beatdecon import ears
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; ear = ears.NoteEar(); ear.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)); ear.to(dev).eval(); fps = ears.RATE / ears.HOP; n = {'kept': 0, 'moved': 0, 'drums or bends': 0, 'do not match': 0, 'too empty': 0}; box = {(w, k): [] for w in ('learn', 'test') for k in ('notes', 'drums')}; kit = ears.DrumEar(); z = np.load(Path(ears.__file__).parent / 'ears' / 'drums.npz'); kit.load_state_dict({k: torch.from_numpy(z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]) for k in z.files}); kit.to(dev).eval(); ORDER = [36, 38, 42, 46, 49, 47]; n['kits'] = 0; where = dict(learn=Path(learn), test=Path(test)); scores = []; aside = Path(folder) / 'aside'; aside.mkdir(exist_ok=True)

    def put(w):
        x, y, names = zip(*box[w]); i = 800000000
        while (f := where[w[0]] / f'{w[1]}-{i}.npz').exists(): i += 50
        tmp = f.with_name(f.name + '.part.npz'); np.savez_compressed(tmp, x=np.stack(x), y=np.array([json.dumps(q) for q in y]), names=np.array(names)); tmp.replace(f); [(aside / (q + '.npz')).unlink() for q in names]; box[w] = []          # only now is the sound safe in the learning file
    for f in sorted((Path(folder) / 'sound').glob('*-S??.npz')):
        m = Path(folder) / 'midi' / (f.stem + '.mid'); own = m.exists(); _, track, part = f.stem.split('-'); m = m if own else Path(songs) / (track + '.mid')
        z = np.load(f); x, a = z['x'], float(z['at']); z.close(); q = None
        try: q = notes_of(m, a, None if own else int(part[1:]))
        except Exception as e: print('  MIDI not read', m.name, type(e).__name__)
        f.rename(aside / f.name)
        if q is None:
            h = hits_of(m, a, None if own else int(part[1:]))
            if h and len(h) > 7:
                y = resample_poly(x.astype(np.float32) / 32000, 2, 1); y = y / np.abs(y).max() * .9
                with torch.no_grad(): o = torch.sigmoid(kit(torch.from_numpy(y.astype(np.float32))[None].to(dev))[0, 0].float()).cpu().numpy()
                o = np.maximum.reduce([np.roll(o, k, 0) for k in range(-3, 4)]).max(1); there = np.mean([o[min(int(t * 100), len(o) - 1)] for t, _ in h]); chance = np.mean(o)
                if there > .5 and there > 1.3 * chance:
                    n['kits'] += 1; w = ('test' if f.name.startswith('test') else 'learn', 'drums'); box[w].append(((y * 32000).astype(np.int16), h, f.stem))
                    if len(box[w]) == 50: put(w)
                    continue
            n['drums or bends'] += 1; continue
        if len(q) < 4: n['too empty'] += 1; continue
        with torch.no_grad(): o = torch.sigmoid(ear(torch.from_numpy(x.astype(np.float32) / 32000)[None].to(dev))[0, 0].float()).cpu().numpy()
        o = np.maximum.reduce([np.roll(o, k, 0) for k in range(-3, 4)]); best = []
        for up in (0, -12, 12, -24, 24):
            v = [o[min(int(s * fps), len(o) - 1), k + up - ears.LOW] for s, _, k in q if s > 0 and 0 <= k + up - ears.LOW < ears.KEYS]; best.append(np.mean(v) if len(v) > .7 * len(q) and len(v) > 2 else 0)
        j = int(np.argmax(best)); j = j if best[j] > best[0] + .15 and best[j] > .35 else 0
        up = (0, -12, 12, -24, 24)[j]; by_chance = np.mean([o[min(int((s + d) % LONG * fps), len(o) - 1), min(max(k + up - ears.LOW, 0), ears.KEYS - 1)] for s, _, k in q if s > 0 for d in (.41, 1.17, 2.83)] or [1])
        if best[j] < (.12 if own else .3) or best[j] < 2.5 * by_chance: n['do not match'] += 1; continue
        n['moved'] += j > 0; n['kept'] += 1; scores.append(best[j]); w = ('test' if f.name.startswith('test') else 'learn', 'notes')
        box[w].append((x, [(round(s, 4), round(e, 4), k + up) for s, e, k in q], f.stem))
        if len(box[w]) == 50: put(w)
    for w in box:
        if box[w]: put(w)
    print(n, 'heard so far: %.2f' % np.mean(scores) if scores else ''); return n


if __name__ == '__main__' and sys.argv[1] == 'pair': pair(*sys.argv[2:7])
elif __name__ == '__main__' and sys.argv[1] == 'octaves': right_octaves(*sys.argv[2:])
elif __name__ == '__main__' and sys.argv[1] == 'left': left_out(*sys.argv[2:])
elif __name__ == '__main__':
    out = Path(sys.argv[1]); most = float(sys.argv[2]) * 1e9 if len(sys.argv) > 2 else SIZE; (out / 'sound').mkdir(parents=True, exist_ok=True); (out / 'midi').mkdir(exist_ok=True); line = Line(most); parts = midis = 0; last = t0 = time.time()
    try:
        with tarfile.open(fileobj=line, mode='r|gz', bufsize=1 << 20) as t:
            for m in t:
                k = NAME.match(m.name)
                if k and m.isfile() and m.size < 3e8:
                    d = t.extractfile(m).read(); name = f'{k[1]}-{k[2]}-{k[3] or k[4]}'
                    if k[4]: (out / 'midi' / (name + '.mid')).write_bytes(d); midis += 1
                    else:
                        try: p = piece(d, name)
                        except Exception as e: p = None; print('  not read', name, type(e).__name__, flush=True)
                        if p: np.savez_compressed(out / 'sound' / (name + '.part.npz'), x=p[0], at=p[1]); (out / 'sound' / (name + '.part.npz')).replace(out / 'sound' / (name + '.npz')); parts += 1
                if time.time() - last > 60: last = time.time(); print(f'{(last - t0) / 60:.0f} min, {line.n / 1e9:.1f} of {SIZE / 1e9:.0f} GB, {parts} parts, {midis} MIDI', flush=True)
                while shutil.disk_usage(out).free < FREE: print('  disk is filling up: waiting', flush=True); time.sleep(60)
    except (EOFError, tarfile.ReadError) as e: print('end:', type(e).__name__)
    print('done', parts, midis, f'{line.n / 1e9:.1f} GB')
