"""Finds sounds that resemble the ones in the song: in the user's folders, and in a list of free ones on the net."""
import csv, datetime, hashlib, json, os, re, shutil, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from . import fetch
from .audio import ENGINE, SR, Problem, load, safe_name, save
from .notes import track

HERE = Path(__file__).parent
DRUMS = ('kick', 'snare', 'hats', 'percussion')
CUTS = [0, .012, .035, .08, .16, .32, .7]
_edges = np.geomspace(35, 16000, 25)


def trim(x, longest=6.):
    top = np.abs(x).max(initial=0)
    if top < 1e-3: return None
    a = max(0, int(np.argmax(np.abs(x) > .04 * top)) - 40); return x[a:a + int(longest * SR)] / top


def measure(x, kind):
    """Shape of a one-shot: colour over time, how it dies away, and its note."""
    x = trim(x)
    if x is None or len(x) < 400: return None
    y = np.pad(x, (0, max(0, int(.8 * SR) - len(x)))); rows = []
    for a, b in zip(CUTS, CUTS[1:]):
        s = y[int(a * SR):int(b * SR)]; n = max(4096, 1 << int(np.ceil(np.log2(len(s))))); p = np.abs(np.fft.rfft(s * np.hanning(len(s) + 2)[1:-1], n)) ** 2 / len(s)
        c = np.concatenate([[0], np.cumsum(p)]); i = np.clip((_edges * n / SR).astype(int), 0, len(p)); rows.append(c[np.maximum(i[1:], i[:-1] + 1)] - c[i[:-1]])
    m = np.array(rows); m = 10 * np.log10(m / m.sum(1).max() + 1e-6)
    e = np.array([np.sqrt(np.mean(y[int(a * SR):int(b * SR)] ** 2)) for a, b in zip(CUTS, CUTS[1:])]); e = 20 * np.log10(e / e.max() + 1e-4)
    out = dict(colour=[round(float(v), 1) for v in np.maximum(m, -50).ravel()], fade=[round(float(v), 1) for v in np.maximum(e, -60)], seconds=round(len(x) / SR, 2))
    if kind in ('tonal', 'bass'):
        t, p, c, r = track(x[:int(1.5 * SR)], 30, 1400); ok = (c > .8) & (r > .1 * r.max())
        if ok.sum() < 8 or np.percentile(p[ok], 80) - np.percentile(p[ok], 20) > .7: return None     # no steady note: a chord, a noise or a phrase
        out['root'] = round(float(np.median(p[ok])), 2)
    return out


def distance(a, b, kind):
    """0 is the same, about 100 is unrelated."""
    A, B = (np.array(q['colour']).reshape(6, -1) for q in (a, b)); w = np.array([1.2, 1.4, 1.2, 1., .7, .4])[:, None]
    if 'root' in a and 'root' in b:                                 # compare the sound, not the note
        k = int(round((a['root'] - b['root']) / 12 * np.log(2) / np.log(_edges[1] / _edges[0])))
        if k: B = np.roll(B, k, 1); B[:, :k] = -50 if k > 0 else B[:, :k]
    loud = np.maximum(A, B) > -40; d = np.sqrt((w * loud * (A - B) ** 2).sum() / (w * loud).sum())
    f = np.sqrt(np.mean((np.array(a['fade'])[1:5] - np.array(b['fade'])[1:5]) ** 2)); d = d + .5 * f
    if 'root' in a and 'root' in b: d += max(0, abs(a['root'] - b['root']) - 5) * .5
    return float(d)


def kind_of(path):
    n, d = path.stem.lower(), '/'.join(path.parts[-4:-1]).lower(); s = n + ' ' + d
    if re.search(r'loop|recorded|rendered|sliced|vocal|\bfx\b|sfx|acapella|break|\d{2,3} ?bpm', s): return None
    if re.search(r'kick|\bbd|bass ?drum', n): return 'kick'
    if re.search(r'snare|snr|clap|\bsd\b|rim|snap', n): return 'snare'
    if re.search(r'hat|hh|\bch\b|\boh\b|shak', n): return 'hats'
    if re.search(r'tom|perc|conga|bongo|cowb|clav|tamb|crash|ride|cymb|splash', n): return 'percussion'
    if re.search(r'808|\bsub|bass', n): return 'bass'
    for word, k in (('kick', 'kick'), ('snare', 'snare'), ('clap', 'snare'), ('hat', 'hats'), ('perc', 'percussion'), ('tom', 'percussion'), ('cymbal', 'percussion'), ('808', 'bass'), ('bass', 'bass')):
        if word in d: return k
    if re.search(r'drum|kit', d): return None
    return 'tonal' if re.search(r'instrument|piano|guitar|string|pad|synth|key|pluck|lead|bell|shape|hq|one.?shot|sax|organ|melod', s) else None


def folders():
    """engine/sound folders.txt: one folder per line. FL Studio's own packs are always looked at."""
    note = ENGINE / 'sound folders.txt'
    mine = [l.strip() for l in note.read_text('utf-8-sig').splitlines() if l.strip() and not l.startswith('#')] if note.is_file() else []
    fl = sorted(Path(os.environ.get('ProgramFiles', 'C:/Program Files')).glob('Image-Line/FL Studio*/Data/Patches/Packs'))
    return [Path(p) for p in mine] + fl


def index(say=lambda s: None):
    """Measures every one-shot once. Later starts only look at new files."""
    keep = ENGINE / 'my sounds.json'; old = {}
    if keep.is_file():
        try: old = json.loads(keep.read_text('utf8'))
        except ValueError: pass
    todo, now = [], {}
    for f in folders():
        for p in f.rglob('*') if f.is_dir() else ():
            if p.suffix.lower() not in ('.wav', '.flac', '.aif', '.aiff', '.mp3', '.ogg'): continue
            k = kind_of(p); size = p.stat().st_size
            if not k or size > 6_000_000: continue
            key = f'{p}|{size}'
            if key in old: now[key] = old[key]
            else: todo.append((key, p, k))
    def work(j):
        try: return j[0], (lambda m: m and dict(m, kind=j[2], path=str(j[1]), name=j[1].stem))(measure(load(j[1]), j[2]))
        except Exception: return j[0], None
    with ThreadPoolExecutor(4) as ex:
        for n, (k, m) in enumerate(ex.map(work, todo)):
            now[k] = m
            if n % 50 == 0: say(n / len(todo))
    if todo or len(now) != len(old): keep.write_text(json.dumps(now), 'utf8')
    return [m for m in now.values() if m]


def example(x, notes, part):
    """The clearest single note of a part, cut out of its stem, and its note number."""
    if not notes: return None, None
    closed = [q for q in notes if q['pitch'] == 42]
    if part == 'hats' and len(closed) > len(notes) / 2: notes = closed          # the usual hat, not the rare open one
    best = None; long = .7 if part in DRUMS else 1.2
    for i, q in enumerate(notes):
        nxt = min((p['t'] for p in notes[i + 1:i + 8] if p['t'] > q['t'] + .02), default=q['t'] + long); room = min(nxt - q['t'], long)
        with_it = sum(abs(p['t'] - q['t']) < .03 or p['t'] < q['t'] < p['end'] - .05 for p in notes[max(0, i - 8):i + 8]) - 1 if part not in DRUMS else 0
        v = q['sure'] + q['vel'] / 127 + 1.5 * room / long - .5 * with_it
        if best is None or v > best[0]: best = (v, q, room)
    _, q, room = best; a = max(0, int((q['t'] - .003) * SR)); s = x[a:a + int(max(.08, room) * SR)].copy()
    n = min(len(s), 400); s[-n:] *= np.linspace(1, 0, n); return s, q['pitch']


def choices(x, notes, part, say=lambda s: None, count=8):
    """Nearest sounds, own and free ones mixed, best first."""
    if not notes: return []
    s, pitch = example(x, notes, part); kind = part if part in DRUMS or part == 'bass' else 'tonal'; me = measure(s, 'drum')
    if not me:                                         # too quiet or too short to measure: a usual sound of that kind, so that no MIDI stays without one
        usual = [c for c in json.loads((HERE / 'catalogue.json').read_text('utf8')) if c['kind'] == ('tonal' if kind == 'bass' else kind)]; me = {k: v for k, v in usual[len(usual) // 2].items() if k in ('colour', 'fade', 'seconds')}
    if kind in ('bass', 'tonal'): me['root'] = pitch
    pool = index(say) + json.loads((HERE / 'catalogue.json').read_text('utf8')); found = []
    for c in pool:
        if c['kind'] == kind or kind == 'bass' and c['kind'] == 'tonal' and c.get('root', 99) < 50:
            if kind in ('bass', 'tonal') and 'root' not in c: continue
            found.append((distance(me, c, kind), c))
    found.sort(key=lambda f: f[0]); out, names = [], {}
    net = 0
    for d, c in found:
        base = re.sub(r'[\d#_ ]+(ogg)?$', '', c['name'].split(':')[0].lower())
        if names.get(base, 0) >= 2: continue
        if 'link' not in c and len(out) - net >= count - 3 or 'link' in c and net >= 3: continue        # always a few from the net
        names[base] = names.get(base, 0) + 1; net += 'link' in c
        out.append(dict(name=c['name'], match=int(round(100 * np.exp(-d / 28))), path=c.get('path', ''), link=c.get('link', ''), root=c.get('root'), licence=c.get('licence', 'Your own library'), use=c.get('use', 'own'), author=c.get('author', '')))
        if len(out) >= count: break
    return out


def bring(choice, folder, part):
    """Copies or fetches the chosen sound into the song's folder and returns it as a clean WAV with its note."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); tmp = None; choice = dict(choice)
    try:
        if choice.get('path'): src = choice['path']
        elif choice['link'].startswith('https://raw.githubusercontent.com/sgossner/VCSL/'):
            tmp = folder / 'fetch.part'
            try: tmp.write_bytes(urllib.request.urlopen(choice['link'], timeout=60).read())
            except OSError: raise Problem('The free sound could not be fetched. Is there internet?')
            src = tmp
        else:
            if fetch.kind(choice['link']) != 'media': raise Problem('Use the link of a sound on Freesound, YouTube or SoundCloud.')
            src, info, _ = fetch.download(choice['link'], longest=60); use, words = fetch.licence(info); tmp = src.parent
            choice.update(name=info.get('title') or 'Sound', use=use, licence=words, author=info.get('uploader') or '')
        x = trim(load(src), 8.)
        if x is None: raise Problem('This sound is silent.')
    finally:
        if tmp is not None: shutil.rmtree(tmp, ignore_errors=True) if Path(tmp).is_dir() else Path(tmp).unlink(missing_ok=True)
    if choice.get('root') is None and part not in DRUMS:
        m = measure(x, 'tonal')
        if not m: raise Problem('This sound has no clear note, so it cannot play a melody. Choose a single note.')
        choice['root'] = m['root']
    mark = 'NOT CLEARED ' if choice['use'] == 'no' else ''
    path = folder / f"{part.capitalize()} - {mark}{safe_name(choice['name'], 50)}.wav"; n = min(len(x), 300); x = x.copy(); x[-n:] *= np.linspace(1, 0, n)
    save(path, x * .9); choice['file'] = str(path); _remember(folder, choice, part); return choice


def _remember(folder, c, part):
    book = folder / 'Sources.csv'; new = not book.exists(); safe = lambda v: "'" + v if v[:1] in ('=', '+', '-', '@') else v
    try:
        with open(book, 'a', encoding='utf-8-sig' if new else 'utf-8', newline='') as f:
            w = csv.writer(f, delimiter=';')
            if new: w.writerow(['Date', 'Part', 'File', 'Name', 'Author', 'Licence', 'From'])
            w.writerow([datetime.date.today().isoformat(), part] + [safe(str(v)) for v in (Path(c['file']).name, c['name'], c['author'], c['licence'], c['link'] or c['path'])])
    except PermissionError: pass                                       # open in Excel


def play(notes, choice, n, part, like):
    """The part played with the new sound, as loud as the stem it replaces."""
    x = load(choice['file']); y = np.zeros(n + SR, np.float32); cache = {}
    for i, q in enumerate(notes):
        if part in DRUMS: s = x
        else:
            r = 2 ** ((q['pitch'] - choice['root']) / 12)
            if q['pitch'] not in cache: cache[q['pitch']] = np.interp(np.arange(0, len(x) - 1, r), np.arange(len(x)), x).astype(np.float32)
            s = cache[q['pitch']][:int((q['end'] - q['t'] + .06) * SR)].copy(); k = min(len(s), int(.05 * SR)); s[-k:] *= np.linspace(1, 0, k) if k else 1
        if part == 'hats' or part in ('bass', 'kick'):                 # these stop when the next one starts
            nxt = notes[i + 1]['t'] if i + 1 < len(notes) else 1e9; k = int((nxt - q['t']) * SR)
            if 0 < k < len(s): s = s[:k].copy(); f = min(k, 200); s[-f:] *= np.linspace(1, 0, f)
        a = int(q['t'] * SR); s = s[:max(0, len(y) - a)]; y[a:a + len(s)] += s * (.05 + .95 * (q['vel'] - 1) / 126)
    y = y[:n]; rms = lambda v: float(np.sqrt(np.mean(v ** 2))) + 1e-9
    g = rms(like) / rms(y); top = np.abs(y).max(initial=0) * g
    return y * (g if top < .98 else .98 / (top / g)), g
