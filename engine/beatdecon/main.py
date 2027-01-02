"""The commands the plugin uses. Every answer is one line of JSON: {"share":..,"text":..}, then {"done":..} or {"error":..}."""
import json, os, shutil, sys, time, traceback
from pathlib import Path
import numpy as np
from . import audio, fetch
from .audio import SR, Problem

ORDER = ['kick', 'snare', 'hats', 'percussion', 'bass', 'guitar', 'piano', 'other', 'vocals']
DRUMS = ORDER[:4]


def tell(**k):
    sys.stdout.write(json.dumps(k, ensure_ascii=True) + '\n'); sys.stdout.flush()


def say(share, text): tell(share=round(float(share), 3), text=text)


def home():
    p = Path(os.environ.get('BEATDECON_SONGS') or Path.home() / 'Music' / 'Beat Deconstructor'); p.mkdir(parents=True, exist_ok=True); return p


def read(folder):
    try: return json.loads((Path(folder) / 'song.json').read_text('utf8'))
    except (OSError, ValueError): raise Problem('This is not a Beat Deconstructor song folder.')


def keep(folder, song):
    p = Path(folder) / 'song.json'; t = p.with_suffix('.part'); t.write_text(json.dumps(song, ensure_ascii=False, indent=1), 'utf8'); os.replace(t, p)


def stem(song, name): return audio.load(song['parts'][name]['stem'])


def line(part): return dict(single=part in ('bass', 'vocals'), low=36 if part == 'vocals' else 21, high=67 if part == 'bass' else 91 if part == 'vocals' else 108)


def told(part, heard):
    """What the other ears wrote down for a stem: {letter: notes as (start, end, pitch), or hits as (start, drum)}."""
    if part == 'drums': return dict(w=heard['song']['hits'], s=heard['drums']['hits'], d=heard['drums']['third'], m=heard['sister']['hits'])
    pick = lambda k: [q[:3] for q in heard[k]['notes'] if k == part or (32 <= q[3] < 40) == (part == 'bass')]
    return dict(w=pick('song'), s=pick(part), d=heard[part]['third'], m=pick('sister'))


def listen(part, x, sens, song, heard):
    """Notes of one part, mono. Bass and voice are one line."""
    from . import listen as ear
    if part == 'vocals' or not heard: n = ear.notes(x, sens, **line(part))       # the other ears were not tested on voices: there our own decides alone
    else: n = ear.notes_of_all('bass' if part == 'bass' else 'other', x, told(part, heard), sens, heard['accord'], heard['own'][part], **line(part))
    if part == 'bass': n = with_drums(n, song)
    return ear.tidy(n, song['bpm'], 0 if part == 'vocals' else song['steady'])


def ask(x, stems, four, parts, tick):
    """What all ears hear: YourMT3+ in the song and in each stem of `parts`, its sister in the song, dettato (third) and our own in each stem, and how far they agree."""
    from . import ymt
    parts = [p for p in parts if p in stems]; at = {p: stems[p].mean(1) for p in parts}; r = {}
    if not parts: return r
    for i, (k, v) in enumerate([*at.items(), ('song', x.mean(1))]): n, h = ymt.listen(v, SR, lambda q: tick(.6 * (i + q) / (len(at) + 1))); r[k] = dict(notes=n, hits=h)
    ymt.rest(); return with_the_rest(r, x.mean(1), at, four, tick)


def with_the_rest(r, x, at, four, tick=lambda v: None):
    """Adds what the sister of YourMT3+ hears in the song (x, mono), dettato and our own ear in the stems (`at`, mono), and how far all ears agree."""
    from . import ymt, det, listen as ear
    n, h = ymt.listen(x, SR, lambda q: tick(.6 + .2 * q), ymt.SISTER) if 'drums' in at else ([], []); ymt.rest(); r['sister'] = dict(notes=n, hits=h)        # only drums ask her
    for i, (k, v) in enumerate(at.items()): tick(.8 + .2 * i / len(at)); r[k]['third'] = (det.hits if k == 'drums' else det.notes)(v, SR)
    det.rest(); r['own'] = {k: ear.drums(v, four) if k == 'drums' else ear.notes(v, .5, **line(k)) for k, v in at.items()}; all_ = []
    for k in at:
        t = told(k, r)
        if k != 'drums': all_.append(ear.accord(r['own'][k], t)); continue
        for c in ear.NAMES: all_.append(ear.accord([q for q in r['own'][k][ear.GROUP[c]] if q['pitch'] == ear.NOTE[c]], {w: ear.by_drum(H, c) for w, H in t.items()}))
    r['accord'] = ear.overall(all_); return r


def drum_hits(stereo, four, sens, heard):
    from . import listen as ear
    return ear.drums_of_all(stereo.mean(1), four, told('drums', heard), sens, heard['accord'], heard['own']['drums']) if heard else ear.drums(stereo.mean(1), four, sens)


def with_drums(notes, song):
    """A low note has no sharp start of its own. In a beat it starts with a drum, so a drum within 45 ms says when.
    A kick also covers the start of the note played with it: there the note may seem up to 60 ms late."""
    hits = np.array(sorted(q['t'] for p in DRUMS for q in song['parts'].get(p, {}).get('notes', []) if q['sure'] >= .35))
    kicks = np.array(sorted(q['t'] for q in song['parts'].get('kick', {}).get('notes', []) if q['sure'] >= .35)); last = -1.
    for i, q in enumerate(notes):
        if len(hits):
            t = float(hits[np.abs(hits - q['t']).argmin()])
            k = kicks[(kicks < q['t']) & (kicks > q['t'] - .06)]
            under = len(k) > 0 and abs(t - q['t']) > .02
            if under: t = float(k[-1])
            if (under or abs(t - q['t']) < .045) and last < t < q['end'] - .04:
                if i and abs(notes[i - 1]['end'] - q['t']) < .05: notes[i - 1]['end'] = max(notes[i - 1]['t'] + .03, t)
                q['t'] = t
        last = q['t']
    return notes


def refresh(folder, song):
    """MIDI files, the parts with new sounds and the REAPER session, from what song.json says."""
    from . import midi, rpp, loops
    d = Path(folder); names = [p for p in ORDER if p in song['parts'] and song['parts'][p].get('midi', True)]; a, n = song.get('loop', (0, 4)); bar = 240 / song['bpm']; whole = np.ceil(song['seconds'] / bar - .02) * bar
    short = {p: loops.cut(song['parts'][p]['notes'], a * bar, (a + n) * bar) for p in names}; full = {p: song['parts'][p]['notes'] for p in names}
    for where, notes, long, key, tag in (('MIDI', full, whole, 'midi_file', ''), ('Loop', short, n * bar, 'loop_file', ' loop')):
        if not names: break
        (d / where).mkdir(exist_ok=True)
        for p in names: f = d / where / (file_name(song, p.capitalize() + tag) + '.mid'); midi.one(f, p, notes[p], song['bpm'], long); song['parts'][p][key] = str(f)
        f = d / where / (file_name(song, 'All parts' + tag) + '.mid'); midi.all_(f, notes, song['bpm'], long); song['all_' + key] = str(f)
    song['sections'] = loops.sections(song['parts'], song['seconds'], song['bpm']); rpp.write(d, song); keep(d, song)


def file_name(song, what):
    """The part comes first: a clip in FL Studio or Ableton shows only the first letters. Then tempo, key and the song."""
    t, _, span = song['title'].rpartition(' ') if song.get('start') or song.get('part') else (song['title'], '', ''); at = ' ' + span.split('-')[0].replace(':', '.') if span else ''
    return f"{what} {song['bpm']:g}bpm {song['key']} - {audio.safe_name(t, 36).strip()}{at}"


def renew(folder, song, part, x=None):
    from . import sounds
    q = song['parts'][part]; c = q.get('sound')
    if not c or not q['notes']: q.pop('new', None); return
    x = stem(song, part) if x is None else x; y, g = sounds.play(q['notes'], c, len(x), part, x)
    (Path(folder) / 'New sounds').mkdir(exist_ok=True); f = Path(folder) / 'New sounds' / f'{part.capitalize()} played.wav'
    audio.save(f, y); q['new'] = str(f); q['gain'] = round(float(g), 4)


def _sweep():
    """Removes half-made songs of a run that was stopped. Only folders with this program's own mark, whose run is over."""
    import ctypes
    for m in home().glob('*/working.tmp'):
        try:
            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(m.read_text())); code = ctypes.c_ulong(0)
            alive = bool(h) and ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code)) and code.value == 259
            if h: ctypes.windll.kernel32.CloseHandle(h)
            if not alive: shutil.rmtree(m.parent, ignore_errors=True)
        except (OSError, ValueError): pass


def moment(t):
    """'1:20', '80' or '80.5' in seconds."""
    try:
        v = [float(q) for q in str(t).replace(',', '.').split(':')]
        if len(v) > 3 or min(v) < 0: raise ValueError
        return sum(q * 60 ** i for i, q in enumerate(reversed(v)))
    except ValueError: raise Problem(f'"{t}" is not a time. Write it like 1:20.')


def options(a):
    """--from 1:20 --to 2:05 --parts kick=wm,bass=m --sens .5"""
    o = dict(zip(a[::2], a[1::2])); want = {p: 'wm' for p in ORDER}
    if o.get('--parts'):
        want = {k: v for k, v in (q.split('=') for q in o['--parts'].split(',') if '=' in q) if k in ORDER and v.strip('wm') == '' and v}
        if not want: raise Problem('Choose at least one track.')
    return moment(o.get('--from') or 0), moment(o['--to']) if o.get('--to') else None, want, float(o.get('--sens') or .5)


def look(source):
    """Name and length, before anything is downloaded."""
    kind = fetch.kind(source)
    if kind == 'spotify': say(.3, 'Reading the name from Spotify'); name = fetch.spotify_name(source); return dict(choose=fetch.candidates(name), name=name)
    if kind == 'file': n = audio.length(source); return dict(look=source, title=Path(source).stem, seconds=n, start=0)
    say(.3, 'Looking at the page'); info = fetch.page(source); return dict(look=source, title=info.get('title') or 'Song', seconds=float(info.get('duration') or 0), start=fetch.start_of(source))


def make(source, *rest):
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time(); start, stop, want, sens = options(rest); kind = fetch.kind(source); tmp = None; link = '' if kind == 'file' else source; took = {}
    if stop is not None and stop - start < 4: raise Problem('Choose at least 4 seconds.')
    if kind == 'spotify': return look(source)
    def lap(name): took[name] = round(time.time() - t0 - sum(took.values()), 1)
    try:
        if kind == 'media':
            say(.01, 'Looking at the page'); src, info, offset = fetch.download(source, lambda s, t: say(.02 + .08 * s, t), part=(start, stop) if start or stop else None); tmp = src.parent; title = info.get('title')
        else: src, title, offset = Path(source), Path(source).stem, 0.
        say(.1, 'Reading the sound'); x = audio.decode(src, start=max(0., start - offset), seconds=stop - start if stop else None)
    finally:
        if tmp: shutil.rmtree(tmp, ignore_errors=True)
    if len(x) < 4 * SR: raise Problem('This is shorter than 4 seconds.')
    if len(x) > fetch.LONGEST * SR: raise Problem('This is longer than 15 minutes. Choose a part of it.')
    if np.abs(x).max() < 1e-3: raise Problem('This is silent.')
    lap('reading'); from . import rhythm, split, sounds, loops, listen as ear
    notes_for = [p for p, v in want.items() if 'm' in v]; pool = ThreadPoolExecutor(4)
    tempo = pool.submit(lambda: rhythm.analyze_audio(audio.resample_poly(x.mean(1), 1, 2).astype(np.float32), song=False)); known = pool.submit(sounds.index) if notes_for else None      # meanwhile, on the processor
    d = None
    try:
        s = split.split(x, lambda v: say(.12 + .5 * v, 'Splitting the song')); lap('splitting')
        say(.62, 'Finding tempo, bar 1 and key'); r = tempo.result(); bar = 240 / r['bpm']; pad = (-r['t0']) % bar; pad = 0 if bar - pad < .02 or pad < .001 else pad; z = np.zeros((int(round(pad * SR)), 2), np.float32); full = int(round(np.ceil((len(z) + len(x)) / SR / bar - 1e-4) * bar * SR)); tail = np.zeros((max(0, full - len(z) - len(x)), 2), np.float32); shift = lambda v: np.concatenate([z, v, tail])
        x = shift(x); s = {k: shift(v) for k, v in s.items()}; lap('tempo')                          # bar 1 now sits on a bar line and the end too, like the MIDI
        _sweep(); part = f" {clock(start)}-{clock(start + (len(x) - len(z) - len(tail)) / SR)}" if start or stop else ''; base = audio.safe_name(title, 60) + part.replace(':', '.'); d = home() / base; n = 2
        while d.exists(): d = home() / f'{base} {n}'; n += 1
        (d / 'Stems').mkdir(parents=True); (d / 'working.tmp').write_text(str(os.getpid())); saves = [pool.submit(audio.save, d / 'Original.wav', x)]
        song = dict(title=(title or 'Song') + part, link=link, bpm=r['bpm'], key=r['key'], steady=r['steady'], seconds=round(len(x) / SR, 2), start=start, part=bool(part), parts={}, made=time.strftime('%Y-%m-%d %H:%M')); notes = {}
        four = ear.cut(s['drums']) if 'drums' in s and set(want) & set(DRUMS) else None; heard = ask(x, s, four, ['drums'] * bool(set(notes_for) & set(DRUMS)) + [p for p in notes_for if p not in DRUMS and p != 'vocals'], lambda v: say(.64 + .1 * v, 'Listening to the song')); lap('listening')
        if heard: (d / 'Working').mkdir(exist_ok=True); (d / 'Working' / 'heard.json').write_text(json.dumps(heard), 'utf8')
        if 'drums' in s and set(want) & set(DRUMS):
            say(.74, 'Splitting the drums'); whole = s.pop('drums'); (d / 'Working').mkdir(exist_ok=True); saves.append(pool.submit(audio.save, d / 'Working' / 'Drums.wav', whole)); hits = {k: ear.tidy(v, r['bpm'], r['steady'], True) for k, v in drum_hits(whole, four, sens, heard if 'drums' in heard else None).items()}; loud = np.sqrt(np.mean(whole ** 2)) + 1e-9
            for k, v in four.items():
                if hits[k] or np.sqrt(np.mean(v ** 2)) > .1 * loud: s[k] = v; notes[k] = hits[k] if 'm' in want.get(k, '') else []
        s.pop('drums', None); s = {p: s[p] for p in ORDER if p in s and p in want}; lap('drums')
        song['silent'] = [p for p in want if p not in s] if len(want) < len(ORDER) else []
        if not s: raise Problem('None of the chosen tracks plays in this part of the song.')
        for i, p in enumerate(s):
            wav, mid = 'w' in want[p], 'm' in want[p]; f = d / 'Stems' / (file_name(song, p.capitalize()) + '.wav') if wav else d / 'Working' / f'{p.capitalize()}.wav'; f.parent.mkdir(exist_ok=True); saves.append(pool.submit(audio.save, f, s[p]))
            if p not in DRUMS and mid: say(.78 + .012 * i, f'Writing the notes: {p}'); notes[p] = listen(p, s[p].mean(1), sens, song, heard)
            song['parts'][p] = dict(stem=str(f), notes=notes.get(p, []), sens=sens, wav=wav, midi=mid)
        from . import fx
        say(.88, 'Looking for samples and effects'); found, left, song['slides'] = fx.samples(s, {p: song['parts'][p]['notes'] for p in s}); song['samples'] = []
        for p in left: song['parts'][p]['notes'] = left[p]
        for i, q in enumerate(found):
            (d / 'Samples').mkdir(exist_ok=True); f = d / 'Samples' / f"{q['kind']} {1 + sum(z['kind'] == q['kind'] for z in found[:i])} at {clock(q['t']).replace(':', '.')} - {audio.safe_name(title, 36)}.wav"; audio.save(f, q['sound'])
            song['samples'].append(dict(name=f"{q['kind']} at {clock(q['t'])}", kind=q['kind'], part=q['part'], file=str(f), t=round(q['t'], 2), seconds=round(q['seconds'], 2), times=q['times']))
        ear.rest(); lap('notes'); song['loop'] = loops.find(x.mean(1), song['parts'], r['bpm']); [q.result() for q in saves]; keep(d, song)
        if known and not known.done(): say(.9, 'Listening to your sounds, first time only')
        known and known.result(); say(.9, 'Finding sounds'); list(pool.map(lambda p: match(d, song, p, x=s[p].mean(1)), [p for p in s if song['parts'][p]['notes'] and song['parts'][p]['midi']])); refresh(d, song); lap('sounds')
    except BaseException:
        if d and (d / 'working.tmp').exists(): pool.shutdown(True, cancel_futures=True); shutil.rmtree(d, ignore_errors=True)                  # only what this run made
        raise
    pool.shutdown(); (d / 'working.tmp').unlink(missing_ok=True); song['took'] = round(time.time() - t0); song['laps'] = took; keep(d, song); gone = [p.capitalize() for p in song['silent']]; return dict(folder=str(d), note=f"Done. Not in this part of the song: {', '.join(gone)}." if gone else '')


def clock(t): t = round(t); return f'{t // 60}:{t % 60:02d}'


def own_sound(folder, song, part, x):
    """The sample itself, cleaned by laying all its strokes on top of each other."""
    from . import own
    if part not in DRUMS: return []
    notes = song['parts'][part]['notes']
    if part == 'hats': closed = [q for q in notes if q['pitch'] == 42]; notes = closed if len(closed) > 3 else notes
    y, n = own.one_shot(x, notes)
    if y is None: return []
    d = Path(folder) / 'Own sounds'; d.mkdir(exist_ok=True); f = d / f'{part.capitalize()} from the song.wav'; audio.save(f, y)
    return [dict(name=f'The original {part} ({n} strokes cleaned)', match=99, path=str(f), link='', root=None, licence='Belongs to the song', use='no', author=song['title'])]


def match(folder, song, part, tick=lambda v: None, x=None):
    from . import sounds
    x = stem(song, part) if x is None else x
    q = song['parts'][part]; q['choices'] = own_sound(folder, song, part, x) + sounds.choices(x, q['notes'], part, tick)
    for c in sorted(q['choices'], key=lambda c: c['use'] == 'no'):        # the song's own sound is offered, not taken: it belongs to somebody
        try: q['sound'] = sounds.bring(c, Path(folder) / 'New sounds', part); renew(folder, song, part, x); return
        except (Problem, OSError): continue


def part_of(song, part):
    if part not in song['parts']: raise Problem('This song has no such part.')
    return song['parts'][part]


def notes_again(folder, part, sens):
    song = read(folder); q = part_of(song, part); sens = min(1., max(0., float(sens))); say(.2, 'Writing the notes')
    if not q.get('midi', True): raise Problem('This track was made without MIDI.')
    w = Path(folder) / 'Working' / 'heard.json'; kit = next((f for f in (w.with_name('Drums.wav'), Path(folder) / 'Stems' / 'Drums.wav') if f.is_file()), None); x = audio.load(kit)[:, None] if kit else None
    four = {p: stem(song, p)[:, None] if p in song['parts'] else x for p in DRUMS} if kit else None
    try: heard = json.loads(w.read_text('utf8'))
    except (OSError, ValueError): heard = None                            # our own ear alone
    if heard and 'sister' not in heard:                                    # a song of 3.0.0, which had fewer ears
        at = {k: x[:, 0] if k == 'drums' else stem(song, k) for k in heard if k not in ('song', 'own', 'accord') and (kit if k == 'drums' else k in song['parts'])}; heard = with_the_rest(heard, audio.load(Path(folder) / 'Original.wav'), at, four) if part in at or part in DRUMS and kit else None
        if heard: w.write_text(json.dumps(heard), 'utf8')
    if part in DRUMS:
        from . import listen as ear
        if not kit: raise Problem('The drum stem of this song is missing.')
        q['notes'] = drum_hits(x, four, sens, heard)[part]; q['notes'] = ear.tidy(q['notes'], song['bpm'], song['steady'], True)
    else:
        from . import fx
        q['notes'] = fx.without(listen(part, stem(song, part), sens, song, heard), song.get('slides', {}).get(part, []))
    q['sens'] = sens; say(.7, 'Playing them'); renew(folder, song, part); refresh(folder, song); return dict(folder=str(folder))


def use(folder, part, what):
    """what: the number of a choice, a file, or the link of a sound."""
    from . import sounds
    song = read(folder); q = part_of(song, part); say(.3, 'Fetching the sound')
    if what.isdigit() and int(what) < len(q.get('choices', [])): c = q['choices'][int(what)]
    elif os.path.isfile(what): c = dict(name=Path(what).stem, path=what, link='', root=None, licence='Your own file', use='own', author='', match=0)
    else: fetch.kind(what); c = dict(name='', path='', link=what, root=None, licence='', use='no', author='', match=0)
    q['sound'] = sounds.bring(c, Path(folder) / 'New sounds', part); say(.7, 'Playing the part'); renew(folder, song, part); refresh(folder, song); return dict(folder=str(folder))


def main(argv):
    try:
        for s in (sys.stdout, sys.stderr): s.reconfigure(encoding='utf8')
        name, *a = argv or ['']; from . import pace; pace.gently()
        if name == 'make': r = make(*a)
        elif name == 'look': r = look(a[0])
        elif name == 'notes': r = notes_again(*a[:3])
        elif name == 'use': r = use(*a[:3])
        elif name == 'sounds': from . import sounds; r = dict(sounds=len(sounds.index(lambda v: say(v, 'Listening to your sounds'))))
        elif name == 'check': r = check()
        elif name == 'shrink': from . import ymt; ymt.shrink(a[0]); r = {}                    # Setup only
        else: raise Problem('Commands: look <link or file>, make <link or file> [--from 1:20 --to 2:05 --parts kick=wm,bass=m], notes <song> <part> <0..1>, use <song> <part> <number, file or link>, sounds, check')
        tell(done=r); return 0
    except Problem as e: tell(error=str(e)); return 1
    except Exception as e:
        log = audio.ENGINE / 'last error.txt'; log.write_text(traceback.format_exc(), 'utf8'); tell(error=f'Something went wrong ({type(e).__name__}). Details are in {log}'); return 2


def check():
    import torch                                                        # noqa: F401
    from . import listen, split, ymt, det
    import dettato, soxr                                                # noqa: F401
    for f in (split.MODEL, ymt.FILE, ymt.SISTER, listen.FOLDER / 'judge.json', *(det.HOME / f for f in det.FILES)):
        if not f.is_file(): raise Problem(f'The file {f} is missing.')
    for n in ('notes', 'drums', 'cut'):
        if not (listen.FOLDER / f'{n}.npz').is_file(): raise Problem(f'The file {listen.FOLDER / n}.npz is missing.')
    return dict(ytdlp=audio.tool('yt-dlp'), ffmpeg=audio.tool('ffmpeg'), songs=str(home()), card=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none, the processor does the work')
