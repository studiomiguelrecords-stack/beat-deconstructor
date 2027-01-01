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


def stem(folder, name): return audio.load(Path(folder) / 'Stems' / f'{name.capitalize()}.wav')


def listen(part, x, sens, bpm=None):
    from . import notes
    if part == 'bass': return notes.line(x, 27, 330, sens)
    if part == 'vocals': return notes.line(x, 75, 900, sens, .08)
    return notes.chords(x, sens, bpm=bpm)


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


def drum_notes(stereo, sens, bpm=None, an=None):
    from . import drums
    an = an or drums.analyse(stereo); out = {g: [] for g in DRUMS}
    for g in DRUMS:
        s = sens.get(g, .5) if isinstance(sens, dict) else sens
        out[g] = [q for q in drums.hits(an, s, bpm) if drums.GROUP[q.pop('c')] == g]
    return an, out


def refresh(folder, song):
    """MIDI files, the parts with new sounds and the REAPER session, from what song.json says."""
    from . import midi, rpp, loops
    d = Path(folder); (d / 'MIDI').mkdir(exist_ok=True); names = [p for p in ORDER if p in song['parts']]
    for p in names: midi.write(d / 'MIDI' / f'{p.capitalize()}.mid', {p.capitalize(): song['parts'][p]['notes']}, song['bpm'])
    midi.write(d / 'MIDI' / 'All parts.mid', {p.capitalize(): song['parts'][p]['notes'] for p in names}, song['bpm'])
    a, n = song.get('loop', (0, 4)); bar = 240 / song['bpm']; (d / 'Loop').mkdir(exist_ok=True)           # the heart of the beat, ready to loop
    short = {p: loops.cut(song['parts'][p]['notes'], a * bar, (a + n) * bar) for p in names}
    for p in names: midi.write(d / 'Loop' / f'{p.capitalize()}.mid', {p.capitalize(): short[p]}, song['bpm'])
    midi.write(d / 'Loop' / 'All parts.mid', {p.capitalize(): short[p] for p in names}, song['bpm'])
    song['sections'] = loops.sections(song['parts'], song['seconds'], song['bpm']); rpp.write(d, song); keep(d, song)


def renew(folder, song, part):
    from . import sounds
    q = song['parts'][part]; c = q.get('sound')
    if not c or not q['notes']: q.pop('new', None); return
    x = stem(folder, part); y, g = sounds.play(q['notes'], c, len(x), part, x)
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


def make(source, sens=.5):
    t0 = time.time(); kind = fetch.kind(source); tmp = None; link = '' if kind == 'file' else source
    if kind == 'spotify':
        say(.02, 'Reading the name from Spotify'); name = fetch.spotify_name(source)
        return dict(choose=fetch.candidates(name), name=name)
    try:
        if kind == 'media':
            say(.01, 'Looking at the page'); src, info = fetch.download(source, lambda s, t: say(.02 + .08 * s, t)); tmp = src.parent; title = info.get('title')
        else: src, title = Path(source), Path(source).stem
        say(.1, 'Reading the sound'); x = audio.decode(src)
    finally:
        if tmp: shutil.rmtree(tmp, ignore_errors=True)
    if len(x) < 4 * SR: raise Problem('This is shorter than 4 seconds.')
    if len(x) > fetch.LONGEST * SR: raise Problem('This is longer than 15 minutes. Use one song.')
    if np.abs(x).max() < 1e-3: raise Problem('This is silent.')
    from . import rhythm, split, drums, sounds, loops
    say(.11, 'Finding tempo, bar 1 and key'); r = rhythm.analyze_audio(audio.resample_poly(x.mean(1), 1, 2).astype(np.float32))
    bar = 240 / r['bpm']; pad = (-r['t0']) % bar; pad = 0 if bar - pad < .02 or pad < .001 else pad
    x = np.concatenate([np.zeros((int(round(pad * SR)), 2), np.float32), x])                   # bar 1 now sits on a bar line
    _sweep(); base = audio.safe_name(title); d = home() / base; n = 2
    while d.exists(): d = home() / f'{base} {n}'; n += 1
    (d / 'Stems').mkdir(parents=True); (d / 'working.tmp').write_text(str(os.getpid()))
    try:
        audio.save(d / 'Original.wav', x)
        s = split.split(x, lambda v: say(.13 + .57 * v, 'Splitting the song'))
        song = dict(title=title, link=link, bpm=r['bpm'], key=r['key'], steady=r['steady'], seconds=round(len(x) / SR, 2), parts={}, made=time.strftime('%Y-%m-%d %H:%M'))
        notes = {}
        if 'drums' in s:
            say(.71, 'Splitting the drums'); audio.save(d / 'Stems' / 'Drums.wav', s['drums']); an, notes = drum_notes(s['drums'], sens, r['bpm']); four = drums.stems(an, s.pop('drums'))
            s.update({k: v for k, v in four.items() if notes[k] or k == 'percussion' and np.sqrt(np.mean(v ** 2)) > .1 * np.sqrt(np.mean(sum(four.values()) ** 2))})
        for i, p in enumerate([p for p in ORDER if p in s]):
            say(.75 + .02 * i, f'Writing the notes: {p}'); audio.save(d / 'Stems' / f'{p.capitalize()}.wav', s[p])
            song['parts'][p] = dict(stem=str(d / 'Stems' / f'{p.capitalize()}.wav'), notes=notes[p] if p in DRUMS else listen(p, s[p].mean(1), sens, r['bpm']), sens=sens)
            if p == 'bass': with_drums(song['parts'][p]['notes'], song)
        song['loop'] = loops.find(x.mean(1), song['parts'], r['bpm']); keep(d, song)
        for i, p in enumerate([p for p in ORDER if p in s and p != 'vocals']):
            say(.92 + .008 * i, f'Finding sounds: {p}'); match(d, song, p, lambda v: say(.92, f'Listening to your sounds, first time only: {int(100 * v)} %'))
        refresh(d, song)
    except BaseException:
        if (d / 'working.tmp').exists(): shutil.rmtree(d, ignore_errors=True)                  # only what this run made
        raise
    (d / 'working.tmp').unlink(missing_ok=True); song['took'] = round(time.time() - t0); keep(d, song); return dict(folder=str(d))


def own_sound(folder, song, part):
    """The sample itself, cleaned by laying all its strokes on top of each other."""
    from . import own
    if part not in DRUMS: return []
    notes = song['parts'][part]['notes']
    if part == 'hats': closed = [q for q in notes if q['pitch'] == 42]; notes = closed if len(closed) > 3 else notes
    y, n = own.one_shot(stem(folder, part), notes)
    if y is None: return []
    d = Path(folder) / 'Own sounds'; d.mkdir(exist_ok=True); f = d / f'{part.capitalize()} from the song.wav'; audio.save(f, y)
    return [dict(name=f'The original {part} ({n} strokes cleaned)', match=99, path=str(f), link='', root=None, licence='Belongs to the song', use='no', author=song['title'])]


def match(folder, song, part, tick=lambda v: None):
    from . import sounds
    q = song['parts'][part]; q['choices'] = own_sound(folder, song, part) + sounds.choices(stem(folder, part), q['notes'], part, tick)
    for c in sorted(q['choices'], key=lambda c: c['use'] == 'no'):        # the song's own sound is offered, not taken: it belongs to somebody
        try: q['sound'] = sounds.bring(c, Path(folder) / 'New sounds', part); renew(folder, song, part); return
        except (Problem, OSError): continue


def part_of(song, part):
    if part not in song['parts']: raise Problem('This song has no such part.')
    return song['parts'][part]


def notes_again(folder, part, sens):
    song = read(folder); q = part_of(song, part); sens = min(1., max(0., float(sens))); say(.2, 'Writing the notes')
    if part in DRUMS: q['notes'] = drum_notes(audio.decode(Path(folder) / 'Stems' / 'Drums.wav'), sens, song['bpm'])[1][part]
    else: q['notes'] = listen(part, stem(folder, part), sens, song['bpm'])
    if part == 'bass': with_drums(q['notes'], song)
    q['sens'] = sens; say(.7, 'Playing them'); renew(folder, song, part); refresh(folder, song); return dict(folder=str(folder))


def use(folder, part, what):
    """what: the number of a choice, a file, or the link of a sound."""
    from . import sounds
    song = read(folder); q = part_of(song, part); say(.3, 'Fetching the sound')
    if part == 'vocals': raise Problem('The voice keeps its own sound.')
    if what.isdigit() and int(what) < len(q.get('choices', [])): c = q['choices'][int(what)]
    elif os.path.isfile(what): c = dict(name=Path(what).stem, path=what, link='', root=None, licence='Your own file', use='own', author='', match=0)
    else: fetch.kind(what); c = dict(name='', path='', link=what, root=None, licence='', use='no', author='', match=0)
    q['sound'] = sounds.bring(c, Path(folder) / 'New sounds', part); say(.7, 'Playing the part'); renew(folder, song, part); refresh(folder, song); return dict(folder=str(folder))


def main(argv):
    try:
        for s in (sys.stdout, sys.stderr): s.reconfigure(encoding='utf8')
        name, *a = argv or ['']
        if name == 'make': r = make(*a[:1], *(float(v) for v in a[1:2]))
        elif name == 'notes': r = notes_again(*a[:3])
        elif name == 'use': r = use(*a[:3])
        elif name == 'sounds': from . import sounds; r = dict(sounds=len(sounds.index(lambda v: say(v, 'Listening to your sounds'))))
        elif name == 'check': r = check()
        else: raise Problem('Commands: make <link or file>, notes <song> <part> <0..1>, use <song> <part> <number, file or link>, sounds, check')
        tell(done=r); return 0
    except Problem as e: tell(error=str(e)); return 1
    except Exception as e:
        log = audio.ENGINE / 'last error.txt'; log.write_text(traceback.format_exc(), 'utf8'); tell(error=f'Something went wrong ({type(e).__name__}). Details are in {log}'); return 2


def check():
    import torch, onnxruntime                                           # noqa: F401
    from . import judge, split
    if not split.MODEL.is_file(): raise Problem(f'The file {split.MODEL} is missing.')
    if not (judge.ready('notes') and judge.ready('drums')): raise Problem(f'The file {judge.FILE} is missing.')
    return dict(ytdlp=audio.tool('yt-dlp'), ffmpeg=audio.tool('ffmpeg'), songs=str(home()), card=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none, the processor does the work')
