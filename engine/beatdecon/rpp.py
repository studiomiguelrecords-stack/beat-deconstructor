"""The REAPER session: MIDI with a sampler per part, and the original stems underneath, muted."""
import base64, struct, uuid
from pathlib import Path
from .audio import safe_name
from .midi import PPQ, events

COLOUR = dict(kick=(214, 92, 80), snare=(222, 150, 60), hats=(214, 200, 80), percussion=(150, 190, 80), bass=(90, 130, 220), guitar=(170, 120, 80), piano=(120, 180, 200), other=(150, 110, 210), vocals=(214, 92, 150))
SOFT = .05                                                     # gain at the lowest velocity; sounds.play does the same


def sampler(path, root=None, single=False):
    """ReaSamplOmatic5000 with one sound. root: the note it was recorded at; without it every note plays the sound as it is.
    single: a new note stops the one before."""
    lo = .06875 if root is None else (80 - root) / 160
    d = struct.pack('<16d', 1, .5, SOFT, 0, 1, lo, lo + .8, 0, 0. if single else 4 / 9, .0005, .0005 if root is None else .02, float(root is not None), 0, 0, 1, .5) + struct.pack('<i', 1 if root is None else 2)
    tail = bytes.fromhex('0000000000000000000000000000f03f40000000555555555555c53fffffffff080402814020803f000000000000f03f'
                         '000000000000f03f0000000000000000000000000000000000000000000000000000000000000000cea421211a65903f'
                         '000000000000f03ffca9f1d24d62303f000000000000000000000000000000000000000000000000')     # the rest as REAPER 7.43 writes it
    body = str(path).replace('\\', '/').encode('utf8') + b'\0' + d + tail
    head = bytes.fromhex('6d6f7372ee5eedfe' '00000000' '02000000' '01000000' '00000000' '02000000' '00000000') + struct.pack('<i', len(body)) + bytes.fromhex('0100000000001000')
    rows = [body[i:i + 96] for i in range(0, len(body), 96)]
    return [base64.b64encode(b).decode() for b in [head] + rows + [bytes.fromhex('000010000000')]]


def guid(): return '{' + str(uuid.uuid4()).upper() + '}'
def quote(t): t = str(t).replace('\n', ' ').replace('"', "'"); return f'"{t}"'
def colour(c): return 0x1000000 | c[0] | c[1] << 8 | c[2] << 16


def write(folder, song):
    folder = Path(folder); L = ['<REAPER_PROJECT 0.1 "7.0/win64" 0', '  RIPPLE 0', '  AUTOXFADE 129', '  PANLAW 1', '  SAMPLERATE 44100 0 0', f"  TEMPO {song['bpm']} 4 4", '  TIMEMODE 1 5 -1 30 0 0 -1']
    L += [f'  MARKER {i + 1} {t} {quote(n)} 0' for i, (t, n) in enumerate(song.get('sections', []))]
    if 'loop' in song: bar = 240 / song['bpm']; L.insert(6, f"  SELECTION {song['loop'][0] * bar:.6f} {(song['loop'][0] + song['loop'][1]) * bar:.6f}")
    end = song['seconds']; rel = lambda p: str(Path(p).relative_to(folder)) if Path(p).is_relative_to(folder) else str(p)

    def track(name, col, bus, items=(), vol=1., mute=0, fx=None):
        L.extend([f'  <TRACK {guid()}', f'    NAME {quote(name)}', f'    PEAKCOL {colour(col)}', f'    VOLPAN {vol:.6f} 0 -1 -1 1', f'    MUTESOLO {mute} 0 0', f'    ISBUS {bus}', '    NCHAN 2'])
        if fx:
            L.extend(['    <FXCHAIN', '      SHOW 0', '      LASTSEL 0', '      DOCKED 0', '      BYPASS 0 0 0', '      <VST "VSTi: ReaSamplOmatic5000 (Cockos)" reasamplomatic.dll 0 "" 1920167789<56535472736F6D72656173616D706C6F> ""'])
            L.extend('        ' + r for r in fx); L.extend(['      >', f'      FXID {guid()}', '      WAK 0 0', '    >'])
        for it in items: L.extend('    ' + r for r in it)
        L.append('  >')

    def head(name): return ['<ITEM', '  POSITION 0', '  SNAPOFFS 0', f'  LENGTH {end}', '  LOOP 0', '  ALLTAKES 0', f'  IGUID {guid()}', f'  NAME {quote(name)}', '  VOLPAN 1 0 1 -1', '  SOFFS 0', '  PLAYRATE 1 1 0 -1 0 0.0025', '  CHANMODE 0', f'  GUID {guid()}']
    def wave(name, path): return head(name) + ['  <SOURCE WAVE', f'    FILE {quote(rel(path))}', '  >', '>']

    def notes(name, ns):
        rows, now = [], 0; last = int(end * song['bpm'] / 60 * PPQ)
        for a, on, ch, p, v in events(ns, song['bpm']):
            a = min(a, last); rows.append(f"    E {a - now} {(0x90 if on else 0x80) + ch:02x} {p:02x} {v:02x}"); now = a
        return head(name) + ['  <SOURCE MIDI', f'    HASDATA 1 {PPQ} QN', '    CCINTERP 32', f'    POOLEDEVTS {guid()}'] + rows + [f'    E {max(0, last - now)} b0 7b 00', f"    IGNTEMPO 1 {song['bpm']} 4 4", '  >', '>']

    parts = song['parts']; mine = [p for p in COLOUR if p in parts and p != 'vocals']
    track('NEW BEAT', (150, 150, 158), '1 1')
    for i, p in enumerate(mine):
        q = parts[p]; c = q.get('sound'); name = p.capitalize() + (f": {c['name'][:40]}" if c else '') + (' (NOT CLEARED)' if c and c['use'] == 'no' else '')
        track(name, COLOUR[p], '2 -1' if i == len(mine) - 1 else '0 0', [notes(p.capitalize(), q['notes'])], vol=.9 * q.get('gain', 1.), fx=c and sampler(c['file'], c['root'] if p not in ('kick', 'snare', 'hats', 'percussion') else None, p in ('kick', 'hats', 'bass')))
    if 'vocals' in parts:
        track('Vocals', COLOUR['vocals'], '0 0', [wave('Vocals', parts['vocals']['stem'])])
        track('Vocals melody (MIDI)', COLOUR['vocals'], '0 0', [notes('Vocals melody', parts['vocals']['notes'])], mute=1)
    track('ORIGINAL STEMS (muted)', (110, 110, 110), '1 1', mute=1)
    names = [p for p in parts if p != 'vocals'] + ['song']
    for i, p in enumerate(names): track('Original ' + p, (110, 110, 110), '2 -1' if i == len(names) - 1 else '0 0', [wave(p, folder / 'Original.wav' if p == 'song' else parts[p]['stem'])], mute=int(p == 'song'))
    L.append('>'); f = folder / f"{safe_name(song['title'], 60)}.rpp"
    t = f.with_suffix('.part'); t.write_text('\n'.join(L) + '\n', 'utf8', newline='\n'); t.replace(f); song['session'] = str(f)
