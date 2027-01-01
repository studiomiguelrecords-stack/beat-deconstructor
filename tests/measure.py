"""How right are the notes?  measure.py clean|full[-real] <seed> [<seed>...]   clean: from the known stems. full: from the finished song, through the splitter. -real: harder songs."""
import sys, tempfile
from pathlib import Path
import numpy as np
from song import make, real, score
from beatdecon import drums, notes, rhythm
from beatdecon.audio import SR
VERBOSE = '-v' in sys.argv; sys.argv = [a for a in sys.argv if a != '-v']
mode, seeds = sys.argv[1], [int(s) for s in sys.argv[2:]]; hard = mode.endswith('-real'); mode = mode[:4 if mode[0] == 'f' else 5]
if mode == 'full':
    import torch; torch.set_num_threads(4)
    from beatdecon.split import split
for sd in seeds:
    parts, truth, bpm = (real if hard else make)(sd); mix = sum(parts.values()); k = .9 / np.abs(mix).max(); st = {a: b * k for a, b in parts.items()}
    if mode == 'full':                                  # the splitter's answer is kept, so the notes can be tuned quickly
        c = Path(tempfile.gettempdir()) / f'beatdecon-v2-{"real-" * hard}{sd}.npz'
        if not c.is_file(): np.savez(c, **split(mix * k))
        st = dict(np.load(c))
    row = [f'{mode} {sd}']; a = rhythm.analyze_audio((mix * k).mean(1)[::2])
    m = lambda n: st[n].mean(1)
    if 'drums' in st:
        h = drums.hits(drums.analyse(st['drums']), bpm=a['bpm'])
        for c, ps in (('kick', (36,)), ('snare', (38,)), ('closed', (42,)), ('open', (46,)), ('hats', (42, 46))):
            f = [dict(q, pitch=ps[0]) for q in h if q['pitch'] in ps]; t = [(a, ps[0], d) for a, p, d in truth['drums'] if p in ps]
            if t or f: row.append(f'{c} {score(f, t, .03)[2]:.2f}({len(f)}/{len(t)})')
        row.append(f"extra {sum(q['pitch'] in (47, 49) for q in h)}")
    if 'bass' in st: b = notes.line(m('bass'), 27, 330); row.append('bass P%.2f R%.2f F%.2f' % score(b, truth['bass']))
    if VERBOSE and 'bass' in st: print('   bass missed', [(round(t, 2), p, [(round(z['t'], 2), z['pitch'], round(z['end'] - z['t'], 2)) for z in b if z['t'] - .1 < t < z['end']]) for t, p, d in truth['bass'] if not any(z['pitch'] == p and abs(z['t'] - t) < .05 for z in b)])
    o = sum(st[n] for n in ('other', 'guitar', 'piano') if n in st).mean(1); q = notes.chords(o, bpm=a['bpm'])
    row.append('notes P%.2f R%.2f F%.2f' % score(q, truth['other']))
    sure = [x for x in q if x['sure'] >= .4]; row.append('sure P%.2f R%.2f F%.2f' % score(sure, truth['other']))
    row.append(f"bpm {a['bpm']:.1f}/{bpm:.0f}"); row.append('stems ' + ' '.join(st))
    print(' | '.join(row), flush=True)
    if '-v' in sys.argv[0:1] or VERBOSE:
        ok = []; left = list(truth['other'])
        for z in q:
            m = [r for r in left if r[1] == z['pitch'] and abs(r[0] - z['t']) <= .05]; ok.append(bool(m)); m and left.remove(m[0])
        for w in (True, False): print('   ', 'right' if w else 'wrong', [(z['pitch'], z['vel'], round(z['end'] - z['t'], 2), z['sure']) for z, g in zip(q, ok) if g == w][:22])
