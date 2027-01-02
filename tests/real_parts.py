"""How well the plugin's own ear hears real music, without the votes of YourMT3+ (that one needs the whole song): every note and every hit of trackout parts whose songs were never learnt from (Slakh2100, CC BY 4.0).
    python tests/real_parts.py <folder> [notes=<weights.pt>] [drums=<weights.pt>] [only=notes|drums]          needs pretty_midi
It uses the plugin's own code with its fixed settings. The answers are the MIDI as written, also where the sampler plays an octave away from it.
Parts that were once left out (our ear did not hear them well, or they bend) count like all others, and have their own line."""
import collections, json, os, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
warnings.filterwarnings('ignore'); ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / k) for k in ('engine', 'tests', 'tools')]
FAMILY = 'piano mallets organ guitar bass strings ensemble brass reed pipe lead pad effects ethnic percussive sfx'.split(); DRUMS = dict(kick=(36,), snare=(38,), closed=(42,), open=(46,), crash=(49,), perc=(47,))


def parts(folder, only):
    """(name, group, family, sound, answers), and how many could not be used and why."""
    import pretty_midi
    from trackouts import LONG, hits_of, notes_of
    F = Path(folder); out = []; no = collections.Counter(); mids = {}
    def family(name):
        _, song, k = name.split('-'); mids.setdefault(song, pretty_midi.PrettyMIDI(str(F / 'mixmidi' / (song + '.mid'))).instruments); i = mids[song][int(k[1:]):][:1]; return 'drums' if not i or i[0].is_drum else FAMILY[i[0].program // 8]
    for what in ('notes', 'drums'):
        for f in sorted((F / 'school' / 'real-test').glob(what + '-8*.npz')) if only in (None, what) else ():
            z = np.load(f); assert 'y0' not in z.files, 'these answers were changed'
            out += [(str(n), 'chosen before', family(str(n)) if what == 'notes' else 'drums', x, json.loads(str(y))) for x, y, n in zip(z['x'], z['y'], z['names'])]
    learnt = {str(n).split('-')[1] for f in (F / 'school' / 'learn').glob('drums-8*.npz') for n in np.load(f)['names']}; have = {p[0] for p in out}
    for f in sorted((F / 'slakh' / 'aside').glob('*-S??.npz')):
        _, song, k = f.stem.split('-'); own = F / 'slakh' / 'midi' / (f.stem + '.mid'); src = (own, None) if own.exists() else (F / 'mixmidi' / (song + '.mid'), int(k[1:])); z = np.load(f); a = float(z['at'])
        h = hits_of(src[0], a, src[1]) if only != 'notes' or f.stem.startswith('test') else None
        if h is not None:
            if only != 'notes' and song not in learnt and f.stem not in have and h: out.append((f.stem, 'left out before', 'drums', z['x'], h))
            continue
        if only == 'drums' or not f.stem.startswith('test'): continue
        q = notes_of(src[0], a, src[1]); bent = q is None; q = notes_of(src[0], a, src[1], True) if bent else q
        if not q or not any(0 <= n[0] < LONG for n in q): no['no note starts in the piece'] += 1; continue
        out.append((f.stem, 'bends' if bent else 'left out before', family(f.stem), z['x'], q))
    return out, dict(no)


def hear(job):
    """One share of the work: how many notes of each part are found, right and true."""
    folder, only, weights, i, n = job
    import torch, song
    from beatdecon import ears, listen as L
    torch.set_num_threads(2); mine = {}
    for k, f in weights.items():
        d = torch.load(f, map_location='cpu', weights_only=True); m = ears.NoteEar(*(d[q].shape[0] for q in ('first.weight', 'down.weight'))) if k == 'notes' else ears.DrumEar(); m.load_state_dict(d); mine[k] = m.eval()
    old = L.ear; L.ear = lambda k, dev: mine[k].to(dev) if k in mine else old(k, dev); P, no = parts(folder, only); R = []
    from scipy.signal import resample_poly
    for name, group, fam, x, y in P[i::n]:
        x = x.astype(np.float32) / 32000
        if fam == 'drums':
            if len(x) < 400000: x = resample_poly(x, 2, 1).astype(np.float32)
            x = x / np.abs(x).max() * .9; d = L.drums(x, L.cut(np.stack([x, x], 1))); got = [q for g in d.values() for q in g]; c = {}
            for k, ps in DRUMS.items(): g = [q for q in got if q['pitch'] in ps]; t = [(a, p, .1) for a, p in y if p in ps and a >= 0]; c[k] = (round(song.score(g, t)[1] * len(t)), len(g), len(t))
        else:
            a = resample_poly(x, 2, 1).astype(np.float32); g = L.notes(a, single=True, low=21, high=67) if fam == 'bass' else L.notes(a); t = [(s, k, e - s) for s, e, k in y if 0 <= s < 12]; c = {fam: (round(song.score(g, t)[1] * len(t)), len(g), len(t))}
        R.append((name, group, fam, c))
    return R, no


def line(title, c):
    ok, found, true = np.sum(c, 0) if len(c) else (0, 0, 0)
    print('%-34s %5d true, right %5d, missed %5d, extra %4d   P %.3f R %.3f  F %.3f' % (title, true, ok, true - ok, found - ok, ok / max(1, found), ok / max(1, true), 2 * ok / max(1, found + true)), flush=True)


if __name__ == '__main__':
    import torch
    opt = dict(a.split('=', 1) for a in sys.argv[2:]); only = opt.pop('only', None); n = 1 if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 1.5e9 else 3; print('weights:', opt or "the plugin's own", '| on the', 'graphics card' if n == 1 else 'processor')
    if n > 1: os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    with ProcessPoolExecutor(n) as pool: got = list(pool.map(hear, [(sys.argv[1], only, opt, i, n) for i in range(n)]))
    R = sum((g[0] for g in got), []); N = [r for r in R if r[2] != 'drums']; D = [r for r in R if r[2] == 'drums']; one = lambda r: next(iter(r[3].values())); F = lambda c: 2 * c[0] / max(1, c[1] + c[2])
    if N:
        for g in ('chosen before', 'left out before', 'bends'): r = [q for q in N if q[1] == g]; line('NOTES %s, %d parts' % (g, len(r)), [one(q) for q in r])
        line('NOTES ALL, %d parts' % len(N), [one(q) for q in N]); print('   average of the parts %.3f; not usable: %s' % (np.mean([F(one(q)) for q in N]), got[0][1]))
        for k in FAMILY:
            if r := [one(q) for q in N if q[2] == k]: line('   %s, %d' % (k, len(r)), r)
        print('   weakest:', ', '.join('%s %s %.2f' % (q[0], q[2], F(one(q))) for q in sorted(N, key=lambda q: F(one(q)))[:8]))
    if D:
        print('DRUMS,', len(D), 'kits,', sum(q[1] != 'chosen before' for q in D), 'of them left out before')
        for k in DRUMS: line('   ' + k, [q[3][k] for q in D])
