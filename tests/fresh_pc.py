"""Does a fresh install do the whole job?   fresh_pc.py <engine folder> <songs folder>
Makes a beat out of nothing but formulas, lets the engine take it apart, and compares with what was played."""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf
SR, BPM = 44100, 120


def beat(bars=6):
    """(sound, {part: [(time, pitch)]}): kick, snare, hats, bass and chords."""
    rng = np.random.default_rng(3); s = 60 / BPM / 4; n = int(bars * 16 * s * SR); x = np.zeros((n, 2)); tr = {k: [] for k in ('kick', 'snare', 'hats', 'bass', 'other')}

    def put(part, k, y, pitch, pan=0.):
        i = int(k * s * SR); y = y[:n - i]; x[i:i + len(y), 0] += y * (1 - pan); x[i:i + len(y), 1] += y * (1 + pan); tr[part].append((k * s, pitch))
    t = np.arange(int(.35 * SR)) / SR; kick = np.sin(2 * np.pi * (48 * t + 7 * (1 - np.exp(-t * 32)))) * np.exp(-t * 11) * .8; noise = rng.normal(size=len(t)); high = np.diff(noise, prepend=0); high = np.diff(high, prepend=0)
    snare = (np.sin(2 * np.pi * 190 * t) * np.exp(-t * 28) + .5 * noise * np.exp(-t * 20)) * .4; hat = high * np.exp(-t * 70) * .06

    def tone(p, long, parts, fall):
        u = np.arange(int(long * SR)) / SR; f = 440 * 2 ** ((p - 69) / 12); return sum(a * np.sin(2 * np.pi * f * (h + 1) * u) for h, a in enumerate(parts)) * np.exp(-u * fall) * np.minimum(1, np.minimum(u / .004, (long - u) / .02))
    for b in range(bars):
        for k in (0, 6, 10): put('kick', b * 16 + k, kick, 36)
        for k in (4, 12): put('snare', b * 16 + k, snare, 38)
        for k in range(0, 16, 2): put('hats', b * 16 + k, hat, 42, .2)
        root = (33, 29, 36, 31)[b % 4]
        for k, up in ((0, 0), (6, 0), (10, 7)): put('bass', b * 16 + k, tone(root + up, 3.6 * s, (.3, .15, .08, .04), 1.5), root + up)
        for k in (0, 8):
            for p in (root + 24, root + 24 + (3 if root == 33 else 4), root + 31): put('other', b * 16 + k, tone(p, 7.5 * s, (.09, .06, .04, .03, .02), 1.2), p, -.3)
    return x / np.abs(x).max() * .9, tr


if __name__ == '__main__':
    engine, songs = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); songs.mkdir(parents=True, exist_ok=True); x, tr = beat(); sf.write(songs / 'Made beat.wav', x, SR)
    r = subprocess.run([sys.executable, '-I', str(engine / 'run.py'), 'make', str(songs / 'Made beat.wav')], env=dict(os.environ, BEATDECON_SONGS=str(songs)), capture_output=True, text=True, encoding='utf8'); last = r.stdout.strip().splitlines()[-1:] or ['']; print(last[0], r.stderr[-1500:])
    song = json.loads((Path(json.loads(last[0])['done']['folder']) / 'song.json').read_text('utf8')); print('BPM', song['bpm'], '| seconds', song['laps']); bad = abs(song['bpm'] - BPM) > .1
    for part, truth in tr.items():
        where = ('other', 'piano', 'guitar') if part == 'other' else (part,)          # a plain chord sound may be taken for any of these
        got = [(q['t'], q['pitch'] if part in ('bass', 'other') else truth[0][1]) for w in where for q in song['parts'].get(w, {}).get('notes', [])]; left = list(truth); ok = 0
        for t, p in got:
            m = [v for v in left if v[1] == p and abs(v[0] - t) < .05]
            if m: left.remove(m[0]); ok += 1
        f = 2 * ok / max(1, len(got) + len(truth)); bad += f < .8; print('ok ' if f >= .8 else 'BAD', part, f'{len(truth)} played, {len(got)} written, score {f:.2f}')
    print('    percussion written although none was played:', len(song['parts'].get('percussion', {}).get('notes', [])))
    sys.exit(bad + subprocess.run([sys.executable, str(Path(__file__).with_name('daw_files.py')), json.loads(last[0])['done']['folder']]).returncode)
