"""REAPER plays a finished session (hidden, own settings, no plugins, dummy audio) and the result is compared with the engine's own.
    python tests/reaper_check.py <song folder>"""
import json, re, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np, soundfile as sf
d = Path(sys.argv[1]); song = json.loads((d / 'song.json').read_text('utf8')); w = Path(tempfile.gettempdir()) / 'beatdecon-reaper'; (w / 'none').mkdir(parents=True, exist_ok=True)
(w / 'reaper.ini').write_text(f'[REAPER]\naudiocloseinactive=1\nmultinst=1\nverchk=0\nvstpath64={w / "none"}\nclap_path_win64={w / "none"}\n[audioconfig]\nmode=4\ndummy_srate=44100\n')
text = Path(song['session']).read_text('utf8')


def render(name, edit):
    out = w / f'{name}.wav'; out.unlink(missing_ok=True)
    head = f'\n  RENDER_FILE "{out}"\n  RENDER_PATTERN ""\n  RENDER_FMT 0 2 44100\n  RENDER_1X 0\n  RENDER_RANGE 0 0 {song["seconds"]} 0 1000\n  RENDER_ADDTOPROJ 0\n  RENDER_STEMS 0\n  RENDER_DITHER 0\n  <RENDER_CFG\n    ZXZhdyAAAA==\n  >\n'
    t = d / f'~test {name}.rpp'; t.write_text(edit.replace('\n', head.replace('\\', '\\'), 1), 'utf8')
    si = subprocess.STARTUPINFO(); si.dwFlags = 1; si.wShowWindow = 0
    r = subprocess.Popen([r'C:\Program Files\REAPER (x64)\reaper.exe', '-cfgfile', str(w / 'reaper.ini'), '-newinst', '-nosplash', '-ignoreerrors', '-renderproject', str(t)], startupinfo=si)
    try:                                                              # the evaluation version stays open after rendering
        size, t0 = -1, time.time()
        while r.poll() is None and time.time() - t0 < 60:
            time.sleep(.7); now = out.stat().st_size if out.exists() else -1
            if now > 1000 and now == size: break
            size = now
    finally:
        if r.poll() is None: r.kill(); r.wait()
        t.unlink()
    return sf.read(out, dtype='float32', always_2d=True)[0].mean(1)


bad = 0
for p in [p for p in song['parts'] if song['parts'][p].get('new')]:
    tracks = re.split(r'(?=\n  <TRACK)', text)                       # only this part, at full level
    only = ''.join(t if '<TRACK' not in t else (t if re.search(r'NAME "%s(:|")' % p.capitalize(), t) else re.sub(r'MUTESOLO \d', 'MUTESOLO 1', t) if 'NEW BEAT' not in t else t) for t in tracks)
    if not only.rstrip().endswith('>'): only += '\n>\n'
    a = render(p, only); b = sf.read(song['parts'][p]['new'], dtype='float32')[0]; b = b if b.ndim == 1 else b.mean(1); n = min(len(a), len(b)); a, b = a[:n], b[:n]
    e = lambda x: np.sqrt(np.convolve(x ** 2, np.ones(882) / 882, 'same')[::441]); c = np.corrcoef(e(a), e(b))[0, 1]; lv = 20 * np.log10((np.sqrt(np.mean(a ** 2)) + 1e-9) / (np.sqrt(np.mean(b ** 2)) + 1e-9))
    N = 1 << 22; q = np.fft.irfft(np.fft.rfft(a, N) * np.conj(np.fft.rfft(b, N)), N); q = np.roll(q, 4410)[:8821]; lag = int(np.argmax(q)) - 4410; f = abs(q).max() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)          # within 0.1 s: a beat also fits itself bars away
    ok = c > .9 and abs(lag) < 200; bad += not ok; print(f"{'ok ' if ok else 'BAD'} {p}: loudness curve {c:.3f}, same wave {f:.2f}, late by {lag} samples, level {lv:+.1f} dB")
sys.exit(bad)
