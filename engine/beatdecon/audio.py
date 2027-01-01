"""Reading and writing sound."""
import io, os, re, shutil, subprocess, sys
from math import gcd
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 44100
NOWIN = 0x08000000 if sys.platform == 'win32' else 0
ENGINE = Path(__file__).resolve().parent.parent


class Problem(Exception):
    """Something the user should read."""


def tool(name):
    for p in (ENGINE / 'bin' / f'{name}.exe', Path(os.environ.get('LOCALAPPDATA', '')) / 'YT-Grab' / f'{name}.exe',
              Path('D:/Tools/YT-Grab') / f'{name}.exe'):
        if p.is_file():
            return str(p)
    found = shutil.which(name)
    if not found:
        raise Problem(f'{name} was not found. Run Setup.cmd again.')
    return found


def run(args, timeout=None):
    return subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, creationflags=NOWIN, timeout=timeout)


def decode(path, sr=SR, channels=2, start=0., seconds=None):
    r = run([tool('ffmpeg'), '-v', 'error'] + (['-ss', f'{start:.3f}'] if start > 0 else []) + (['-t', f'{seconds:.3f}'] if seconds else []) + ['-i', str(path), '-map', '0:a:0', '-ac', str(channels), '-ar', str(sr), '-f', 'f32le', '-'])
    x = np.nan_to_num(np.frombuffer(r.stdout, np.float32))
    if not len(x):
        raise Problem('This sound cannot be read: ' + (r.stderr.decode('utf8', 'replace').strip()[-160:] or 'it is empty'))
    x = x[:len(x) // channels * channels]
    return x.reshape(-1, channels) if channels > 1 else x


def length(path):
    """Seconds. Reads only the beginning of the file where it can."""
    try: i = sf.info(str(path)); return i.frames / i.samplerate
    except Exception: pass
    m = re.search(rb'Duration: (\d+):(\d+):([\d.]+)', run([tool('ffmpeg'), '-hide_banner', '-i', str(path)]).stderr)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else len(decode(path, 8000, 1)) / 8000


def save(path, x, sr=SR):
    """24 bit; a stem that is louder than 24 bit can hold is kept whole as 32 bit float, so the stems still add up to the song."""
    x = np.asarray(x, np.float32); sf.write(str(path), x, sr, subtype='FLOAT' if x.size and np.abs(x).max() > .999 else 'PCM_24')


def _hidden_ogg(path):
    """FL Studio keeps many samples as OGG inside a WAV. The OGG part, or None."""
    b = Path(path).read_bytes()
    if b[:4] != b'RIFF': return None
    i = b.find(b'data', 12)
    j = b.find(b'OggS', i, i + 64) if i > 0 else -1
    return io.BytesIO(b[j:]) if j > 0 else None


def load(path):
    """Mono float32 at 44.1 kHz. Plain WAVs without starting ffmpeg."""
    try:
        try: x, sr = sf.read(str(path), dtype='float32', always_2d=True)
        except sf.LibsndfileError:
            o = _hidden_ogg(path)
            if o is None: raise
            x, sr = sf.read(o, dtype='float32', always_2d=True)
    except Exception:
        return decode(path, SR, 1)
    x = x.mean(1)
    if sr != SR:
        g = gcd(sr, SR); x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return np.nan_to_num(x)


def safe_name(text, longest=70):
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', ' ', text or '')
    text = ''.join(c for c in text if c.isprintable() and ord(c) < 0x10000 and not 0x2190 <= ord(c) <= 0x2BFF)
    return re.sub(r'\s+', ' ', text).strip(' .')[:longest].strip(' .') or 'Song'


# rhythm.py (from Auto DJ Flash) asks for these two
def loudness(path): return -70.0, -70.0
def tags(path): return '', ''
