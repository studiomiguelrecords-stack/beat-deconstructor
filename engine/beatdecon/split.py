"""Song to stems with BS-RoFormer SW (six stems at once), on the graphics card when there is one."""
import numpy as np
from .audio import ENGINE

MODEL = ENGINE / 'models' / 'BS-Rofo-SW-Fixed.ckpt'


def _alike(a, b):
    """1: the same notes at the same time with the same colour."""
    f = lambda v: np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(v.mean(1), 4096)[::4096] * np.hanning(4096), axis=1)) ** .7
    A, B = f(a), f(b); return float((A * B).sum() / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-9))


def split(x, say=lambda share: None):
    """x: (samples, 2). The stems add up to the song exactly."""
    from . import roformer
    got = roformer.split(x, MODEL, say); out = {k: got[k] for k in ('drums', 'bass', 'vocals', 'guitar', 'piano')}
    rest = x - out['drums'] - out['bass'] - out['vocals']
    level = lambda v: float(np.sqrt(np.mean(v ** 2)))
    for k in ('guitar', 'piano'):                      # a synth gets smeared over guitar, piano and other: then it is one instrument, so it stays one
        q = out[k]; others = rest - q
        if level(q) < max(.35 * level(rest), .02 * level(x)) or level(others) > .35 * level(q) and _alike(q, others) > .3: del out[k]
    out['other'] = x - sum(out.values())
    for k in ('vocals', 'bass', 'drums', 'other'):
        if level(out[k]) < level(x) * .015:
            quiet = out.pop(k)
            if k != 'other' and 'other' in out: out['other'] = out['other'] + quiet
    return out
