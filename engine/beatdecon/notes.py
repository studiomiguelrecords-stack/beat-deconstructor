"""Two small tools: where a sound strikes, and which note it holds."""
import numpy as np
from scipy.signal import resample_poly
from .audio import SR


def flux(x, hop=128, n=1024):
    """Attack strength of the sound, one value per `hop` samples at 44.1 kHz."""
    v = np.lib.stride_tricks.sliding_window_view(np.pad(x, (n // 2, n)), n)[::hop]
    w = np.hanning(n).astype(np.float32); out = np.empty(len(v), np.float32); last = None
    for a in range(0, len(v), 4096):
        s = np.log1p(300 * np.abs(np.fft.rfft(v[a:a + 4096] * w, axis=1)) / n)
        p = np.concatenate([(last if last is not None else s[:1].repeat(3, 0)), s]); last = s[-3:]
        out[a:a + 4096] = np.maximum(0, p[3:] - p[:-3]).sum(1)
    return out


def track(x, fmin, fmax, sr=11025, hop=110, win=.093):
    """YIN. (time, semitone, clarity, loudness) per 10 ms."""
    y = resample_poly(x, 1, SR // sr).astype(np.float64)
    W = int(max(win, 2.2 / fmin) * sr); L = int(sr / fmin) + 2; N = 1 << int(np.ceil(np.log2(W + L + 1)))
    y = np.pad(y, (W // 2, W + L)); fr = np.lib.stride_tricks.sliding_window_view(y, W + L)[::hop]
    fr = fr[:len(x) // (SR // sr) // hop + 1]; pit = np.zeros(len(fr)); cl = np.zeros(len(fr)); rms = np.zeros(len(fr))
    lo = max(2, int(sr / fmax))
    for a in range(0, len(fr), 1024):
        b = fr[a:a + 1024]; A = np.fft.rfft(b[:, :W], N); B = np.fft.rfft(b, N)
        c = np.fft.irfft(np.conj(A) * B, N)[:, :L]
        e = np.concatenate([np.zeros((len(b), 1)), np.cumsum(b ** 2, 1)], 1)
        d = e[:, W:W + 1] + (e[:, W:W + L] - e[:, :L]) - 2 * c
        d[:, 0] = 0; cm = d[:, 1:] * np.arange(1, L) / (np.cumsum(d[:, 1:], 1) + 1e-12); cm = np.concatenate([np.ones((len(b), 1)), cm], 1)
        s = cm[:, lo:L - 1]; best = s.min(1)
        good = s <= np.maximum(.12, best + .1)[:, None]              # the first dip that is nearly the deepest: avoids an octave too low
        inner = np.ones_like(good); inner[:, 1:] &= s[:, 1:] <= s[:, :-1]; inner[:, :-1] &= s[:, :-1] <= s[:, 1:]
        k = np.where((good & inner).any(1), (good & inner).argmax(1), s.argmin(1)) + lo
        r = np.arange(len(b)); p, q, z = cm[r, k - 1], cm[r, k], cm[r, np.minimum(k + 1, L - 1)]
        den = p - 2 * q + z; sh = np.where(np.abs(den) > 1e-9, .5 * (p - z) / np.where(np.abs(den) > 1e-9, den, 1), 0).clip(-.5, .5)
        pit[a:a + 1024] = 69 + 12 * np.log2(sr / (k + sh) / 440); cl[a:a + 1024] = 1 - q
        mid = b[:, W // 2 - hop:W // 2 + hop]; rms[a:a + 1024] = np.sqrt((mid ** 2).mean(1))
    return np.arange(len(fr)) * hop / sr, pit, cl.clip(0, 1), rms
