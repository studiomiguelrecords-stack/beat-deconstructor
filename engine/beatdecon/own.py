"""The song's own sounds. A drum sample is played many times in a beat: what is the same every time is the sample, the rest is leakage.
So the strokes are laid on top of each other, to the sample, and only what they share is kept."""
import numpy as np
from .audio import SR


def _line_up(ref, s, reach=220):
    """s moved so that it lies exactly on ref."""
    ref, s = np.diff(ref), np.diff(s)                                # the sharp part says where it starts, not the rumble
    n = min(len(ref), int(.06 * SR)); N = 1 << int(np.ceil(np.log2(2 * n + 2 * reach)))
    a = np.fft.rfft(ref[:n], N); b = np.fft.rfft(s[:n + 2 * reach], N); c = np.fft.irfft(b * np.conj(a), N)[:2 * reach + 1]; return int(np.argmax(c))


def one_shot(stem, notes, longest=1.2, most=40):
    """(samples, strokes used): the clean sample behind the hits, or (None, 0)."""
    x = stem.mean(1) if stem.ndim > 1 else stem
    good = [q for q in notes if q['sure'] >= .5]
    if len(good) < 3: return None, 0
    t = np.array(sorted(q['t'] for q in notes)); reach = 220; cut = []
    for q in good:
        later = t[t > q['t'] + .03]; room = min(longest, (later[0] - q['t'] - .012) if len(later) else longest)
        a = int((q['t'] - .004) * SR) - reach; n = int(longest * SR) + 2 * reach
        if a < 0 or room < .05: continue
        s = np.zeros(n, np.float32); have = min(n, int(room * SR) + reach, len(x) - a); s[:have] = x[a:a + have]; cut.append((room, q['vel'], have, s))
    if len(cut) < 3: return None, 0
    v = np.median([c[1] for c in cut]); cut = sorted(cut, key=lambda c: (-min(c[0], .5), abs(c[1] - v)))[:most]
    top = cut[:14]; near = np.zeros((len(top), len(top)))             # start from the stroke that is most like the others
    for i, a in enumerate(top):
        for j, b in enumerate(top):
            if i != j: k = _line_up(a[3][reach:], b[3]); u, v_ = np.diff(a[3][reach:reach + 2600]), np.diff(b[3][k:k + 2600]); near[i, j] = float(u @ v_) / (np.linalg.norm(u) * np.linalg.norm(v_) + 1e-9)
    ref = top[int(np.median(near, 1).argmax())][3][reach:]
    for turn in range(2):                                            # first against one stroke, then against the average
        rows, mask = [], []
        for _, _, have, s in cut:
            k = _line_up(ref, s); r = s[k:k + int(longest * SR)]; m = np.arange(len(r)) < have - k; g = float(r[:2600] @ ref[:2600]) / (float(r[:2600] @ r[:2600]) + 1e-9)
            rows.append(r * np.clip(g, .2, 5)); mask.append(m)
        R = np.array(rows); M = np.array(mask); same = lambda a, b: float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9); like = np.array([same(np.diff(r[:2600]), np.diff(ref[:2600])) + same(r[:2600], ref[:2600]) for r in R]) / 2
        keep = like >= max(.5, np.median(like) - .15)
        if keep.sum() < 3: return None, 0
        R, M = R[keep], M[keep]; ref = np.where(M, R, 0).sum(0) / np.maximum(1, M.sum(0))
    N = 1024; w = np.sqrt(np.hanning(N + 1)[:N]); H = N // 4                       # only what the strokes share: Wiener on the spread between them
    f = lambda s: np.fft.rfft(np.lib.stride_tricks.sliding_window_view(np.pad(s, (N, 2 * N)), N)[::H] * w, axis=1)
    A = f(ref); n = np.maximum(1, np.stack([np.interp(np.arange(len(A)) * H - N / 2, np.arange(M.shape[1]), m) for m in M.astype(float)]).sum(0))
    spread = np.mean([np.abs(f(np.where(m, r, ref)) - A) ** 2 for r, m in zip(R, M)], 0) / n[:, None]
    gain = np.clip(1 - 1.5 * spread / (np.abs(A) ** 2 + 1e-12), .03, 1); z = np.fft.irfft(A * gain, N, axis=1) * w; y = np.zeros(len(z) * H + N)
    for i, r in enumerate(z): y[i * H:i * H + N] += r
    y = (y / 2)[N:N + len(ref)].astype(np.float32)
    have = M.sum(0) >= 2; end = int(np.argmin(have)) if not have.all() else len(y); e = np.sqrt(np.convolve(y ** 2, np.ones(441) / 441, 'same')); loud = np.flatnonzero(e[:end] > .003 * e.max()); end = min(end, loud[-1] + 441 if len(loud) else end)
    y = y[:end].copy(); k = min(len(y), int(.02 * SR)); y[-k:] *= np.linspace(1, 0, k); top = np.abs(y).max(initial=0)
    return (y / top * .9, len(R)) if top > 1e-4 and len(y) > 1500 else (None, 0)
