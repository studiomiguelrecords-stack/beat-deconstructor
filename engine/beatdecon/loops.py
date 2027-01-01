"""Finds the loop of a beat and its parts: where it builds up, where things drop out."""
import numpy as np
from .judge import bars_alike


def find(x, parts, bpm):
    """(first bar, number of bars) of the loop that says most about the beat: it comes back often and has the most parts playing."""
    S = bars_alike(x, bpm); n = len(S); bar = 240 / bpm; best = (-1, 0, min(4, n))
    full = np.array([[sum(b * bar - .03 <= q['t'] < (b + 1) * bar - .03 for q in p['notes'] if q['sure'] >= .35) > 0 for b in range(n)] for p in parts.values()], float)
    for L in (8, 4):
        for a in range(0, n - L + 1, 4 if n > 11 else 1):
            back = [np.mean([S[a + i, c + i] for i in range(L)]) for c in range(0, n - L + 1, 4 if n > 11 else 1) if abs(c - a) >= L]
            v = (np.mean(sorted(back)[-3:]) if back else .3) + .9 * full[:, a:a + L].mean() + (.03 if L == 4 else 0)
            if v > best[0] + 1e-6: best = (v, a, L)
    return int(best[1]), int(best[2])


def sections(parts, seconds, bpm):
    """[(start in seconds, name)]: a new part of the song begins where the set of playing parts changes, looked at per 4 bars."""
    bar = 240 / bpm; n = max(1, int(np.ceil(seconds / bar / 4 - .1))); sets = []
    for k in range(n):
        a, b = 4 * k * bar - .03, 4 * (k + 1) * bar - .03; sets.append(tuple(sorted(p for p, q in parts.items() if p != 'percussion' and sum(a <= z['t'] < b for z in q['notes'] if z['sure'] >= .35) > 1)))
    most = max((len(s) for s in sets), default=0); out = []; seen = {}
    for k, s in enumerate(sets):
        if k and s == sets[k - 1]: continue
        name = 'Empty' if not s else 'Full' if len(s) == most else 'No drums' if not {'kick', 'snare'} & set(s) else 'No bass' if 'bass' not in s and any('bass' in q for q in sets) else 'Light'
        if k == 0 and name != 'Full': name = 'Intro'
        seen[name] = seen.get(name, 0) + 1; out.append((round(4 * k * bar, 4), name if seen[name] == 1 else f'{name} {seen[name]}'))
    return out


def cut(notes, a, b):
    """Notes between two moments, moved to the start."""
    return [dict(q, t=max(0., q['t'] - a), end=min(b, q['end']) - a) for q in notes if a - .03 <= q['t'] < b - .03]
