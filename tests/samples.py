"""Are sirens and effects found, and is music left alone?   samples.py <seed> [...] --splits <folder>"""
import sys
import numpy as np
from song import real
from beatdecon import fx, listen
from beatdecon.audio import SR


def odd(kind, rng):
    t = np.arange(int((2.2 if kind != 'hit' else .7) * SR)) / SR; n = rng.standard_normal(len(t))
    if kind == 'siren': f = 850 * 2 ** (.45 * np.sin(2 * np.pi * .9 * t)); x = np.sin(np.cumsum(2 * np.pi * f / SR)) + .3 * np.sin(3 * np.cumsum(2 * np.pi * f / SR))
    elif kind == 'riser': x = n * (t / t[-1]) ** 2 * .6
    else: x = n * np.exp(-t * 5)
    return (x * np.minimum(1, t / .005) * np.clip((t[-1] - t) / .03, 0, 1) * .28).astype(np.float32)


if __name__ == '__main__':
    a = sys.argv[1:]; d = a[a.index('--splits') + 1]; hit = tot = wrong = gone = 0
    for sd in [int(s) for s in a if s.isdigit()]:
        st = {k: v.astype(np.float32) for k, v in np.load(f'{d}/{sd}.npz').items()}; ns = {p: listen.notes(st[p].mean(1)) for p in ('other', 'guitar', 'piano') if p in st}; got, left, _ = fx.samples(st, ns); wrong += len(got); gone += sum(len(ns[p]) - len(left[p]) for p in ns); said = [(q['kind'], round(q['t'], 1), round(q['seconds'], 1)) for q in got]
        rng = np.random.default_rng(sd); put = {}; st.setdefault('other', np.zeros_like(st['drums']))
        for k, t in (('siren', 5.3), ('riser', 11.1), ('hit', 17.2), ('siren', 21.)):
            s = odd(k, rng); i = int(t * SR); room = st['other'][i:i + len(s)]; st['other'][i:i + len(s)] += s[:len(room), None]; put.setdefault(k, []).append(t)
        ns = {p: listen.notes(st[p].mean(1)) for p in ns}; got, left, _ = fx.samples(st, ns); all_t = [(q['kind'], t) for q in got for t in q['times']]; f = {k: sum(any(-.3 < z - t < (.7 if k == 'riser' else .3) for _, z in all_t) for t in v) for k, v in put.items()}; hit += sum(f.values()); tot += 4
        print(sd, 'nothing added:', said, '| added and found', f, [(q['kind'], len(q['times'])) for q in got], flush=True)
    print(f'found {hit} of {tot}; in music without effects {wrong} samples, {gone} notes removed')
