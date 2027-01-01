"""How clean are the stems?  stems.py <seed> [...]   SDR in dB against the true parts of the harder test songs (more is better)."""
import sys, time
import numpy as np
from song import real
from beatdecon.split import split
sdr = lambda a, b: 10 * np.log10((a ** 2).sum() / (((a - b) ** 2).sum() + 1e-9) + 1e-9); rows = []
for sd in map(int, sys.argv[1:]):
    parts, _, _ = real(sd); k = .9 / np.abs(sum(parts.values())).max(); parts = {a: b * k for a, b in parts.items()}; x = sum(parts.values()); t = time.time()
    r = split(x)
    r['other'] = sum(r[n] for n in ('other', 'guitar', 'piano') if n in r); rows.append([sdr(parts[n], r.get(n, 0 * x)) for n in ('drums', 'bass', 'other')])
    print(sd, 'drums %.1f bass %.1f other %.1f' % tuple(rows[-1]), 'voice left %.1f dB' % (10 * np.log10(np.mean(r['vocals'] ** 2) / np.mean(x ** 2) + 1e-9) if 'vocals' in r else -99), f'{time.time() - t:.0f} s for {len(x) / 44100:.0f} s', flush=True)
print('average', np.round(np.mean(rows, 0), 2))
