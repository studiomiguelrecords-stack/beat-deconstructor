"""Builds catalogue.json: sounds of the VCSL library (public domain, CC0) that the engine may offer. Only measurements are stored;
the sound itself is fetched from its direct link when it is chosen.   make_catalogue.py <GitHub tree json>"""
import json, re, sys, tempfile, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
root = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(root / 'engine'))
from beatdecon import sounds
from beatdecon.audio import load
BASE = 'https://raw.githubusercontent.com/sgossner/VCSL/master/'
KIND = [(r'Bass Drum', 'kick'), (r'Snare', 'snare'), (r'/Claps/', 'snare'), (r'Hi-Hat', 'hats'), (r'Shaker|Cabasa', 'hats'), (r'Cymbal|Triangle|Tambourine', 'percussion'),
        (r'Tom |Toms|Conga|Bongo|Darbuka|Frame Drum|Cajon|Cowbell|Claves|Woodblock|Agogo|Brake|Slit|Guiro|Slapstick|Vibraslap', 'percussion')]
TONAL = r'Harp|Piano|Harpsichord, (English|French)|Dan Tranh|Strumstick|Psaltery|TX81Z|Kalimba|Mbira|Glockenspiel|Marimba|Vibraphone|Xylophone|Balafon|Hand Chimes|Wine|Tubular|Organ|Ocarina, T|Recorder|Saxophone|Harmonica-Hohner-Super'
SEMI = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def choose(tree):
    folders = {}
    for x in tree:
        p = x['path']
        if p.lower().endswith('.wav') and x['size'] < 4_000_000 and not re.search(r'rel|roll|scrape|rub|_far|room|FX_|flexa|Stac|Spic|noise', p.split('/')[-1], re.I):
            folders.setdefault('/'.join(p.split('/')[:3]), []).append(p)
    for f, ps in folders.items():
        kind = next((k for r, k in KIND if re.search(r, f + '/')), None); ps.sort()
        if kind: yield from ((p, kind) for p in ps[:: max(1, len(ps) // 7)][:7])
        elif re.search(TONAL, f):
            by = {}
            for p in ps:
                m = re.search(r'(?:^|_| )([A-G])(#?)(\d)(?:_|\.|v)', p.split('/')[-1])
                if m: by.setdefault(12 * (int(m[3]) + 1) + SEMI[m[1]] + bool(m[2]), p)
            for want in (48, 60, 72):
                if by:
                    k = min(by, key=lambda q: abs(q - want))
                    if abs(k - want) < 7: yield by.pop(k), 'tonal'


def one(job):
    p, kind = job; url = BASE + urllib.parse.quote(p)
    try:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / 's.wav'; f.write_bytes(urllib.request.urlopen(url, timeout=60).read()); m = sounds.measure(load(f), kind)
        return m and dict(m, name=f"{p.split('/')[2]}: {Path(p).stem}", kind=kind, link=url, licence='CC0 / public domain', use='free', author='Versilian Studios (VCSL)')
    except Exception as e: print('skipped', p, e); return None


if __name__ == '__main__':
    jobs = list(choose(json.load(open(sys.argv[1], encoding='utf8'))['tree'])); print(len(jobs), 'sounds')
    with ThreadPoolExecutor(6) as ex: out = [x for x in ex.map(one, jobs) if x]
    (root / 'engine/beatdecon/catalogue.json').write_text(json.dumps(out), 'utf8'); print(len(out), 'kept')
