"""How right are the notes, from the finished song through the whole engine?   measure.py <seed> [<seed>...] [--splits <folder>]
Test songs of tests/song.py, with sounds the ears never learned from. The folder keeps the splitter's answers, so the notes can be tuned quickly."""
import sys, tempfile, time
from pathlib import Path
import numpy as np
from song import real, rich_drums, score
from beatdecon import listen, main, rhythm
from beatdecon.audio import SR


def db(t, e): return 10 * np.log10((t ** 2).sum() / (((t - e) ** 2).sum() + 1e-9) + 1e-9) if (t ** 2).sum() > 1e-2 else np.nan


if __name__ == '__main__':
    a = sys.argv[1:]; keep = Path(a[a.index('--splits') + 1] if '--splits' in a else tempfile.gettempdir()); rows = []; names = ['kick', 'snare', 'closed', 'open', 'hats', 'perc', 'bass', 'notes', 'bpm', 'dB kick', 'dB snare', 'dB hats', 'dB perc', 'seconds']
    for sd in [int(s) for s in a if s.isdigit()]:
        parts, truth, bpm = real(sd); mix = sum(parts.values()); k = .9 / np.abs(mix).max(); f = keep / f'{sd}.npz'
        if f.is_file(): st = {n: v.astype(np.float32) for n, v in np.load(f).items()}
        else: from beatdecon.split import split; st = split(mix * k); np.savez(f, **{n: v.astype(np.float16) for n, v in st.items()})
        each = {}; alone = rich_drums(sd, len(mix), 15 / bpm, 16, each)[0]; gain = np.where(np.abs(alone) > 1e-5, parts['drums'] / np.where(alone == 0, 1, alone), 0) * k; true = [sum((each[c] for c in g if c in each), 0 * mix) * gain for g in (('kick',), ('snare',), ('closed', 'open'), ('perc', 'crash'))]
        t0 = time.time(); r = rhythm.analyze_audio((mix * k).mean(1)[::2], song=False); o = sum(st[n] for n in ('other', 'guitar', 'piano') if n in st); s = dict(drums=st['drums'], other=o, **{n: st[n] for n in ('bass',) if n in st}); four = listen.cut(st['drums']); heard = main.ask(mix * k, s, four, list(s), lambda v: None)
        h = sum((listen.tidy(v, bpm, drums=True) for v in main.drum_hits(st['drums'], four, .5, heard).values()), []); row = []; song = dict(bpm=bpm, steady=1., parts={})
        for ps in ((36,), (38,), (42,), (46,), (42, 46), (47, 49)):
            x = [dict(q, pitch=0) for q in h if q['pitch'] in ps]; t = [(a_, 0, d) for a_, p, d in truth['drums'] if p in ps]; row.append(score(x, t, .03)[2] if t or x else np.nan)
        row.append(score(main.listen('bass', s['bass'].mean(1), .5, song, heard), truth['bass'])[2] if 'bass' in s else 0)
        row.append(score(main.listen('other', o.mean(1), .5, song, heard), truth['other'])[2]); row.append(float(abs(r['bpm'] - bpm) < .1)); row += [db(t, four[g]) for g, t in zip(('kick', 'snare', 'hats', 'percussion'), true)]; row.append(time.time() - t0); rows.append(row)
        print(sd, ' '.join(f'{n} {v:.2f}' for n, v in zip(names, row)), flush=True)
    print('average', ' '.join(f'{n} {v:.2f}' for n, v in zip(names, np.nanmean(rows, 0))))
