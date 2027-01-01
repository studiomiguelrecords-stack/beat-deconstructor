"""Teaches the note judge (engine/beatdecon/judge.npz).
  make_judge.py collect <folder> <first seed> <how many> [stems folder]   facts about found notes of beats whose notes are known
  make_judge.py learn <folder>                                            the weights
With a stems folder, the notes are found in stems made by the splitter (<seed>.npz), otherwise in clean parts with some leakage."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'engine'), str(ROOT / 'tests')]


def label(found, truth, tol=.05):
    y = np.zeros(len(found), np.float32); left = {}
    for t, p, _ in truth: left.setdefault(p, []).append(t)
    for p, ts in left.items():
        i = [k for k, q in enumerate(found) if q['pitch'] == p]
        for d, k, t in sorted((abs(found[k]['t'] - t), k, t) for k in i for t in ts if abs(found[k]['t'] - t) <= tol):
            if not y[k] and t in ts: y[k] = 1; ts.remove(t)
    return y


def collect(folder, first, many, stems=None, only=''):
    from song import real
    from beatdecon import notes, judge, drums
    X, Y, S, DX, DY, DS, miss, lost = [], [], [], [], [], [], 0, 0
    for seed in range(first, first + many):
        rng = np.random.default_rng(seed); parts, truth, bpm = real(seed); k = .9 / np.abs(sum(parts.values())).max(); st = {a: b * k for a, b in parts.items()}
        if stems:
            f = Path(stems) / f'{seed}.npz'
            if not f.is_file(): continue
            st = dict(np.load(f)); st['other'] = sum(st[n] for n in ('other', 'guitar', 'piano') if n in st)
        elif rng.random() < .6:                      # leakage, like in split stems
            lk = lambda: 10 ** (-rng.uniform(14, 40) / 20)
            st = dict(other=st['other'] + lk() * st['drums'] + lk() * st['bass'], drums=st['drums'] + lk() * st['other'] + lk() * st['bass'])
        if only != 'drums': x = st['other'].mean(1); c = notes.candidates(x); y = label(c, truth['other']); X.append(judge.features(c, x, bpm)); Y.append(y); S += [seed] * len(y); miss += len(truth['other']) - int(y.sum())
        if 'drums' in st:
            d = st['drums']; an = drums.analyse(d); h = drums.hits(an, .8, raw=True)
            if h: t, F, _ = judge.strokes(h, an, bpm); DX.append(F.astype(np.float16)); DY.append(drum_label(t, truth['drums'])); DS += [seed] * len(t); lost += len(truth['drums']) - int(DY[-1].sum())
    out = dict(X=np.concatenate(X), Y=np.concatenate(Y), S=np.array(S)) if X else {}
    if DX: out.update(DX=np.concatenate(DX), DY=np.concatenate(DY), DS=np.array(DS))
    Path(folder).mkdir(parents=True, exist_ok=True); np.savez_compressed(Path(folder) / f"{'split' if stems else 'clean'}-{only}{first}.npz", **out)
    print(first, *(f"{k}: found {len(out[k])}, right {int(out[k].sum())};" for k in ('Y', 'DY') if k in out), 'never found', miss, lost, flush=True)


def drum_label(t, truth):
    """(strokes, kinds): which drums really play at each stroke."""
    from beatdecon.judge import KINDS
    from beatdecon.drums import NOTE
    return np.stack([label([dict(t=q, pitch=0) for q in t], [(a, 0, d) for a, p, d in truth if p == NOTE[c]], .03) for c in KINDS], 1)


def learn(folder):
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'; old = ROOT / 'engine' / 'beatdecon' / 'judge.npz'; out = dict(np.load(old)) if old.is_file() else {}
    for name, a, b, c in (('notes', 'X', 'Y', 'S'), ('drums', 'DX', 'DY', 'DS')):
        z = [np.load(f) for f in sorted(Path(folder).glob('*.npz'))]; z = [q for q in z if a in q]
        if not z: continue
        X, Y, S = (np.concatenate([q[k] for q in z]) for k in (a, b, c)); X = X.astype(np.float32); Y = Y.reshape(len(Y), -1); m, s = X.mean(0), X.std(0) + 1e-3; hold = S % 8 == 0
        X -= m; X /= s; np.clip(X, -5, 5, out=X); xt = torch.from_numpy(X).to(dev); yt = torch.from_numpy(Y).float().to(dev); tr = torch.from_numpy(np.flatnonzero(~hold)).to(dev); H, turns, drop, runs = (64, 14, .15, 5) if name == 'notes' else (192, 24, .45, 4); nets = []
        for run in range(runs):
            torch.manual_seed(run); net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], H), torch.nn.ReLU(), torch.nn.Dropout(drop), torch.nn.Linear(H, H), torch.nn.ReLU(), torch.nn.Dropout(drop), torch.nn.Linear(H, Y.shape[1])).to(dev)
            o = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2 if name == 'notes' else .1); sch = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, total_steps=turns * (len(tr) // 512 + 1))
            for e in range(turns):
                for i in tr[torch.randperm(len(tr), device=dev)].split(512):
                    l = torch.nn.functional.binary_cross_entropy_with_logits(net(xt[i]), yt[i]); o.zero_grad(); l.backward(); o.step(); sch.step()
            nets.append(net.eval())
        with torch.no_grad(): v = torch.stack([torch.cat([torch.sigmoid(n(q)) for q in xt.split(20000)]) for n in nets]).mean(0).cpu().numpy()
        for k in range(Y.shape[1]): w = v[hold, k] > .5; r = Y[hold, k]; print(name, k, 'held-back songs: right %.3f' % r[w].mean(), 'kept %.3f' % (r[w].sum() / r.sum()), len(X), flush=True)
        w = [[p.detach().cpu().numpy() for p in n.parameters()] for n in nets]
        for j, k in enumerate('abcdef'):
            q = np.stack([u[j] for u in w]); q = q.transpose(0, 2, 1) if q.ndim == 3 else q; out[f'{name}_{k}'] = q[:, :, 0] if k == 'e' and q.shape[-1] == 1 else q[:, 0] if k == 'f' and q.shape[-1] == 1 else q
        out[f'{name}_m'], out[f'{name}_s'] = m, s
    np.savez_compressed(old, **{k: v.astype(np.float32 if v.size < 2000 else np.float16) for k, v in out.items()})


if __name__ == '__main__':
    if sys.argv[1] == 'collect': collect(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != '-' else None, *sys.argv[6:7])
    else: learn(sys.argv[2])
