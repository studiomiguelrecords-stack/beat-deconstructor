"""Teaches the ears (engine/beatdecon/ears.py).   python tools/teach.py notes|drums <school folder> <out.pt> <minutes>"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / 'engine')]
from beatdecon import ears
DRUM = {36: 0, 38: 1, 42: 2, 46: 3, 49: 4, 47: 5}


def load(folder, what):
    """All pieces in one file that is read as needed: they are more than the memory holds."""
    fs = [f for f in sorted(Path(folder).glob(f'{what}-*.npz')) if '.part' not in f.name]; Y = [[json.loads(s) for s in np.load(f)['y']] for f in fs]; X = None; i = 0
    for f, y in zip(fs, Y):
        x = np.load(f)['x']; X = np.lib.format.open_memmap(Path(folder) / f'all-{what}.npy', 'w+', np.int16, (sum(map(len, Y)), x.shape[1])) if X is None else X; X[i:i + len(x)] = x; i += len(x)
    return X, sum(Y, [])


def paint(what, notes, frames, fps, loud=None):
    """Targets: a start is a small hill, so a start 10 ms off still earns something."""
    a = np.zeros((frames, ears.KEYS if what == 'notes' else 6), np.float32); b = np.zeros_like(a); hill = (.25, .8, 1, .8, .25) if what == 'drums' else (.3, .8, 1, .8, .3)
    for q in notes:
        if what == 'notes': t, e, k = q[0], q[1], int(q[2]) - ears.LOW
        else: t, k, e = q[0], DRUM[int(q[1])], None
        if not 0 <= k < a.shape[1]: continue
        c = t * fps; i = int(round(c))
        for j in range(-2, 3):
            if 0 <= i + j < frames: a[i + j, k] = max(a[i + j, k], np.exp(-.5 * ((i + j - c) / 1.) ** 2))
        if e is not None: b[max(0, i):max(0, int(round(e * fps))), k] = 1
    return a, b


def picks(p, thr):
    """Tops of the hills: (frame, key)."""
    m = F.max_pool2d(p[None, None], (5, 1), 1, (2, 0))[0, 0]; return ((p == m) & (p > thr)).nonzero().cpu().numpy()


def answers(model, x):
    """Full precision, as the plugin listens. While a big ear is being taught on a GTX 16 with its memory nearly full, some answers came back empty: those are asked again, without cuDNN."""
    with torch.no_grad():
        o = model(x)[:, 0]
        if not torch.isfinite(o).all():
            with torch.backends.cudnn.flags(enabled=False): o = torch.cat([model(v[None])[:, 0] for v in x])
            print('  empty answers, asked again:', 'fine now' if torch.isfinite(o).all() else 'STILL EMPTY', flush=True)
        return torch.sigmoid(torch.nan_to_num(o, nan=-20.))


def score(model, X, Y, what, fps, rate, tol=.04):
    model.eval(); got = {t: [0, 0, 0] for t in (.2, .3, .4, .5, .6)}; per = np.zeros((6, 3)); 
    bench, torch.backends.cudnn.benchmark = torch.backends.cudnn.benchmark, False; torch.cuda.empty_cache()
    for i in range(0, len(X), 2):
        o = answers(model, torch.from_numpy(X[i:i + 2].astype(np.float32) / 32000).cuda())
        for j in range(len(o)):
            truth = [(q[0], int(q[2]) - ears.LOW if what == 'notes' else DRUM[int(q[1])]) for q in Y[i + j]]
            for thr in got:
                left = {}; [left.setdefault(k, []).append(t) for t, k in truth]; P = picks(o[j], thr); ok = 0
                for f, k in P:
                    c = [t for t in left.get(int(k), []) if abs(t - f / fps) < tol]; hit = bool(c)
                    if c: left[int(k)].remove(min(c, key=lambda t: abs(t - f / fps))); ok += 1
                    if what == 'drums' and thr == .4: per[k] += (hit, 1, 0)
                if what == 'drums' and thr == .4:
                    for _, k in truth: per[k, 2] += 1
                g = got[thr]; g[0] += ok; g[1] += len(P); g[2] += len(truth)
    torch.backends.cudnn.benchmark = bench; model.train(); r = {t: 2 * a / max(1, b + c) for t, (a, b, c) in got.items()}; t = max(r, key=r.get); a, b, c = got[t]; return r[t], t, a / max(1, b), a / max(1, c), np.round(2 * per[:, 0] / np.maximum(1, per[:, 1] + per[:, 2]), 3)


def bend(x, fast, n):
    """Played faster or slower: another pitch and another body, as if the sound came from a different instrument."""
    return x[:n] if fast == 1 else np.interp(np.arange(n) * fast, np.arange(len(x)), x).astype(np.float32)


def dress(x, rate):
    """Another tone for every clip: a random equaliser, now and then some drive, and a little hiss. The notes stay the same."""
    b, n = x.shape; f = torch.fft.rfftfreq(n, 1 / rate, device=x.device).clamp(min=30); at = (torch.log2(f / 30) / 8.6 * 8).clamp(0, 7.999); g = torch.randn(b, 9, device=x.device) * 6 * (torch.rand(b, 1, device=x.device) < .7)
    i = at.long(); w = at - i; y = torch.fft.irfft(torch.fft.rfft(x) * 10 ** ((g[:, i] * (1 - w) + g[:, i + 1] * w).clamp(-20, 14) / 20), n); top = y.abs().amax(1, keepdim=True) + 1e-6; was = x.abs().amax(1, keepdim=True)
    d = 1 + 4 * torch.rand(b, 1, device=x.device); y = y / top; y = torch.where(torch.rand(b, 1, device=x.device) < .2, torch.tanh(d * y) / torch.tanh(d), y)
    return y * was + torch.randn_like(y) * was * 10 ** (-(45 + 35 * torch.rand(b, 1, device=x.device)) / 20)


def ahead(make, workers=2, deep=8):
    """Batches made beforehand on the processor, so the graphics card never waits. make(rng) gives arrays."""
    import queue, threading
    q = queue.Queue(deep)

    def work(seed):
        rng = np.random.default_rng([seed, int(time.time())])
        while True: q.put([torch.from_numpy(z).pin_memory() for z in make(rng)])
    for k in range(workers): threading.Thread(target=work, args=(k,), daemon=True).start()
    while True: yield [z.cuda(non_blocking=True) for z in q.get()]


class Cool:
    """Keeps the graphics card cool: rests a little after every step so it stays near `aim`, and stops at `limit` until it is back at `calm`. No reading: it rests half of the time."""
    def __init__(s, aim=78, limit=84, calm=70):
        import threading
        s.aim, s.limit, s.calm, s.rest, s.hot, s.now, s.top, s.stops = aim, limit, calm, .1, False, 0, 0, 0; threading.Thread(target=s._watch, daemon=True).start()

    def _watch(s):
        import subprocess
        while True:
            try: s.now = int(subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader'], capture_output=True, text=True, timeout=10, creationflags=0x08000000).stdout.split()[0])
            except Exception: s.now = 0
            s.top = max(s.top, s.now)
            if not s.now: s.rest = .3
            else: s.rest = min(1.5, max(0., s.rest + .02 * (s.now - s.aim)))
            if s.now >= s.limit and not s.hot: s.hot = True; s.stops += 1
            if s.hot and 0 < s.now <= s.calm: s.hot = False
            time.sleep(4)

    def step(s):
        torch.cuda.synchronize(); time.sleep(s.rest)
        while s.hot: time.sleep(1)

    def __str__(s): return f'{s.now} C, highest {s.top}, rest {s.rest:.2f} s, stops {s.stops}'


def follow(slow, model, w):
    """The slow average of the weights, in one go."""
    now = model.state_dict(); f = [k for k, v in now.items() if v.is_floating_point()]; torch._foreach_lerp_([slow[k] for k in f], [now[k] for k in f], 1 - w)
    for k, v in now.items():
        if not v.is_floating_point(): slow[k].copy_(v)


def grow(small, big):
    """Puts what a small note ear knows into a wider one: at first it says the same, the new channels have room to learn."""
    d = big.state_dict(); c, w = small['first.weight'].shape[0], small['down.weight'].shape[0]; h, H, W = w // 2, d['down.weight'].shape[0] // 2, d['down.weight'].shape[0]
    for k, v in small.items():
        t = d[k]
        if k.startswith('time.'):                                  # three gates, one under the other
            for g in range(3):
                if v.ndim == 2: t[g * H:g * H + h] = 0; t[g * H:g * H + h, :v.shape[1]] = v[g * h:g * h + h]
                else: t[g * H:g * H + h] = v[g * h:g * h + h]
        elif k == 'out.weight': t[:] = 0; t[:, :h] = v[:, :h]; t[:, H:H + h] = v[:, h:2 * h]; t[:, 2 * H:2 * H + w] = v[:, 2 * h:]
        elif v.ndim == 4 and v.shape[1] not in (1, 27): n, m = v.shape[:2]; t[:n] = 0; t[:n, :m] = v
        elif v.ndim: t[:v.shape[0]] = v
        else: t.copy_(v)
    big.load_state_dict(d); return big


if __name__ == '__main__':
    what, folder, out, minutes = sys.argv[1], Path(sys.argv[2]), sys.argv[3], float(sys.argv[4]); torch.backends.cudnn.benchmark = True; rng = np.random.default_rng(0)
    rate, hop = (ears.RATE, ears.HOP) if what == 'notes' else (44100, 441); fps = rate / hop; X, Y = load(folder / 'learn', what); Xt, Yt = load(folder / 'test', what); Xr, Yr = load(folder / 'real-check', what) if list((folder / 'real-check').glob(what + '-*.npz')) else (None, None); print(len(X), 'pieces to learn from,', len(Xt), 'to test', flush=True)
    model = (ears.NoteEar if what == 'notes' else ears.DrumEar)().cuda(); print(sum(p.numel() for p in model.parameters()) / 1e6, 'million numbers'); resume = Path(out)
    if '--on' in sys.argv:
        d = torch.load(out, map_location='cpu', weights_only=True)
        if what == 'notes': model = ears.NoteEar(*(d[k].shape[0] for k in ('first.weight', 'down.weight'))).cuda()
        model.load_state_dict(d)
    if '--grow' in sys.argv:                                       # --grow <small.pt> <channels> <wide>: a bigger ear that starts from a small one
        g = sys.argv.index('--grow'); model = grow(torch.load(sys.argv[g + 1], map_location='cpu', weights_only=True), ears.NoteEar(int(sys.argv[g + 2]), int(sys.argv[g + 3]))).cuda(); print('grown to', sum(p.numel() for p in model.parameters()) / 1e6, 'million')
    opt = torch.optim.AdamW(model.parameters(), 2e-3 if '--on' not in sys.argv else 1e-3, weight_decay=1e-2, fused=True); sc = torch.amp.GradScaler('cuda'); B = int(sys.argv[sys.argv.index('--batch') + 1]) if '--batch' in sys.argv else 8 if what == 'notes' else 12; n = int((float(sys.argv[sys.argv.index("--long") + 1]) if "--long" in sys.argv else 4 if what == "notes" else 6) * rate) // hop * hop; frames = n // hop + 1; t0 = last = time.time(); step = 0; best = 0; avg = []
    slow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    names = [(f.name, len(np.load(f)['y'])) for f in sorted((folder / 'learn').glob(f'{what}-*.npz')) if '.part' not in f.name]; begin = np.cumsum([0] + [k for _, k in names])
    held = {str(n).split('-')[1] for f in (folder / 'real-check').glob(what + '-*.npz') for n in np.load(f)['names']}          # whole songs that only choose the best moment. What is never touched here is real-test
    free = np.array([not (held and 'names' in (z := np.load(folder / 'learn' / f)).files and str(z['names'][j]).split('-')[1] in held) if f.startswith(what + '-8') and len(f) == 19 else True for f, k in names for j in range(k)])
    real = np.array([begin[i] + j for i, (f, k) in enumerate(names) if f.startswith(what + '-8') and len(f) == 19 for j in range(k)], int); real = real[free[real]] if len(real) else real; free = np.flatnonzero(free)
    print(len(real), 'of them from real trackouts: 2 of 5 are taken there;', len(X) - len(free), 'held back to check', flush=True)

    def batch(rng):
        x = np.zeros((B, n), np.float32); A = np.zeros((B, frames, ears.KEYS if what == 'notes' else 6), np.float32); S = np.zeros_like(A)
        for b in range(B):
            for layer in range(2 if what == 'notes' and rng.random() < .25 else 1):
                i = int(rng.choice(real)) if len(real) and rng.random() < .4 else int(rng.choice(free)); k = int(rng.integers(-4, 5)) if what == 'notes' and rng.random() < .6 else 0; fast = 2 ** (k / 12); m = int(np.ceil(n * fast)) + 2; a = int(rng.integers(0, X.shape[1] - m)); y = bend(X[i, a:a + m].astype(np.float32), fast, n) / 32000 * 10 ** (rng.uniform(-18 if layer == 0 else -12, 0) / 20); q = [[t[0] - a / rate] + ([t[1] - a / rate] if what == 'notes' else []) + list(t[2 if what == 'notes' else 1:]) for t in Y[i] if (t[1] if what == 'notes' else t[0]) > a / rate and t[0] < (a + n) / rate]
                if what == 'notes' and k: q = [[t[0] / fast, t[1] / fast, t[2] + k] + list(t[3:]) for t in q]
                u, v = paint(what, q, frames, fps); x[b] += y; A[b] = np.maximum(A[b], u); S[b] = np.maximum(S[b], v)
        return x, A, S
    feed = ahead(batch); cool = Cool()
    while (now := time.time() - t0) < minutes * 60:
        p = now / minutes / 60; lr = (2e-3 if '--on' not in sys.argv else 1e-3) * min(1, step / 300) * (.5 + .5 * np.cos(np.pi * p)) + 1e-6
        for g in opt.param_groups: g['lr'] = lr
        x, A, S = next(feed)
        if what == 'notes': x = dress(x, rate)
        with torch.autocast('cuda', torch.float16): o = model(x)
        o = o.float(); pr = torch.sigmoid(o[:, 0]); l = F.binary_cross_entropy_with_logits(o[:, 0], A, reduction='none') * (1 + 4 * A) * ((A - pr).abs() + .05); loss = l.sum() / (A.sum() + 50)
        if what == 'notes': loss = loss + .5 * (F.binary_cross_entropy_with_logits(o[:, 1], S, reduction='none') * (1 + S)).sum() / (S.sum() + 500)
        opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); sc.step(opt); sc.update(); step += 1; avg.append(loss.detach())
        w = min(.998, step / (step + 20))
        follow(slow, model, w); cool.step()
        if time.time() - last > 240 or (time.time() - t0) >= minutes * 60:
            fast = {k: v.clone() for k, v in model.state_dict().items()}; model.load_state_dict(slow); r = score(model, Xt, Yt, what, fps, rate); print('%5.1f min step %d loss %.4f  F %.3f at %.1f (P %.3f R %.3f)' % ((time.time() - t0) / 60, step, torch.stack(avg).mean().item(), *r[:4]), r[4] if what == 'drums' else '', cool, 'scale %d' % sc.get_scale(), flush=True); avg = []
            good = r[0]
            if Xr is not None: z = score(model, Xr, Yr, what, fps, rate); good = (good + z[0]) / 2; print('          real songs held back  F %.3f at %.1f (P %.3f R %.3f)' % z[:4], z[4] if what == 'drums' else '', flush=True)
            if good > best: best = good; torch.save(slow, out + '.tmp'); Path(out + '.tmp').replace(out)
            model.load_state_dict(fast); last = time.time()
