"""Teaches the drum splitter (ears.DrumCut).   python tools/teach_cut.py <school folder> <out.pt> <minutes>
Full precision on purpose: a GTX 16 card makes NaN of half precision here."""
import sys, time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT / 'engine')]
from beatdecon import ears
from teach import Cool, ahead, follow
SR = 44100


def batch(X, rng, B, n):
    """Kick of one song, snare of another: new drum kits all the time."""
    Y = np.zeros((B, 4, n), np.float32)
    for b in range(B):
        i = int(rng.integers(len(X))); a = int(rng.integers(0, X.shape[2] - n)); mixed = rng.random() < .5
        for c in range(4):
            if rng.random() < .1: continue
            j, e = (int(rng.integers(len(X))), int(rng.integers(0, X.shape[2] - n))) if mixed else (i, a); y = X[j, c, e:e + n].astype(np.float32) / 17000 * 10 ** ((rng.uniform(-9, 6) + (0, 0, 3, 6)[c]) / 20)
            if rng.random() < .5: q = rng.uniform(-.6, .6); y = y - q * np.concatenate([[0], y[:-1]])
            Y[b, c] = y
        Y[b] /= (np.abs(Y[b].sum(0)).max() + .05) * 10 ** (rng.uniform(0, 12) / 20)
    return [Y]


def db(t, e): return 10 * torch.log10((t ** 2).sum(-1) / (((t - e) ** 2).sum(-1) + 1e-6) + 1e-6)


if __name__ == '__main__':
    folder, out, minutes = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]); rng = np.random.default_rng(0); X = np.concatenate([np.load(f) for f in sorted((folder / 'learn').glob('parts-*.npy')) if '.part' not in f.name]); Xt = np.load(next((folder / 'test').glob('parts-*.npy'))); m = ears.DrumCut().cuda(); print(len(X), 'pieces,', sum(p.numel() for p in m.parameters()) / 1e6, 'million numbers', flush=True)
    if '--on' in sys.argv: m.load_state_dict(torch.load(out, weights_only=True)); m.out.reset_parameters()
    top = 1.5e-3; opt = torch.optim.AdamW(m.parameters(), top, weight_decay=1e-2, fused=True); n = 3 * SR // 441 * 441; slow = {k: v.detach().clone() for k, v in m.state_dict().items()}; t0 = last = time.time(); step = 0; avg = []; best = -99
    back = lambda S: torch.istft(S.transpose(-1, -2).flatten(0, -3), m.FFT, m.HOP, window=m.win, length=n).view(*S.shape[:-2], n)
    B = 6; feed = ahead(lambda rng: batch(X, rng, B, n)); cool = Cool(); kind = torch.tensor([1., 1., 1.3, 2.]).view(1, 4, 1, 1).cuda()
    while time.time() - t0 < minutes * 60:
        for g in opt.param_groups: g['lr'] = top * min(1, step / 200) * (.5 + .5 * np.cos(np.pi * (time.time() - t0) / minutes / 60)) + 1e-6
        Y, = next(feed); S = m.spectrum(Y.sum(1)); Q = m.spectrum(Y.flatten(0, 1)).view(B, 4, *S.shape[1:])
        M = m(S); E = M * S[:, None]; power = (S.abs() ** 2).sum((1, 2))[:, None]; err = ((E - Q).abs() ** 2).sum((2, 3)); own = (Q.abs() ** 2).sum((2, 3))
        loss = torch.log10((err + 1e-3 * power + 1e-3) / (own + .1 * power + 1e-3)).mean() + .3 * ((E.abs() + 1e-4) ** .4 - (Q.abs() + 1e-4) ** .4).abs().mean()      # in dB for every drum: a quiet one counts as much as a loud one
        who = Q.abs(); who = who / (who.sum(1, keepdim=True) + 1e-5); w = (S.abs() + 1e-5) ** .5; w = w / w.mean((1, 2), keepdim=True)
        loss = loss - (who * (M + 1e-6).log() * kind).sum(1).mul(w).mean()          # who owns each spot: keeps teaching a drum whose share has sunk to nothing
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); step += 1; avg.append(loss.detach()); k_ = min(.998, step / (step + 20))
        follow(slow, m, k_); cool.step()
        if time.time() - last > 180 or time.time() - t0 >= minutes * 60:
            fast = {k: v.clone() for k, v in m.state_dict().items()}; m.load_state_dict(slow); m.eval(); R = []
            with torch.no_grad():
                for i in range(len(Xt)): Y = torch.from_numpy(Xt[i:i + 1, :, :n].astype(np.float32) / 17000).cuda(); Y = Y / (Y.sum(1).abs().max() + .05); S = m.spectrum(Y.sum(1)); d = db(Y[0], back(m(S)[0] * S)); d[(Y[0] ** 2).sum(-1) < .5] = float('nan'); R.append(d.cpu().numpy())
            r = np.nanmedian(np.array(R), 0); print('%5.1f min step %d loss %.4f dB' % ((time.time() - t0) / 60, step, torch.stack(avg).mean().item()), np.round(r, 1), cool, flush=True); avg = []; m.train()
            if r.mean() > best: best = r.mean(); torch.save(slow, out)
            m.load_state_dict(fast); last = time.time()
