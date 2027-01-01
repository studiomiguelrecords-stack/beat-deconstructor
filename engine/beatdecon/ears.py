"""The trained ears: which note or drum starts when. Small own networks, taught by tools/teach.py on pieces from tools/school.py."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RATE, HOP, LOW, KEYS = 22050, 256, 21, 88                 # 86 moments a second, piano range
FPS = RATE / HOP
HERE = Path(__file__).parent


class Sight(nn.Module):
    """Sound to pictures: loudness over pitch, with a short, a middle and a long look."""
    def __init__(s, rate, hop, sizes, per, low, bins):
        super().__init__(); s.hop, s.sizes = hop, sizes
        for n in sizes:
            f = torch.arange(n // 2 + 1) * rate / n; c = 440 * 2 ** ((low + torch.arange(bins) / per - 69) / 12); w = torch.maximum(c * (2 ** (1 / per / 12) - 1), torch.tensor(rate / n))      # never narrower than what this look can tell apart
            m = torch.clamp(1 - (f[None] - c[:, None]).abs() / w[:, None], min=0); s.register_buffer(f'm{n}', (m / (m.sum(1, keepdim=True) + 1e-6)).T.contiguous(), False); s.register_buffer(f'w{n}', torch.hann_window(n), False)

    def forward(s, x):
        out = []
        for n in s.sizes: X = torch.stft(F.pad(x[:, None], (n // 2, n // 2), mode='reflect')[:, 0], n, s.hop, window=getattr(s, f'w{n}'), center=False, return_complex=True).abs() * 2 / n; out.append(X.transpose(1, 2) @ getattr(s, f'm{n}'))
        return (torch.log10(torch.stack(out, 1) + 1e-5) + 5) / 2.5 - 1                # batch, looks, time, pitch


class Step(nn.Module):
    def __init__(s, c, dt=1, df=1, kf=3):
        super().__init__(); s.a = nn.Conv2d(c, c, (3, kf), padding=(dt, df * (kf // 2)), dilation=(dt, df), bias=False); s.b = nn.Conv2d(c, c, 1, bias=False); s.n, s.m = nn.BatchNorm2d(c), nn.BatchNorm2d(c)

    def forward(s, x): return x + s.m(s.b(F.silu(s.n(s.a(x)))))


class Light(nn.Module):
    """The same idea, twelve times cheaper: every channel looks around alone, then they talk."""
    def __init__(s, c, dt=1, df=1, kt=3, kf=5):
        super().__init__(); s.a = nn.Conv2d(c, c, (kt, kf), padding=(dt * (kt // 2), df * (kf // 2)), dilation=(dt, df), groups=c, bias=False); s.n = nn.BatchNorm2d(c); s.b = nn.Conv2d(c, c, 1); s.m = nn.BatchNorm2d(c); s.c = nn.Conv2d(c, c, 1)

    def forward(s, x): return x + s.c(F.silu(s.m(s.b(s.n(s.a(x))))))


class NoteEar(nn.Module):
    """Every pitch sees its own overtones side by side, then its neighbours, its octaves and the moments around it."""
    H = (-12, 0, 12, 19.02, 24, 27.86, 31.02, 33.69, 36)
    def __init__(s, c=24, wide=64):
        super().__init__(); s.sight = Sight(RATE, HOP, (1024, 2048, 8192), 3, LOW - 12, 3 * (KEYS + 48)); s.first = nn.Conv2d(3 * len(s.H), c, 1, bias=False); s.n0 = nn.BatchNorm2d(c)
        s.fine = nn.Sequential(Light(c, 1, 1, 5, 7), Light(c, 1, 1, 3, 9)); s.down = nn.Conv2d(c, wide, (4, 3), stride=(2, 3), padding=(1, 0), bias=False); s.n1 = nn.BatchNorm2d(wide)
        s.body = nn.Sequential(*[Light(wide, *a) for a in ((1, 1, 5, 7), (2, 12), (1, 1, 5, 13), (4, 1), (1, 12, 5, 5), (8, 7), (2, 1, 5, 13), (16, 12), (1, 1, 5, 7))]); s.time = nn.GRU(wide, wide // 2, batch_first=True, bidirectional=True); s.out = nn.Linear(2 * wide, 4)

    def forward(s, x):
        v = s.sight(x); z = []; n = 3 * KEYS; T = v.shape[2]; v = F.pad(v, (0, 0, 0, T % 2))
        for h in s.H: a = round(3 * (12 + h)); z.append(v[..., a:a + n])
        v = F.silu(s.n0(s.first(torch.cat(z, 1)))); v = s.body(F.silu(s.n1(s.down(s.fine(v))))); b, c, t, k = v.shape
        q = v.permute(0, 3, 2, 1).reshape(b * k, t, c); g, _ = s.time(q); return s.out(torch.cat([g, q], 2)).view(b, k, 2 * t, 2).permute(0, 3, 2, 1)[:, :, :T]             # two moments from every step; batch, (start, sounding), time, key


class DrumEar(nn.Module):
    """kick, snare, closed hat, open hat, crash, percussion: does it start now, and how loud."""
    N = 6
    def __init__(s, c=32, wide=160):
        super().__init__(); s.sight = Sight(44100, 441, (1024, 2048, 4096), 1, 24, 112); s.a = nn.Conv2d(6, c, 3, padding=1, bias=False); s.n = nn.BatchNorm2d(c); s.b = nn.Sequential(Step(c), nn.MaxPool2d((1, 2)), Step(c, 1, 1, 5), nn.MaxPool2d((1, 2)), Step(c, 2, 1, 5), nn.MaxPool2d((1, 2)), Step(c, 4, 1, 5)); s.c = nn.Linear(c * 14, wide); s.g = nn.GRU(wide, 96, num_layers=2, batch_first=True, bidirectional=True, dropout=.2); s.out = nn.Linear(192 + wide, 2 * s.N)

    def forward(s, x):
        v = s.sight(x); d = F.pad(v[:, :, 1:] - v[:, :, :-1], (0, 0, 1, 0)); v = s.b(F.silu(s.n(s.a(torch.cat([v, d * 2], 1))))); b, c, t, f = v.shape; q = F.silu(s.c(v.permute(0, 2, 1, 3).reshape(b, t, c * f))); g, _ = s.g(q); return s.out(torch.cat([g, q], 2)).view(b, t, 2, s.N).permute(0, 2, 1, 3)


class DrumCut(nn.Module):
    """Who owns what in the picture of a drum stem: kick, snare, hats, percussion. The four shares add up to one, so nothing gets lost."""
    FFT, HOP = 2048, 441
    def __init__(s, w=(16, 32, 48, 64, 80)):
        super().__init__(); s.register_buffer('win', torch.hann_window(s.FFT), False); s.first = nn.Conv2d(2, w[0], (3, 5), padding=(1, 2)); s.down, s.up, s.join = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i, (a, b) in enumerate(zip(w, w[1:])): t = 2 if i in (1, 3) else 1; s.down.append(nn.Sequential(Light(a), nn.Conv2d(a, b, (t, 4), stride=(t, 4 if i < 2 else 2), padding=(0, 0 if i < 2 else 1)))); s.up.append(nn.ConvTranspose2d(b, a, (t, 4), stride=(t, 4 if i < 2 else 2), padding=(0, 0 if i < 2 else 1))); s.join.append(Light(a))
        s.time = nn.GRU(w[-1] * 16, 128, batch_first=True, bidirectional=True); s.back = nn.Linear(256, w[-1] * 16); s.mid = Light(w[-1], 2); s.out = nn.Conv2d(w[0], 4, 1)

    def spectrum(s, x): return torch.stft(x, s.FFT, s.HOP, window=s.win, return_complex=True).transpose(1, 2)           # batch, time, pitch

    def forward(s, S):
        m = torch.log10(S.abs()[:, :, :1024] + 1e-3) / 2; T = m.shape[1]; m = F.pad(m[:, None], (0, 0, 0, -T % 4)); d = F.pad(m[:, :, 1:] - m[:, :, :-1], (0, 0, 1, 0)) * 2; v = s.first(torch.cat([m, d], 1)); keep = []
        for f in s.down: keep.append(v); v = F.silu(f(v))
        b, c, t, f = v.shape; g, _ = s.time(v.permute(0, 2, 1, 3).reshape(b, t, c * f)); v = s.mid(v + s.back(g).view(b, t, c, f).permute(0, 2, 1, 3))
        for f, j, k in zip(reversed(s.up), reversed(s.join), reversed(keep)): v = j(F.silu(f(v)) + k)
        o = s.out(v)[:, :, :T].float(); return torch.cat([o, o[..., -1:]], 3).softmax(1)          # batch, drum, time, pitch
