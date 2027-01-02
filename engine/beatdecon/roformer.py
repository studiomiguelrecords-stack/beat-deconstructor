"""BS-RoFormer (Lu, Wang, Kong, Hung 2023): cuts the spectrum in 62 bands and looks along time and across bands in turns.
Only what is needed to run the six-stem weights. Layout of the weights after Phil Wang's BS-RoFormer (MIT)."""
import torch
import torch.nn.functional as F
from torch import nn
from . import pace

BANDS = [2] * 24 + [4] * 12 + [12] * 8 + [24] * 8 + [48] * 8 + [128, 129]
STEMS = ['bass', 'drums', 'other', 'vocals', 'guitar', 'piano']
SIZE, FFT, HOP = 588800, 2048, 512


class Norm(nn.Module):
    def __init__(self, d): super().__init__(); self.gamma = nn.Parameter(torch.ones(d)); self.k = d ** .5
    def forward(self, x): return F.normalize(x, dim=-1) * self.k * self.gamma


class Turn(nn.Module):
    """Tells attention how far apart two places are."""
    def __init__(self, d): super().__init__(); self.freqs = nn.Parameter(torch.zeros(d // 2))

    def forward(self, x):
        a = torch.arange(x.shape[-2], device=x.device, dtype=torch.float32)[:, None] * self.freqs.float(); c, s = a.cos().to(x.dtype), a.sin().to(x.dtype); u, v = x[..., ::2], x[..., 1::2]
        return torch.stack((u * c - v * s, v * c + u * s), -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, d, heads, dh):
        super().__init__(); self.h = heads; self.norm = Norm(d); self.rotary_embed = Turn(dh); self.to_qkv = nn.Linear(d, heads * dh * 3, bias=False)
        self.to_gates = nn.Linear(d, heads); self.to_out = nn.Sequential(nn.Linear(heads * dh, d, bias=False))

    def forward(self, x):
        x = self.norm(x); b, n, _ = x.shape; q, k, v = self.to_qkv(x).view(b, n, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(self.rotary_embed(q), self.rotary_embed(k), v) * self.to_gates(x).transpose(1, 2)[..., None].sigmoid()
        return self.to_out(o.transpose(1, 2).flatten(2))


class Feed(nn.Module):
    def __init__(self, d): super().__init__(); self.net = nn.Sequential(Norm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Identity(), nn.Linear(4 * d, d))
    def forward(self, x): return self.net(x)


class Block(nn.Module):
    def __init__(self, d, heads, dh): super().__init__(); self.layers = nn.ModuleList([nn.ModuleList([Attention(d, heads, dh), Feed(d)])])

    def forward(self, x):
        out = []
        for p in x.split(32 if x.shape[1] > 100 else 384):           # rows never meet, so a few at a time gives the same answer with less memory
            for a, f in self.layers: p = p + a(p); p = p + f(p)
            out.append(p)
        return torch.cat(out)


class Split(nn.Module):
    def __init__(self, d): super().__init__(); self.to_features = nn.ModuleList([nn.Sequential(Norm(4 * b), nn.Linear(4 * b, d)) for b in BANDS])
    def forward(self, x): return torch.stack([f(p) for f, p in zip(self.to_features, x.split([4 * b for b in BANDS], -1))], -2)


class Mask(nn.Module):
    def __init__(self, d):
        super().__init__(); self.to_freqs = nn.ModuleList([nn.Sequential(nn.Sequential(nn.Linear(d, 4 * d), nn.Tanh(), nn.Linear(4 * d, 8 * b)), nn.GLU(-1)) for b in BANDS])
    def forward(self, x): return torch.cat([f(p) for f, p in zip(self.to_freqs, x.unbind(-2))], -1)


class RoFormer(nn.Module):
    def __init__(self, d=256, depth=12, heads=8, dh=64):
        super().__init__(); self.band_split = Split(d); self.layers = nn.ModuleList([nn.ModuleList([Block(d, heads, dh), Block(d, heads, dh)]) for _ in range(depth)])
        self.final_norm = Norm(d); self.mask_estimators = nn.ModuleList([Mask(d) for _ in STEMS])

    def forward(self, x):
        """(2, samples) to (stems, 2, samples)"""
        w = torch.hann_window(FFT, device=x.device); S = torch.stft(x, FFT, HOP, window=w, return_complex=True)          # 2 f t
        z = torch.view_as_real(S).permute(2, 1, 0, 3).flatten(1)                                                       # t (f s c)
        z = self.band_split(z)                                                                                         # t band d
        for along, across in self.layers: z = along(z.transpose(0, 1)).transpose(0, 1); z = across(z)
        z = self.final_norm(z); out = []
        for m in self.mask_estimators:
            k = m(z).float(); k = torch.view_as_complex(k.view(len(k), -1, 2, 2).contiguous()).permute(2, 1, 0)
            out.append(torch.istft(S * k, FFT, HOP, window=w, length=x.shape[-1]).cpu())
        return torch.stack(out)


def load(path, device):
    w = torch.load(path, map_location='cpu', weights_only=True, mmap=True); w = w.get('state_dict', w); m = RoFormer(); m.load_state_dict(w, strict=True); return m.eval().to(device)


def split(x, path, say=lambda s: None, overlap=1.25):
    """x: numpy (samples, 2) to {stem: numpy (samples, 2)}. Takes the graphics card when there is one with enough memory."""
    dev = pace.device(2.2e9)
    try: return _split(x, path, say, overlap, dev)
    except torch.cuda.OutOfMemoryError: pass
    torch.cuda.empty_cache(); return _split(x, path, say, overlap, 'cpu')      # outside of the except, which would keep the card's memory


def _split(x, path, say, overlap, dev):
    m = load(path, dev); t = torch.from_numpy(x.T.copy()).float(); n = t.shape[1]; step = int(SIZE / overlap) // HOP * HOP; edge = SIZE - step
    t = F.pad(t, (edge, edge + SIZE)); out = torch.zeros(len(STEMS), 2, n); total = torch.zeros(n); fade = SIZE // 10
    win = torch.ones(SIZE); r = torch.linspace(0, 1, fade + 1)[1:]; win[:fade] = r; win[-fade:] = r.flip(0)
    starts = list(range(0, n + edge, step))
    with torch.inference_mode():
        for i, a in enumerate(starts):
            pace.breathe(dev); y = m(t[:, a:a + SIZE].to(dev)); lo = max(0, edge - a); hi = min(SIZE, n + edge - a); s = slice(a + lo - edge, a + hi - edge)
            out[..., s] += y[..., lo:hi] * win[lo:hi]; total[s] += win[lo:hi]; say((i + 1) / len(starts))
    out /= total; del m
    if dev == 'cuda': torch.cuda.empty_cache()
    return {k: out[i].numpy().T for i, k in enumerate(STEMS)}
