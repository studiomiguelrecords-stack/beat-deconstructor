"""YourMT3+ (Chang and others 2024, Apache 2.0, code in yourmt3/): a second pair of ears that writes down the notes of all instruments at once."""
import json, sys, types
from functools import lru_cache
from importlib.machinery import ModuleSpec
import numpy as np
import torch
from scipy.signal import resample_poly
from . import pace
from .audio import ENGINE, Problem

HOME = __import__('pathlib').Path(__file__).parent / 'yourmt3'
FILE = ENGINE / 'models' / 'yourmt3.pt'
SISTER = ENGINE / 'models' / 'yourmt3-shifted.pt'         # the same network, but trained with shifted pitch: far better on the drums of beats, weaker on notes
RATE, LONG = 16000, 32767                               # it listens to 2.05 seconds at a time
ROOM = 1.3e9                                            # free bytes it wants on a graphics card


class _Plain(torch.nn.Module):
    """What the model needs of PyTorch Lightning when it only listens."""
    global_rank = 1
    def save_hyperparameters(s, *a, **k): pass
    @property
    def device(s): return next(s.parameters()).device


class _Spectrum(torch.nn.Module):
    """torchaudio.transforms.Spectrogram for the one way it is used here."""
    def __init__(s, n_fft, hop_length, window_fn, power): super().__init__(); s.n, s.hop = n_fft, hop_length; s.register_buffer('window', window_fn(n_fft))
    def forward(s, x): return torch.stft(x.flatten(0, -2), s.n, s.hop, window=s.window, center=True, pad_mode='reflect', return_complex=True).abs().unflatten(0, x.shape[:-1])


class _Unused(types.ModuleType):
    """Stands in for libraries that only the training uses."""
    def __init__(s, name): super().__init__(name); s.__spec__ = ModuleSpec(name, None)
    def __getattr__(s, k):
        if k.startswith('__'): raise AttributeError(k)
        return type(k, (), dict(__init__=lambda s, *a, **q: None))


def _code():
    if 'model.ymt3' in sys.modules: return
    import transformers.models.t5.modeling_t5, transformers.models.perceiver.modeling_perceiver        # first: it looks for the real libraries
    for n in ('wandb', 'torchmetrics', 'sklearn', 'sklearn.metrics', 'mir_eval', 'mir_eval.transcription', 'mir_eval.multipitch', 'mir_eval.melody', 'mir_eval.util'): sys.modules.setdefault(n, _Unused(n))
    a = _Unused('torchaudio'); a.transforms = types.SimpleNamespace(Spectrogram=_Spectrum); sys.modules.setdefault('torchaudio', a)
    p = _Unused('pytorch_lightning'); p.LightningModule = _Plain; sys.modules.setdefault('pytorch_lightning', p); sys.path.insert(0, str(HOME))


@lru_cache(1)
def _model(dev, file):
    if not file.is_file(): raise Problem(f'The file {file} is missing.')
    _code()
    from model.ymt3 import YourMT3
    from utils.task_manager import TaskManager
    c = json.loads((HOME / 'settings.json').read_text('utf8')); m = YourMT3(audio_cfg=c['audio_cfg'], model_cfg=c['model_cfg'], shared_cfg=c['shared_cfg'], optimizer=None, task_manager=TaskManager(**c['task']), eval_subtask_key=c['eval_subtask_key'], write_output_dir=None)
    m.load_state_dict(torch.load(file, map_location='cpu', weights_only=True, mmap=True)['state_dict'], strict=True); return m.eval().to(dev)


def listen(x, rate, tick=lambda share: None, file=None):
    """x: mono. file: FILE (if not given) or SISTER. Returns (notes, hits): notes as (start, end, pitch, General MIDI program), hits as (start, General MIDI drum)."""
    from math import gcd
    file = file or FILE; g = gcd(rate, RATE); y = resample_poly(x, RATE // g, rate // g).astype(np.float32); n = max(1, -(-len(y) // LONG)); y = np.pad(y, (0, n * LONG - len(y))).reshape(n, 1, LONG); dev = pace.device(ROOM); many = 8 if dev == 'cuda' else 1; got = []; i = 0
    while i < n:
        pace.breathe(dev); a = _answer(y[i:i + many], dev, file)
        if a is not None: got.append(a); i += many; tick(min(1, i / n)); continue
        torch.cuda.empty_cache()                        # a busy piece filled the card: fewer pieces at once, and only in the end the processor
        if many > 1: many //= 2
        else: rest(); dev = 'cpu'
    from utils.event2note import merge_zipped_note_events_and_ties_to_notes as merge
    from utils.note2event import mix_notes
    tm = _model(dev, file).task_manager; at = [LONG * i / RATE for i in range(n)]
    notes = mix_notes([merge(tm.detokenize_list_batches([a[:, c] for a in got], at, return_events=True)[0])[0] for c in range(tm.num_decoding_channels)])
    return [(float(q.onset), float(q.offset), int(q.pitch), int(q.program)) for q in notes if not q.is_drum], [(float(q.onset), int(q.pitch)) for q in notes if q.is_drum]


def _answer(y, dev, file):
    """The tokens for some pieces, or None when they do not fit on the card."""
    try:
        with torch.inference_mode(): return _model(dev, file).inference(torch.from_numpy(y).to(dev)).cpu().numpy()
    except torch.cuda.OutOfMemoryError:
        return None


def rest():
    """Gives the memory back."""
    _model.cache_clear(); torch.cuda.is_available() and torch.cuda.empty_cache()


def shrink(big):
    """Setup: keeps only the weights of the makers' training file and saves them as SISTER. Everything in it that is not a plain tensor is replaced by nothing."""
    import pickle
    class Empty:
        def __init__(s, *a, **k): pass
        __setstate__ = __setitem__ = append = extend = lambda s, *a: None
    class Reader(pickle.Unpickler):
        def find_class(s, m, n): return super().find_class(m, n) if m.split('.')[0] in ('torch', 'collections') else Empty
    only = types.ModuleType('only_weights'); only.Unpickler, only.load, only.loads = Reader, pickle.load, pickle.loads
    w = {k: v for k, v in torch.load(big, map_location='cpu', weights_only=False, pickle_module=only)['state_dict'].items() if not k.startswith('pitchshift')}
    if len(w) != 655 or not all(isinstance(v, torch.Tensor) for v in w.values()): raise Problem('The second YourMT3+ network is not as expected.')
    part = SISTER.with_suffix('.part'); torch.save(dict(state_dict=w), part); part.replace(SISTER)
