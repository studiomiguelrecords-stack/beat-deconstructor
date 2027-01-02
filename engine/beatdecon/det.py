"""dettato (Nathan Mills, KobiMusic 2026, Apache 2.0): a small third pair of ears for the separated stems. Notes of the bass and the rest, hits of the drums; naming instruments is left out."""
import contextlib, os
from functools import lru_cache
import numpy as np
import torch
from . import pace
from .audio import ENGINE, Problem

HOME = ENGINE / 'models' / 'dettato'
FILES = [f'{d}/{f}' for d in ('dettato', 'dettato-evidence', 'dettato-drums') for f in ('config.json', 'model.safetensors')]
ROOM = 1.8e9                                            # free bytes it wants on a graphics card
RATE = 16000


@lru_cache(1)
def _model(dev):
    if not all((HOME / f).is_file() for f in FILES): raise Problem(f'The files in {HOME} are missing.')
    os.environ['DETTATO_WEIGHTS'] = str(HOME)
    from dettato.drums import DrumTranscriber
    from dettato.evidence import EvidenceRepairer
    from dettato.transcriber import Transcriber
    return Transcriber.from_pretrained(dev), EvidenceRepairer.from_pretrained(dev), DrumTranscriber.from_pretrained(dev)


@contextlib.contextmanager
def _full():
    """Full precision: a GTX 16 gives empty values in half."""
    was = torch.autocast; torch.autocast = lambda *a, **k: contextlib.nullcontext()
    try: yield
    finally: torch.autocast = was


def _try(work):
    """On the card when it has room, else on the processor."""
    dev = pace.device(ROOM); pace.breathe(dev)
    try:
        with torch.no_grad(): return _run(work, dev)
    except (torch.cuda.OutOfMemoryError, FloatingPointError):
        if dev == 'cpu': raise
    rest()
    with torch.no_grad(): return _run(work, 'cpu')


def _run(work, dev):
    models = _model(dev)                                # loaded before the switch: its code names torch.autocast while loading
    with _full(): return work(*models, dev)


def notes(x, rate):
    """x: mono stem. [(start, end, pitch)]"""
    if np.abs(x).max(initial=0) < 1e-4: return []
    def work(ear, repair, _, dev):
        from dettato.audio import Audio
        from dettato.grouper import retune
        y = Audio(x.astype(np.float32), rate).at(RATE); _, _, shift, r = retune.ratio(y); y, r = (retune.resample(y, r), r) if shift else (y, 1.)
        maps, more = ear.run(y, hop_frac=.25, batch=2, taps=('hidden',), buf_device='cpu' if dev == 'cuda' and len(y) > 60 * RATE else None)
        if not all(np.isfinite(v).all() for v in maps.values()): raise FloatingPointError('empty values')
        n = repair.from_run(ear, maps, more.pop('hidden'))[0]
        return [(float(a * r), float(max(b, a + .03) * r), int(k)) for a, b, k in zip(n['onset'], n['offset'], n['pitch'])]
    return _try(work)


def hits(x, rate):
    """x: mono drum stem. [(start, General MIDI drum)]"""
    if np.abs(x).max(initial=0) < 1e-4: return []
    def work(_, __, drums, dev):
        from dettato.audio import Audio
        return [(float(h['onset']), int(h['pitch'])) for h in drums.transcribe(Audio(x.astype(np.float32), rate).at(44100))]
    return _try(work)


def rest():
    """Gives the memory back."""
    _model.cache_clear(); torch.cuda.is_available() and torch.cuda.empty_cache()
