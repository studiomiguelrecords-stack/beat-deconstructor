"""Keeps the computer usable while a song is taken apart: the card when it has room, the processor otherwise, and a short pause when the card gets too hot.
Nothing here changes a result, only when it is ready."""
import os, shutil, subprocess, time
import torch

HOT, COOL = 84, 76                                      # degrees: pause from here, go on from here
_last = [0., 0]


def gently():
    """Other programs go first, and one processor core stays free for them."""
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2 - 1))
    if os.name == 'nt':
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)


def device(need):
    """The card if `need` bytes are free on it, else the processor."""
    if not torch.cuda.is_available(): return 'cpu'
    if torch.cuda.mem_get_info()[0] <= need: torch.cuda.empty_cache()      # PyTorch keeps what the step before used: then the card only looks full
    return 'cuda' if torch.cuda.mem_get_info()[0] > need else 'cpu'


def heat():
    """Degrees of the card, 0 when nobody can tell. Asks at most every 4 seconds."""
    if time.time() - _last[0] < 4: return _last[1]
    tool = shutil.which('nvidia-smi'); c = 0
    if tool:
        try: c = int(subprocess.run([tool, '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout.split()[0])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError): pass
    _last[:] = time.time(), c; return c


def breathe(dev, longest=120):
    """Between two pieces of work on the card: waits while it is too hot."""
    if dev != 'cuda' or heat() < HOT: return
    t0 = time.time()
    while heat() > COOL and time.time() - t0 < longest: time.sleep(2)
