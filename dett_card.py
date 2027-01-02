"""dettato (KobiMusic, Apache 2.0) on separated stems: pitched notes of bass and the rest, hits of the drums. No instrument names needed, so that stage is left out.
dett.py <folder with song-part.flac> <out>"""
import contextlib,json,sys,time; from pathlib import Path; import numpy as np,torch
from dettato.audio import Audio; from dettato.drums import DrumTranscriber; from dettato.evidence import EvidenceRepairer; from dettato.transcriber import Transcriber; from dettato.grouper import retune
torch.autocast=lambda *a,**k: contextlib.nullcontext()          # full precision everywhere, as in the plugin
class Ear:
    def __init__(s,dev): s.dev=dev; s.tr=Transcriber.from_pretrained(dev); s.rep=EvidenceRepairer.from_pretrained(dev); s.dr=DrumTranscriber.from_pretrained(dev)
    @torch.no_grad()
    def notes(s,x,sr):
        """[start, end, pitch, sureness]"""
        if np.abs(x).max(initial=0)<1e-4: return []
        y=Audio(x.astype('f4'),sr).at(16000); _,_,shift,r=retune.ratio(y); y=retune.resample(y,r) if shift else y; r=r if shift else 1.
        maps,bufs=s.tr.run(y,hop_frac=.25,batch=2,taps=('hidden',),buf_device='cpu' if s.dev=='cuda' and len(y)>60*16000 else None)
        if not all(np.isfinite(np.asarray(v.cpu() if torch.is_tensor(v) else v)).all() for v in maps.values()): raise RuntimeError('empty values')
        n=s.rep.from_run(s.tr,maps,bufs.pop('hidden'))[0]; return [[float(a*r),float(max(b,a+.03)*r),int(k),float(c)] for a,b,k,c in zip(n['onset'],n['offset'],n['pitch'],n['score'])]
    @torch.no_grad()
    def hits(s,x,sr): return [] if np.abs(x).max(initial=0)<1e-4 else [[float(h['onset']),int(h['pitch']),float(h['velocity'])] for h in s.dr.transcribe(Audio(x.astype('f4'),sr).at(44100))]
if __name__=='__main__':
    import soundfile as sf
    I,O=map(Path,sys.argv[1:3]); O.mkdir(exist_ok=True); torch.set_num_threads(4); e=Ear('cuda'); t0=time.time(); R={}
    for f in sorted(I.glob('*.flac')):
        s,p=f.stem.rsplit('-',1); x,sr=sf.read(f,dtype='float32',always_2d=True); R.setdefault(s,{})[p]=(e.hits if p=='drums' else e.notes)(x.mean(1),sr); print(f.stem,len(R[s][p]),'%.0f s'%(time.time()-t0),flush=True)
    assert R; [(O/f'det-{s}.json').write_text(json.dumps(r)) for s,r in R.items()]
