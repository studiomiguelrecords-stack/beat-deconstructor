# the sibling of our YourMT3+ network (trained with pitch shifting) on the choosing songs only
import sys,json,time; from pathlib import Path; T=Path(sys.argv[1]); sys.path[:0]=['engine','tests','tools']
import numpy as np,soundfile as sf; from beatdecon import ymt; ymt.FILE=T/'ps2/ps2.pt'; t0=time.time(); import song
def go(name,S):
    f=T/f'ps2-out/{name}.json'
    if f.exists(): return
    r={}
    for k,v in S.items(): a,h=ymt.listen(v,44100); r[k]=dict(notes=a,hits=h)
    f.write_text(json.dumps(r,default=float)); print(name,{k:(len(v['notes']),len(v['hits'])) for k,v in r.items()},'%.0f s'%(time.time()-t0),flush=True)
for sd in range(211,221):                      # the very sound the other network heard (hear_beats.py)
    if (T/f'ps2-out/beats-{sd}.json').exists(): continue
    parts,tr,bpm=song.real(sd); mix=sum(parts.values()); f=T/f'fission/ours-{sd}.npz'; f=f if f.exists() else T/f'fresh/{sd}.npz'; A={k:v.astype('f4') for k,v in np.load(f).items()}; z=np.zeros(len(mix),'f4')
    go(f'beats-{sd}',dict(whole=mix.mean(1),bass=A.get('bass',z[:,None]).mean(1),drums=A.get('drums',z[:,None]).mean(1),other=sum((v for k,v in A.items() if k not in('drums','bass')),z[:,None]).mean(1)))
for s in json.loads((T/'oldsongs/groups.json').read_text())['choose']: x,_=sf.read(T/f'oldsongs/{s}/mix.flac',dtype='float32',always_2d=True); go(f'slakh-{s}',dict(whole=x.mean(1)))
