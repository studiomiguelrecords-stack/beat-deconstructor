"""One whole song through the engine: our ears, YourMT3+ on the whole song and on every stem. full.py <number> <songs> <out>"""
import json,sys,time; from pathlib import Path; sys.path.insert(0,'app/engine')
import numpy as np,soundfile as sf,torch; from beatdecon import split,listen as L,ymt,rhythm
n,I,O=int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]); g=json.loads((I/'groups.json').read_text()); s=(g['choose']+g['final'])[n]; O.mkdir(exist_ok=True); torch.set_num_threads(4); t0=time.time(); lap={}
def say(k): lap[k]=round(time.time()-t0); print(k,lap[k],flush=True)
x,sr=sf.read(I/s/'mix.flac',dtype='float32',always_2d=True); assert sr==44100; x=np.repeat(x,2,1) if x.shape[1]==1 else x[:,:2]
if float(sys.argv[4]): x=x[30*sr:int((30+float(sys.argv[4]))*sr)]
r=rhythm.analyze_audio(x.mean(1)[::2],song=False); say('tempo'); A=split.split(x); say('split'); z=np.zeros_like(x)
S=dict(whole=x.mean(1),bass=A.get('bass',z).mean(1),drums=A.get('drums',z).mean(1),other=sum((v for k,v in A.items() if k not in('drums','bass','vocals')),z).mean(1)); S['nodrums']=S['bass']+S['other']
for k in ('bass','drums','other'): sf.write(O/f'{s}-{k}.flac',np.clip(S[k],-1,1),sr)
ours={k:L.notes(S[k],single=k=='bass',low=21,high=67 if k=='bass' else 108) for k in('bass','other')}; ours['drums']=sum(L.drums(S['drums'],L.cut(A.get('drums',z))).values(),[]); say('ours'); Y={}
for k,v in S.items(): a,h=ymt.listen(v,sr); Y[k]=dict(notes=a,hits=h); say('YourMT3+ '+k)
both={k:L.both(S[k],Y[k]['notes'],low=21,high=67 if k=='bass' else 108) for k in('bass','other')}; say('both')
(O/f'{s}.json').write_text(json.dumps(dict(song=s,group='choose' if n<12 else 'final',seconds=len(x)/sr,bpm=float(r['bpm']),steady=float(r['steady']),stems=sorted(A),ours=ours,ymt=Y,both=both,laps=lap),default=float))
