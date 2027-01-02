"""New songs through the plugin's own engine on any computer: only listening, no scores, no answers.
    star_cloud.py run <folder of the plugin> <out> <songs at once per card> <ids, for example 0-13,60-40>
Songs: star.json, single files inside STAR Drums on Zenodo. Every finished song is one small file, so a stop loses little."""
import json,os,struct,subprocess,sys,time,urllib.request,zlib; from pathlib import Path
J=json.loads((Path(__file__).resolve().parent/'star.json').read_text())
def ids(s): return [i for q in s.split(',') for a,b in [(q.split('-')+q.split('-'))[:2]] for i in (range(int(a),int(b)+1) if int(a)<=int(b) else range(int(a),int(b)-1,-1))]
def get(a,b):
    out=b''; at=0
    for u,n in J['parts']:
        x,y=max(a,at)-at,min(b,at+n)-at; at+=n
        if x>=y: continue
        for wait in (0,5,30,90):
            time.sleep(wait)
            try: d=urllib.request.urlopen(urllib.request.Request(u,headers={'Range':f'bytes={x}-{y-1}','User-Agent':'python-urllib (research, single files)'}),timeout=120).read(); break
            except Exception as e: err=e
        else: raise err
        assert len(d)==y-x; out+=d
    return out
def song(i):
    q=J['songs'][i]; d=get(q['at'],q['at']+30+len(q['name'].encode())+300+q['packed']); a,b=struct.unpack('<HH',d[26:30]); d=d[30+a+b:30+a+b+q['packed']]; d=d if q['method']==0 else zlib.decompress(d,-15); assert len(d)==q['size'] and zlib.crc32(d)==q['crc'],'damaged'; return d
def work(app,out,which):
    sys.path.insert(0,str(app/'engine')); import numpy as np,soundfile as sf; from beatdecon import audio,main,rhythm,split,pace,listen as ear; SR=audio.SR; (out/'stems').mkdir(parents=True,exist_ok=True)
    if os.name=='nt': pace.gently()
    for i in which:
        try: os.close(os.open(out/f'{i}.taken',os.O_CREAT|os.O_EXCL))
        except FileExistsError: continue
        try:
            t=time.time(); f=out/f'{i}.flac'; f.write_bytes(song(i)); x=audio.decode(f); f.unlink(); t1=time.time()
            r=rhythm.analyze_audio(audio.resample_poly(x.mean(1),1,2).astype(np.float32),song=False); s=split.split(x); t2=time.time()
            bar=240/r['bpm']; pad=(-r['t0'])%bar; pad=0 if bar-pad<.02 or pad<.001 else pad; z=np.zeros((int(round(pad*SR)),2),np.float32); full=int(round(np.ceil((len(z)+len(x))/SR/bar-1e-4)*bar*SR)); tail=np.zeros((max(0,full-len(z)-len(x)),2),np.float32); shift=lambda v: np.concatenate([z,v,tail]); x=shift(x); s={k:shift(v) for k,v in s.items()}      # as in main.make
            four=ear.cut(s['drums']) if 'drums' in s else None; heard=main.ask(x,s,four,['drums']*('drums' in s)+[p for p in main.ORDER if p not in main.DRUMS and p!='vocals'],lambda v: None)
            if 'drums' in s: sf.write(out/'stems'/f'{i}.flac',np.clip(s['drums'],-1,1),SR)
            (out/f'{i}.part').write_text(json.dumps(dict(id=i,name=J['songs'][i]['name'],seconds=len(x)/SR,bpm=r['bpm'],steady=r['steady'],pad=len(z)/SR,stems=sorted(s),heard=heard))); os.replace(out/f'{i}.part',out/f'{i}.json'); print(f'song {i}: {len(x)/SR:.0f} s of music, fetched {t1-t:.0f}, split {t2-t1:.0f}, heard {time.time()-t2:.0f} s',flush=True)
        except Exception as e: (out/f'{i}.taken').unlink(missing_ok=True); print(f'song {i} FAILED {type(e).__name__}: {str(e)[:300]}',flush=True)
if __name__=='__main__':
    do,app,out=sys.argv[1],Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve(); out.mkdir(parents=True,exist_ok=True)
    if do=='work': work(app,out,ids(sys.argv[4])); sys.exit()
    try: n=len(subprocess.run(['nvidia-smi','-L'],capture_output=True,text=True).stdout.split('\n'))-1
    except OSError: n=0
    for q in out.glob('*.taken'):
        if not q.with_suffix('.json').exists(): q.unlink()
    P=[subprocess.Popen([sys.executable,'-W','ignore',__file__,'work',str(app),str(out),sys.argv[5]],env=dict(os.environ,PYTHONUTF8='1',**({'CUDA_VISIBLE_DEVICES':str(k%n)} if n else {}))) for k in range(max(1,n)*int(sys.argv[4]))]; [p.wait() for p in P]
    w=ids(sys.argv[5]); print('ALL',sum((out/f'{i}.json').exists() for i in w),'of',len(w),'missing',[i for i in w if not (out/f'{i}.json').exists()])
