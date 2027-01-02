"""One cloud PC reads the whole of Slakh2100 (CC BY 4.0) and keeps short pieces to learn from.  collect.py <gigabytes at most> <out>
Never from a test song or a check song (never.txt), nor a piece that was learnt before (have.txt)."""
import io,json,sys,tarfile,time,threading,warnings; from multiprocessing import Pool; from pathlib import Path
import numpy as np,soundfile as sf; from scipy.signal import resample_poly; import trackouts as K; warnings.filterwarnings('ignore')
FAM='piano mallets organ guitar bass strings ensemble brass reed pipe lead pad effects ethnic percussive sfx'.split(); CAP=dict(piano=250,mallets=350,organ=550,guitar=550,bass=350,strings=350,ensemble=450,brass=350,reed=500,pipe=500,lead=500,pad=550,drums=1000)
W=Path('work'); never=set(Path('never.txt').read_text().split()); have=set(Path('have.txt').read_text().split())
def sound(a):
    d,name=a
    try:
        x,sr=sf.read(io.BytesIO(d),dtype='float32',always_2d=True); x=x.mean(1); n=K.LONG*sr
        if len(x)<n or sr!=44100: return 0
        e=np.add.reduceat(x**2,np.arange(0,len(x)-sr+1,sr)); loud=np.convolve(np.minimum(e,np.percentile(e,80)+1e-9),np.ones(K.LONG),'valid')
        if len(loud)<1 or e.max()<1e-3: return 0
        good=np.flatnonzero(loud>.7*loud.max()); s=int(good[sum(map(ord,name))%len(good)]); y=x[s*sr:s*sr+n]; sf.write(W/'sound'/f'{name}@{s}.flac',(y/(np.abs(y).max()+1e-9)*29000).astype('i2'),sr); return 1
    except Exception as e: return 0
def match(f):
    import pretty_midi
    f=Path(f); name,s=f.stem.split('@'); m=W/'midi'/(name+'.mid')
    if not m.exists(): return None
    try:
        q=pretty_midi.PrettyMIDI(str(m)).instruments
        if not q: return None
        h=K.hits_of(m,float(s))
        if h is not None: return ('drums',str(f),h,h,name) if len(h)>7 else None
        y=K.notes_of(m,float(s)); fam=FAM[q[0].program//8]
        if not y or len(y)<4 or fam not in CAP: return None
        x=resample_poly(sf.read(f,dtype='float32')[0],1,2).astype('f4'); z=K.octaves(x,y)[0] if fam=='bass' else y
        return (fam,str(f),[(round(a,4),round(b,4),k) for a,b,k in z],[(round(a,4),round(b,4),k) for a,b,k in y],name) if K.belongs(x,z) else ('no '+fam,)
    except Exception: return None
if __name__=='__main__':
    most=min(float(sys.argv[1])*1e9,K.SIZE); O=Path(sys.argv[2]); O.mkdir(exist_ok=True); [(W/k).mkdir(parents=True,exist_ok=True) for k in ('sound','midi')]; line=K.Line(most); t0=last=time.time(); room=threading.Semaphore(24); kept=[0]; n=midis=0
    with Pool(4) as pool:
        def done(r): kept[0]+=r; room.release()
        try:
            with tarfile.open(fileobj=line,mode='r|gz',bufsize=1<<20) as t:
                for m in t:
                    k=K.NAME.match(m.name)
                    if not k or not m.isfile() or k[1]=='test' or k[2] in never: continue
                    name=f'{k[1]}-{k[2]}-{k[3] or k[4]}'
                    if name in have: continue
                    d=t.extractfile(m).read()
                    if k[4]: (W/'midi'/(name+'.mid')).write_bytes(d); midis+=1
                    else: room.acquire(); pool.apply_async(sound,((d,name),),callback=done,error_callback=lambda e:room.release()); n+=1
                    if time.time()-last>60: last=time.time(); print(f'{(last-t0)/60:.0f} min, {line.n/1e9:.1f} GB, {n} parts, {kept[0]} kept, {midis} MIDI',flush=True)
        except (EOFError,tarfile.ReadError) as e: print('end:',type(e).__name__)
        pool.close(); pool.join()
    print(f'read {line.n/1e9:.1f} GB in {(time.time()-t0)/60:.0f} min, {kept[0]} sounds, {midis} MIDI',flush=True)
    F=sorted(map(str,(W/'sound').glob('*.flac'))); np.random.default_rng(1).shuffle(F)
    with Pool(4) as pool: R=[r for r in pool.imap(match,F,chunksize=8) if r]
    no={}; G={}
    for r in R:
        if len(r)==1: no[r[0]]=no.get(r[0],0)+1
        else: G.setdefault(r[0],[]).append(r)
    print('sound and notes do not belong together:',no); print('found:',{k:len(v) for k,v in G.items()})
    for what in ('notes','drums'):
        P=[r for k,v in sorted(G.items()) if (k=='drums')==(what=='drums') for r in v[:CAP[k]]]; np.random.default_rng(2).shuffle(P); print(what,len(P),'pieces kept')
        for i in range(0,len(P),50):
            b=P[i:i+50]; X=[sf.read(r[1],dtype='float32')[0] for r in b]; X=[x if what=='drums' else resample_poly(x,1,2) for x in X]
            np.savez_compressed(O/f'{what}-{840000000+i}.npz',x=np.stack([np.clip(np.round(x*32000),-32767,32767).astype('i2') for x in X]),y=np.array([json.dumps(r[2]) for r in b]),y0=np.array([json.dumps(r[3]) for r in b]),names=np.array([r[4] for r in b]))
    (O/'SOURCE.txt').write_text('Slakh2100 (Manilow, Wichern, Seetharaman, Le Roux, 2019), CC BY 4.0, cut to 12 seconds, mono.\n'); print('MB:',sum(f.stat().st_size for f in O.glob('*'))>>20)
