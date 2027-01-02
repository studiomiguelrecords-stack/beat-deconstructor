# the sibling on the final songs, listening only, no scores. Same naming as before.
import sys,json,time; from pathlib import Path; T=Path(sys.argv[1]); sys.path[:0]=['engine','tests','tools']
import soundfile as sf,song; from beatdecon import ymt; ymt.FILE=T/'ps2/ps2.pt'; t0=time.time(); L=[]
L+=[(f'slakh-{f.stem}',f) for f in sorted((T/'mdbfinal').glob('*.flac'))]+[(f'beats-{sd}',sd) for sd in range(221,241)]
for d in('two/full/songs','two/b2/songs'): L+=[(f'slakh-{s}',T/d/s/'mix.flac') for s in json.loads((T/d/'groups.json').read_text())['final'] if (T/d/s/'mix.flac').exists()]
for n,f in L:
    o=T/f'ps2-out/{n}.json'
    if o.exists(): continue
    if isinstance(f,int): x=sum(song.real(f)[0].values()).mean(1)
    else: x,sr=sf.read(f,dtype='float32',always_2d=True); assert sr==44100; x=x.mean(1)
    a,h=ymt.listen(x,44100); o.write_text(json.dumps(dict(whole=dict(notes=a,hits=h)),default=float)); print(n,len(a),len(h),'%.0f s'%(time.time()-t0),flush=True)
print('all',len(L))
