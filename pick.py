"""Whole songs of Slakh2100's test split (CC BY 4.0) with their MIDI: every one that is left (52 at most). pick.py <out>
Only songs that nothing was ever chosen or scored on before (used.txt: the 36 of version 3.0.0 and every song our own ear was tested on). final: for the last score."""
import json,re,sys,tarfile,time; from pathlib import Path; import trackouts as K
O=Path(sys.argv[1]); N=re.compile(r'(?:.*/)?test/(Track\d{5})/(mix\.flac|all_src\.mid|metadata\.yaml)$'); tested=set(Path('used.txt').read_text().split()); got={}; done=[]; line=K.Line(K.SIZE); t0=last=time.time()
def groups():
    return [],[s for s in done if s not in tested][:52]
with tarfile.open(fileobj=line,mode='r|gz',bufsize=1<<20) as t:
    for m in t:
        if time.time()-last>60: last=time.time(); print(f'{(last-t0)/60:.0f} min, {line.n/1e9:.1f} GB, {len(done)} complete, {len(got)} begun',flush=True)
        k=N.match(m.name)
        if done and '/test/' not in '/'+m.name: break                  # the test part is over
        if not k or not m.isfile(): continue
        d=O/k[1]; d.mkdir(parents=True,exist_ok=True); (d/k[2]).write_bytes(t.extractfile(m).read()); got.setdefault(k[1],set()).add(k[2])
        if len(got[k[1]])==3: done.append(k[1])
        c,f=groups()
        if len(f)==52: break
c,f=groups(); import shutil
for d in O.iterdir():
    if d.name not in c+f: shutil.rmtree(d)
(O/'groups.json').write_text(json.dumps(dict(choose=c,final=f))); (O/'SOURCE.txt').write_text('Slakh2100 (Manilow, Wichern, Seetharaman, Le Roux, 2019), CC BY 4.0, unchanged.\n'); print(len(c),'to choose,',len(f),'final'); assert len(f)>=24
