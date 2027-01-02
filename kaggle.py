# Full songs on Kaggle's free graphics cards, the same engine as everywhere else. Only listening, no scores. Songs: kaggle.txt. Run inside the cloned bench branch.
import json,os,queue,re,subprocess,sys,tarfile,threading,time; from pathlib import Path
H=Path(__file__).parent.resolve(); os.chdir(H); sys.path.insert(0,str(H)); S=Path('/kaggle/tmp/songs'); O=Path('/kaggle/working/out'); want=Path('kaggle.txt').read_text().split(); t0=time.time(); ready=queue.Queue(); gone=threading.Event(); good=[]
def say(*a): print('%4.0f s'%(time.time()-t0),*a,flush=True)
def sh(c,**k):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,**k)
    if r.returncode: say('FAILED',c[:90],(r.stdout+r.stderr)[-1500:]); raise SystemExit(1)
    return r.stdout
def fetch():
    import trackouts as K; N=re.compile(r'(?:.*/)?test/(Track\d{5})/mix\.flac$'); left=set(want); line=K.Line(K.SIZE); last=time.time()
    try:
        with tarfile.open(fileobj=line,mode='r|gz',bufsize=1<<20) as t:
            for m in t:
                if time.time()-last>60: last=time.time(); say('archive %.1f GB, %d songs left to find'%(line.n/1e9,len(left)))
                k=N.match(m.name)
                if not k or k[1] not in left: continue
                d=S/k[1]; d.mkdir(parents=True,exist_ok=True); (d/'mix.flac').write_bytes(t.extractfile(m).read()); left.discard(k[1]); ready.put(k[1]); say('have',k[1])
                if not left: break
    except Exception as e: say('fetch stopped',repr(e)[:300])
    gone.set()
def work(card):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(card),PYTHONUTF8='1')
    while True:
        try: s=ready.get(timeout=5)
        except queue.Empty:
            if gone.is_set(): return
            continue
        d=Path('/kaggle/tmp/work')/s; a=time.time()
        for c in (f'{P} -W ignore ../full_card.py {want.index(s)} {S} {d} 0',f'{P} -W ignore ../dett_card.py {d} {d}'):
            r=subprocess.run(c,shell=True,cwd=H/'app',env=env,capture_output=True,text=True)
            if r.returncode: say('BAD',s,(r.stdout+r.stderr)[-800:]); break
        else:
            for f in d.glob('*.json'): (O/f.name).write_bytes(f.read_bytes())
            good.append(s); say(s,'done on card',card,'in %.0f s'%(time.time()-a),'|',len(good),'of',len(want))
for d in (S,O,Path('/kaggle/tmp/work')): d.mkdir(parents=True,exist_ok=True)
(S/'groups.json').write_text(json.dumps(dict(choose=[],final=want))); threading.Thread(target=fetch,daemon=True).start()
P='/kaggle/tmp/env/bin/python'; sh('pip install -q uv && uv venv -q --python 3.12 /kaggle/tmp/env'); M=H/'app/engine/models'; M.mkdir(parents=True,exist_ok=True)
sh(f'uv pip install -q --python {P} torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126 && uv pip install -q --python {P} -r app/engine/requirements.txt'); say('packages in')
sh(f'curl -fsSL --retry 3 -o {M}/BS-Rofo-SW-Fixed.ckpt https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main/BS-Rofo-SW-Fixed.ckpt && echo "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e  {M}/BS-Rofo-SW-Fixed.ckpt" | sha256sum -c')
sh(f'curl -fsSL --retry 3 -o {M}/yourmt3.pt https://github.com/studiomiguelrecords-stack/beat-deconstructor/releases/download/v3.0.0/yourmt3.pt && echo "3191f74a74d8897beaf6470f1665cdb182969ba6d308eba7b1a78883c00be0bb  {M}/yourmt3.pt" | sha256sum -c'); say('models in',sh('nvidia-smi --query-gpu=name --format=csv,noheader').split('\n'))
n=int(sh('nvidia-smi -L | wc -l')); w=[threading.Thread(target=work,args=(i%n,)) for i in range(2*n)]; [t.start() for t in w]; [t.join() for t in w]
sh('tar czf /kaggle/working/songs.tgz -C /kaggle/working out'); say('ALL',len(good),'of',len(want),'missing:',sorted(set(want)-set(good)),Path('/kaggle/working/songs.tgz').stat().st_size)
