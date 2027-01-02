"""Two more drum networks as further ears. ears_new.py <folder with networks and code> <out> <sound folder ...> : every sound file gives <out>/<name>.json
ADTOF (Zehren and others, CC BY-NC-SA 4.0, weights and model code from github.com/xavriley/ADTOF-pytorch): kick, snare, toms, hats, cymbals.
DrumUNet (Siwei Yu, AutoDrum, MIT): kick, snare, side stick, closed, open, crash, ride, toms. Weights are read as plain numbers only (weights_only)."""
import json,os,sys,types,time; from pathlib import Path; import numpy as np,torch,soundfile as sf
W=Path(sys.argv[1]); O=Path(sys.argv[2]); O.mkdir(parents=True,exist_ok=True); sys.path.insert(0,str(W))
def mel(*,sr,n_fft,n_mels,fmin,fmax,htk=False,norm='slaney'):
    """librosa.filters.mel written out (librosa itself is not installed): triangles on the Slaney scale, each with the same area."""
    assert not htk and norm=='slaney'; k=np.log(6.4)/27; to=lambda f: f*3/200 if f<1000 else 15+np.log(f/1000)/k
    m=np.linspace(to(fmin),to(fmax),n_mels+2); h=np.where(m<15,m*200/3,1000*np.exp(k*(m-15))); d=np.diff(h); r=h[:,None]-np.fft.rfftfreq(n_fft,1/sr)[None]
    return np.maximum(0,np.minimum(-r[:-2]/d[:-1,None],r[2:]/d[1:,None]))*(2/(h[2:]-h[:-2]))[:,None]
lib=types.ModuleType('librosa'); lib.filters=types.SimpleNamespace(mel=mel); sys.modules.setdefault('librosa',lib)
pk=types.ModuleType('adtof'); pk.__path__=[str(W/'adtof')]; sys.modules['adtof']=pk                       # without their start file
from adtof.model import create_frame_rnn_model; from adtof.audio import create_adtof_processor; from adtof.post_processing import NotePeakPickingProcessor
import drumunet.infer as I
dev='cuda' if torch.cuda.is_available() else 'cpu'; torch.set_num_threads(int(os.environ.get('CORES',4)))
ap=create_adtof_processor(); fb=torch.from_numpy(ap.filterbank); net=create_frame_rnn_model(ap.get_n_bins()); ck=torch.load(W/'nets/adtof.pth',map_location='cpu',weights_only=True); ck=ck.get('model_weights',ck) if isinstance(ck,dict) else ck; ck=ck.get('model_state_dict',ck); net.load_state_dict(ck,strict=True); net.eval()
win=torch.from_numpy(np.hanning(2048).astype(np.float32))
def adtof(x):
    m=torch.stft(torch.from_numpy(x.mean(1)),2048,441,window=win,center=True,pad_mode='constant',return_complex=True).abs()[:1024]; f=torch.log10(1+fb@m).T[None,:,:,None]
    with torch.inference_mode(): a=net(f)[0].numpy()
    out={}
    for i,(k,t) in enumerate(zip(('kick','snare','tom','hats','cymbal'),(.22,.24,.32,.22,.30))):
        pp=NotePeakPickingProcessor(threshold=.04); act=a[:,i]; avg=pp._moving_average(act,10,1); out[k]=[[round(t_,3),round(float(act[int(round(t_*100))]),3),round(float(max(0,act[int(round(t_*100))]-avg[int(round(t_*100))])),3)] for t_,_ in pp.process(act)]
    return out
# the file also holds number tables (which drums can sound together; mean and spread of the sound): their two number types are allowed for this one file, nothing else
with torch.serialization.safe_globals([np._core.multiarray._reconstruct,np.ndarray,np.dtype,np.dtypes.UInt8DType,np.dtypes.Float32DType]): dk=torch.load(W/'nets/drumunet.pt',map_location='cpu',weights_only=True)
D=I.DrumUNetTranscriber(dk,device=dev); L=D.label_vocabulary; seen={}; plain=I.format_events
def spy(bars,on,en,cands,labels,**k): seen.update(bars=bars,on=on,en=en,cands=cands,cfg=k.get('groove_hmm')); return plain(bars,on,en,cands,labels,**k)
I.format_events=spy
def unet(x,bar,t0):
    sec=len(x)/44100; B=[]; c=t0-bar*np.ceil(t0/bar) if t0>0 else t0
    while c<sec: B.append(dict(start_seconds=max(0.,c),end_seconds=min(sec,c+bar))); c+=bar
    B=[b for b in B if b['end_seconds']-b['start_seconds']>.05]; mel=D.extract_features_from_waveform(x.T,44100); r=D.transcribe_mel(mel,B); ev=[[e['onset_seconds'],[L.index(l) for l in e['labels']]] for e in r['events']]
    low=D.transcribe_mel(mel,B,threshold=.12); C=np.asarray(seen['cands'],float); t=np.concatenate([np.asarray(q,float) for q in seen['on']] or [np.zeros(0)]); E=[e for e in seen['en'] if len(e)]; bi=np.concatenate([np.full(len(q),i) for i,q in enumerate(seen['on'])] or [np.zeros(0)]).astype(int); M=[]
    if len(t):
        e=np.concatenate(E).astype(float)[:,:len(C)]; p=np.exp(e-e.max(1,keepdims=True)); p/=p.sum(1,keepdims=True)
        if seen['cfg']: p=I.apply_groove_hmm_to_probs(p,bi,t,seen['cands'],L,seen['cfg'])
        M=[[round(float(a),4)]+[round(float(v),3) for v in q] for a,q in sorted(zip(t,p@C),key=lambda z:z[0])]
    return dict(events=ev,low=M)
if __name__=='__main__':
    from scipy.signal import resample_poly; grid=json.loads(Path(os.environ['GRID']).read_text()) if os.environ.get('GRID') else {}
    for f in sorted(q for d in sys.argv[3:] for q in ([Path(d)] if Path(d).is_file() else Path(d).rglob('*.flac'))):
        n=f.stem if f.stem!='mix' else f.parent.name; g=O/f'{n}.json'
        if g.exists(): continue
        t=time.time(); x,sr=sf.read(f,dtype='float32',always_2d=True); x=x if x.shape[1]==2 else np.repeat(x[:,:1],2,1); x=x if sr==44100 else resample_poly(x,147,160).astype(np.float32); bpm,t0=grid.get(n,(120.,0.)); r=dict(adtof=adtof(x)); a=time.time(); r['unet']=unet(x,240/bpm,t0); g.write_text(json.dumps(r,default=float)); print(n,f'{len(x)/44100:.0f} s of sound, adtof {a-t:.1f} s, unet {time.time()-a:.1f} s',{k:len(v) for k,v in r['adtof'].items()},len(r['unet']['events']),flush=True)
