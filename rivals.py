"""Other free tools with their own default settings, on the same sounds. rivals.py <tool> <part> <of> <sounds> <out>"""
import json,sys,time; from pathlib import Path
tool,a,n,I,O=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]),Path(sys.argv[5]); O.mkdir(exist_ok=True); t0=time.time()
F=sorted(f for f in I.rglob('*.flac')); F=[f for f in F if (tool!='adt' or 'drums' in f.stem) and (tool!='basicpitch' or 'drums' not in f.stem)]
songs=sorted({f.stem.split('-')[0] if f.stem!='mix' else f.parent.name for f in F}); mine=set(songs[a::n]); F=[f for f in F if (f.stem.split('-')[0] if f.stem!='mix' else f.parent.name) in mine]
def midi(p): import pretty_midi; return [[float(q.start),float(q.end),int(q.pitch),int(i.program),bool(i.is_drum)] for i in pretty_midi.PrettyMIDI(str(p)).instruments for q in i.notes]
if tool=='dettato':
    from dettato import Dettato
    m=Dettato.from_pretrained('cpu')
    def hear(f): m.transcribe(str(f)).save_midi('x.mid'); return midi('x.mid')
elif tool=='basicpitch':
    from basic_pitch.inference import predict
    def hear(f): return [[float(e[0]),float(e[1]),int(e[2]),0,False] for e in predict(str(f))[2]]
else:
    from huggingface_hub import snapshot_download
    r=snapshot_download('Pierfrancesco/adt-str',revision='07afc8ccf7a9ae3efd2532df7868e5abcf317cff'); sys.path.insert(0,r)
    import adt_transcriber as M,soundfile as sf,torch; m=M.ADTTranscriber.from_pretrained(r,variant='setting-tau-0.8',device='cpu'); M.ADTTranscriber._load_audio=lambda s,p:(lambda x,sr:s._prepare_waveform(torch.from_numpy(x.T.copy()),sr))(*sf.read(str(p),dtype='float32',always_2d=True))
    def hear(f): return midi(m.transcribe(str(f),output_dir='mid'))
for f in F:
    k=f.parent.name+'-whole' if f.stem=='mix' else f.stem; r=hear(f); (O/f'{tool}-{k}.json').write_text(json.dumps(r)); print(k,len(r),'%.0f s'%(time.time()-t0),flush=True)
print(len(F),'sounds done'); assert F
