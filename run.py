import sys,os,json,time; from pathlib import Path
here=Path(__file__).resolve().parent; part,n=int(sys.argv[1]),int(sys.argv[2]); first=part==0; a=part-1; S=sorted((here/'sound').glob('*.flac')); S=(S[:1]+S[-2:]) if first else S[a::n]
os.chdir('space'); sys.path[:0]=[os.path.abspath('amt/src'),os.getcwd()]
import torch,model_helper as H; torch.set_num_threads(os.cpu_count()); H.device=torch.device('cpu')
args=['mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops@last.ckpt','-p','2024','-tk','mc13_full_plus_256','-dec','multi-t5','-nl','26','-enc','perceiver-tf','-sqr','1','-ff','moe','-wf','4','-nmoe','8','-kmoe','2','-act','silu','-epe','rope','-rp','1','-ac','spec','-hop','300','-atc','1','-pr','32']
m=H.load_model_checkpoint(args=args,device='cpu'); O=here/'midi'; O.mkdir(exist_ok=True); t0=time.time()
for f in S: (O/(f.stem+'.mid')).write_bytes(Path(H.transcribe(m,dict(filepath=str(f),track_name=f.stem))).read_bytes()); print(f.stem,'%.0f s'%(time.time()-t0),flush=True)
each=(time.time()-t0)/len(S); print('SECONDS PER PART %.1f'%each)
if first and each>25: sys.exit('too slow for the cloud')
