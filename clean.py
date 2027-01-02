"""Keeps only the weights of a checkpoint. Classes of the training program are replaced by empty ones. clean.py <in> <out>"""
import pickle,sys,types,torch
class Empty:
    def __init__(s,*a,**k): pass
    def __setstate__(s,d): pass
    def __setitem__(s,k,v): pass
    def append(s,v): pass
    def extend(s,v): pass
class U(pickle.Unpickler):
    def find_class(s,m,n): return super().find_class(m,n) if m.split('.')[0] in('torch','collections') else Empty
M=types.ModuleType('only_weights'); M.Unpickler=U; M.load=pickle.load; M.loads=pickle.loads
s=torch.load(sys.argv[1],map_location='cpu',weights_only=False,pickle_module=M)['state_dict']; s={k:v for k,v in s.items() if not k.startswith('pitchshift')}
print(len(s),'tensors'); assert len(s)==655 and all(isinstance(v,torch.Tensor) for v in s.values()); torch.save(dict(state_dict=s),sys.argv[2])
