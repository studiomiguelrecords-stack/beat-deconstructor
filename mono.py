# compares the free judge with one where a further vote can never count against a note. Choosing songs only, leave one song out; the made beat of fresh_pc.py is a sanity check.
import sys,os; T=sys.argv[1]; PP=sys.argv[2:]; s=open(T+'/bench/judge.py').read().split("if __name__=='__main__' and do=='cv'")[0].replace("T,do,*PARTS=sys.argv[1:]","T,do=sys.argv[1],''"); exec(s); sys.path.insert(0,'tests')
from fresh_pc import beat; from beatdecon import main
_,tr=beat(); h=json.load(open(T+'/songs31/Made beat/Working/heard.json')); ow=h['own']; oth=[k for k in ow if k not in('drums','bass')][0]
mt={p:[] for p in ALL}; mt.update(kick=[(a,0) for a,_ in tr['kick']],snare=[(a,0) for a,_ in tr['snare']],closed=[(a,0) for a,_ in tr['hats']],bass=tr['bass'],other=tr['other'])
mo=dict(ours=dict(drums=[q for g in ow['drums'].values() for q in g],bass=ow['bass'],other=ow[oth])); mY=dict(whole=h['song'],nodrums=h['song'],drums=h['drums'],bass=h['bass'],other=h[oth]); md=dict(drums=[list(q)+[1] for q in h['drums']['third']],bass=[list(q)[:3]+[1] for q in h['bass']['third']],other=[list(q)[:3]+[1] for q in h[oth]['third']])
_det=det; det=lambda src,who,o: md if src=='made' else _det(src,who,o); SRC['made']=ALL
D={s:list(songs(s,'choose')) for s in('slakh','mdb','beats')}; Q=gather(D); QM=gather({'made':[('made',mt,mY,mo,120.,1.)]})
L_='o'+use; PR=list(itertools.combinations(range(len(L_)),2)); _f,_l=feats,learn
def rel(z): return np.stack([np.mean([z[j] for j,q in enumerate(PR) if i in q]) for i in range(len(L_))])
def feats(C,ctx,song,kind):
    if 'mono' not in kind: return _f(C,ctx,song,kind)
    v=np.array([[c in q[2] for c in L_] for q in C],float).reshape(-1,len(L_)); u=np.array([[max(0,q[2].get('o',0))] for q in C]); b=[v-.5,u]
    for w,c in(('part',ctx),('song',song)):
        if w in kind: b.append((v-.5)*rel(c))
    if 'pairs' in kind: b.append(np.stack([v[:,i]*v[:,j] for i,j in PR],1))
    return np.concatenate(b+[np.ones((len(C),1))],1)
MONO=False
def learn(X,y,w,l2):
    if not MONO: return _l(X,y,w,l2)
    def f(b): z=X@b; p=1/(1+np.exp(-np.clip(z,-30,30))); return -(w*(y*np.log(p+1e-9)+(1-y)*np.log(1-p+1e-9))).sum()+l2*(b[:-1]**2).sum(), X.T@(w*(p-y))+2*l2*np.r_[b[:-1],0]
    return minimize(f,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',bounds=[(0,None)]*(X.shape[1]-1)+[(None,None)],options=dict(maxiter=300)).x
for p in PP:
    P=Part(D,Q,p); M=Part({'made':[('made',mt,mY,mo,120.,1.)]},QM,p); k0=('made','made'); R=[]
    for kind in('part','song','part song','mono part','mono song','mono part song','mono pairs part song'):
        for l2 in (1,4) if 'mono' not in kind else (1,):
            MONO='mono' in kind; r={k:P.count(k,P.pick(k,*P.fit([q for q in P.K if q!=k],kind,l2),kind)) for k in P.K}; b=P.fit(P.K,kind,l2); m=M.count(k0,M.pick(k0,*b,kind)); R.append((P.mean(r),kind,l2,P.by(r),[int(v) for v in m]))
    for e in('ws','wsd'): r={k:P.count(k,votes(P,k,fit_votes(P,[q for q in P.K if q!=k],e),e)) for k in P.K}; R.append((P.mean(r),'votes '+e,0,P.by(r),[int(v) for v in M.count(k0,votes(M,k0,fit_votes(P,P.K,e),e))]))
    print('==',p); [print('  %.3f %-22s %d  %s  made beat right/written/played %s'%x) for x in sorted(R,key=lambda q:-q[0])]; sys.stdout.flush()
