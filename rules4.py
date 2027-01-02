# compares rules for open hats and crashes on all used songs, every song judged by a rule that never saw it (6 folds over songs). rules2.py <T> <part>
import sys,pickle; T,part=sys.argv[1:3]; A4=sys.argv[3:]; s=open(T+'/bench/judge.py',encoding='utf8').read(); i=s.index("if __name__=='__main__' and do=='final'"); sys.argv=['judge.py',T,'load']; exec(s[:i])
D={k:[] for k in SRC}; Q={}; was=set()
for G in('choose','final'):
    d,q=pickle.load(open(f'{T}/gathered-{G}.pkl','rb')); Q.update(q)
    for k in d: D[k]+=d[k]
    if G=='final': was={(k,x[0]) for k in d for x in d[k]}
FEW=100; P=Part(D,Q,part); EARS_='owsdm'; DRP=list(DR); rg=np.random.default_rng(3); print(part,'sources',P.big,len(P.K),'songs',{s:sum(len(P.info[k][1][part]) for k in P.K if k[0]==s) for s in P.big})
fold={}
import bisect
ix={(k,p,c):sorted(x[0] for x in Q[k+(p,)][1][c]) for k in P.K for p in DRP for c in EARS_}
def near_(L,a,g=.03): j=bisect.bisect_left(L,a-g); return j<len(L) and L[j]<=a+g
def extra(k):
    C=P.Q[k][0]; O=[p for p in DRP if p!=part]; sec=max(20.,max([a for c in EARS_ for a in ix[k,'kick',c][-1:]]+[20.])); F_=[]
    n=np.array([len(ix[k,part,c]) for c in EARS_],float); dens=np.log((n+1)/sec*60); rel_=np.log((n+1)/(np.median(n)+1))
    for q in C: F_.append([near_(ix[k,p,c],q[0]) for p in O for c in EARS_])
    X=np.array(F_,float).reshape(len(C),len(O)*5); v=np.array([[c in q[2] for c in EARS_] for q in C],float); return X,np.concatenate([v*rel_,v*dens,np.tile(rel_,(len(C),1)),np.tile(dens,(len(C),1))/5],1)
EX={k:extra(k) if P.Q[k][0] else None for k in P.K}; _ff=feats
def feats(C,ctx,song,kind):
    b=[_ff(C,ctx,song,kind)]+[EX[cur[0]][i] for i,w in enumerate(('near','busy')) if w in kind]; return np.concatenate(b,1)
cur=[None]; fq=P.fit
def XX(k,kind): cur[0]=k; return feats(P.Q[k][0],P.Q[k][2],P.Q[k][3],kind)
def fit(K,kind,l2):
    global MONO; MONO=False; K=[k for k in K if k[0] in P.big and P.Q[k][0]]; X={k:XX(k,kind) for k in K}; tot={s:sum(len(P.y[k]) for k in K if k[0]==s) for s in P.big}; w=np.concatenate([np.full(len(P.y[k]),1000/tot[k[0]]) for k in K]); return learn(np.concatenate([X[k] for k in K]),np.concatenate([P.y[k] for k in K]),w,l2)
def prob(k,kind,b): return 1/(1+np.exp(-XX(k,kind)@b)) if P.Q[k][0] else np.zeros(0)
def cut(Z,K):
    g=np.arange(.2,.8,.025); n={s:np.zeros((len(g),3)) for s in P.big}
    for k in K:
        if k[0] in n: n[k[0]]+=[[P.y[k][Z[k]>=c].sum(),(Z[k]>=c).sum(),len(P.info[k][1][part])] for c in g]
    v=np.mean([2*q[:,0]/(q[:,1]+q[:,2]+1e-9) for q in n.values()],0); v=np.convolve(np.pad(v,1,'edge'),[.25,.5,.25],'valid'); return float(g[v.argmax()])
def show(n,R): print('  %-26s %.3f  %s | only today-final songs %s'%(n,P.mean(R),P.by(R),' '.join('%s %.3f'%(s,F(sum(R[k] for k in P.K if k[0]==s and k in was))) for s in P.big)),flush=True)
from beatdecon import listen as LL
N=by_engine(LL,D,part); show('NOW (learnt on 34)',{k:P.count(k,N[k]) for k in P.K})
for c in EARS_: show('only '+c,{k:P.count(k,P.Q[k][1][c]) for k in P.K})

import zlib
def split(seed):
    fold.clear()
    for src in sorted({k[0] for k in P.K}):
        K=sorted((k for k in P.K if k[0]==src),key=str); o=np.random.default_rng([seed,zlib.crc32(src.encode())]).permutation(len(K)); [fold.__setitem__(K[j],n%6) for n,j in enumerate(o)]
now={k:P.count(k,N[k]) for k in P.K}; old=sorted(k for k in P.K if k in was); allR={}
def run(kind,l2,seed):
    split(seed); R={}
    for f in range(6):
        tr=[k for k in P.K if fold[k]!=f]
        if kind=='votes':
            r=fit_votes(P,tr,'wsdm'); R.update({k:P.count(k,votes(P,k,r,'wsdm')) for k in P.K if fold[k]==f}); continue
        Z={}; K=[k for k in tr if k[0] in P.big]
        for g in range(3): b=fit([k for j,k in enumerate(K) if j%3!=g],kind,l2); Z.update({k:prob(k,kind,b) for j,k in enumerate(K) if j%3==g})
        c=cut(Z,K); b=fit(K,kind,l2)
        for k in P.K:
            if fold[k]==f: z=prob(k,kind,b); R[k]=P.count(k,[(q[0],q[1]) for q,v in zip(P.Q[k][0],z) if v>=c])
    return R
m_=lambda R,K: np.mean([F(sum(R[k] for k in K if k[0]==s)) for s in sorted(P.big)])
only=lambda R,s,K: F(sum(R[k] for k in K if k[0]==s))
S_=sorted({k[0] for k in P.K}); print('NOW all %.3f | final songs %.3f'%(m_(now,P.K),m_(now,old)),{s:round(float(only(now,s,old)),3) for s in S_},flush=True)
W=[tuple(w.split(':')) for w in A4]
for kind,l2 in W:
    V=[run(kind,float(l2),sd) for sd in range(6)]; a=[m_(R,P.K) for R in V]; b=[m_(R,old) for R in V]; A=V[0] if kind=='votes' else None
    rr=np.random.default_rng(1); bt=[]
    for _ in range(300):                                     # songs drawn again, splits averaged; compared with what is installed now, on songs the installed rule never saw
        pick=[k for s in sorted(P.big) for L in [[k for k in old if k[0]==s]] for k in [L[i] for i in rr.integers(0,len(L),len(L))]]; bt.append(np.mean([m_(R,pick) for R in V])-m_(now,pick))
    print('%-22s l2 %-3s all %.3f (%.3f to %.3f) | final songs %.3f (%.3f to %.3f) gain 90%% %+.3f to %+.3f'%(kind or 'plain',l2,np.mean(a),min(a),max(a),np.mean(b),min(b),max(b),*np.percentile(bt,[5,95])),{s:round(float(np.mean([only(R,s,old) for R in V])),3) for s in S_},flush=True)
