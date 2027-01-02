# A judge over all ears. judge.py <scratch> cv <part...> : compares rules by leaving one choosing song out at a time. Choosing songs only.
# Every candidate note: who heard it (our ear with its sureness, YourMT3+ whole song w and stem s, dettato stem d) and how well the ears agree in this song, in this part and over all parts.
import sys,json,os; T,do,*PARTS=sys.argv[1:]; A_=sys.argv; sys.argv=['x',T,'none']; exec(open(T+'/bench/votes.py').read().split("if __name__=='__main__':")[0]); sys.argv=A_
_songs=songs
def songs(src,group):
    global B
    if group=='choose' or src=='mdb': yield from _songs(src,group); return
    was=B
    if src=='slakh': B=was/'two'; X=list(_songs(src,group)); B=was; [x[2].setdefault('nodrums',x[2]['whole']) for x in X]; yield from X; return
    for sd in range(221,241):
        d=json.loads((B/f'fresh/{sd}.json').read_text()); o=json.loads((B/f'fresh/{sd}-ours.json').read_text()); t={p:[(a,k) for a,k,_ in d['truth'][p]] for p in('bass','other')}|{k:[(a,0) for a,p,_ in d['truth']['drums'] if p==v] for k,v in DR.items()}; d['ymt'].setdefault('nodrums',d['ymt']['whole']); yield sd,t,d['ymt'],o,d['bpm'],1.
from scipy.optimize import minimize
def det(src,who,o):
    if src=='beats': return json.loads((B/f'fresh/det-{who}.json').read_text())
    f=B/('mdb' if src=='mdb' else 'full')/'det'/f'det-{who}.json'
    f=f if f.exists() else B/'two/full/det'/f'det-{who}.json'
    if f.exists(): return json.loads(f.read_text())
    g=lambda p:json.loads((B/f'full/rivals/dettato-{who}-{p}.json').read_text()); return {p:[[n[0],n[1],n[2],1] for n in g(p) if not n[4]] for p in('bass','other')}|dict(drums=[[n[0],n[2],1] for n in g('drums') if n[4]])
ALL=list(DR)+['bass','other']; EAR='ownsd'; use=os.environ.get('EARS','wsd')
MU=lambda src,who: json.loads((B/f"ps2-out/{'beats' if src=='beats' else 'slakh'}-{who}.json").read_text())
def once(N,g=.03):
    """One hit written as two drum notes (38 and 40, say) is one hit."""
    o=[]
    for x in sorted(N):
        if not o or x[0]-o[-1][0]>g: o.append(x)
    return o
def agreeF(a,b): return (2*right(a,b)+1)/(len(a)+len(b)+2)
def gather(D):
    """{(source, song, part): (candidates with votes, each ear's notes, context)}"""
    Q={}
    for src,S in D.items():
        for who,t,Y,o,bpm,st in S:
            dd=det(src,who,o); e={}
            for p in SRC[src]:
                _,a=heard(p,Y,o); v=DR.get(p); E=dict(o=a['ours'],w=a['YourMT3+ whole'],s=a['YourMT3+ stem'],d=[(h[0],0) for h in dd['drums'] if KIT.get(h[1],47)==v] if v else [(n[0],n[2]) for n in dd[p]])
                if 'm' in use: m=MU(src,who)['whole']; E['m']=[(h[0],0) for h in m['hits'] if KIT.get(h[1],47)==v] if v else [(n[0],n[2]) for n in m['notes'] if (32<=n[3]<40)==(p=='bass')]
                E={c:once(N) if v and c!='o' else N for c,N in E.items()}; U=[q['sure'] for q in o['ours']['drums'] if q['pitch']==v] if v else [q['sure'] for q in o['ours'][p]]; C=[]; by=collections.defaultdict(list)
                for c in 'o'+use:
                    for i,(x,k) in enumerate(E[c]):
                        q=near(by,x,k)
                        if q is None or c in q[2]: q=[x,k,{}]; C.append(q); by[k].append(q)
                        q[2][c]=U[i] if c=='o' else 1.
                pr=[a+b for a,b in itertools.combinations('o'+use,2)]; e[p]=(C,E,np.array([agreeF(E[x],E[y]) for x,y in pr])); 
            w=np.array([min(len(e[p][1]['w']),60)+min(len(e[p][1]['o']),60)+1. for p in e]); song=(np.array([e[p][2] for p in e])*w[:,None]).sum(0)/w.sum()
            for p in e: Q[src,who,p]=e[p]+(song,)
    return Q
def feats(C,ctx,song,kind):
    v=np.array([[c in q[2] for c in 'o'+use]+[max(0,q[2].get('o',0))] for q in C],float).reshape(-1,len(use)+2); n=v[:,:-1].sum(1,keepdims=True); pairs=np.stack([v[:,i]*v[:,j] for i,j in itertools.combinations(range(len(use)+1),2)],1); b=[v,pairs,(n>=3)*1.,np.ones((len(C),1))]
    if 'part' in kind: z=2*ctx-1; b+=[v[:,i:i+1]*z for i in range(v.shape[1])]+[np.tile(z,(len(C),1))]
    if 'song' in kind: z=2*song-1; b+=[v[:,i:i+1]*z for i in range(v.shape[1])]+[np.tile(z,(len(C),1))]
    return np.concatenate(b,1)
def learn(X,y,w,l2):
    def f(b): z=X@b; p=1/(1+np.exp(-np.clip(z,-30,30))); return -(w*(y*np.log(p+1e-9)+(1-y)*np.log(1-p+1e-9))).sum()+l2*(b[:]**2).sum(), X.T@(w*(p-y))+2*l2*b
    return minimize(f,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=300)).x
class Part:
    def __init__(s,D,Q,p):
        s.p=p; s.K=[(src,x[0]) for src,S in D.items() if p in SRC[src] for x in S]; s.info={(src,x[0]):x for src,S in D.items() for x in S}; s.Q={k:Q[k+(p,)] for k in s.K}; s.m={k:12 if p=='bass' and k[0]=='slakh' else 999 for k in s.K}; s.y={}
        for k in s.K:
            left=collections.defaultdict(list); [left[z%s.m[k]].append(a) for a,z in s.info[k][1][p]]; y=[]
            for q in s.Q[k][0]: y.append(any(abs(a-q[0])<=TOL for a in left[q[1]%s.m[k]]))
            s.y[k]=np.array(y,float)
        big={src for src in D if sum(len(s.info[k][1][p]) for k in s.K if k[0]==src)>=FEW}; s.big=big
    def count(s,k,N): 
        _,t,_,_,bpm,st=s.info[k]; N=tidy(N,bpm,st,s.p); m=s.m[k]; A=[(a,z%m) for a,z in t[s.p]]; return np.array([right([(a,z%m) for a,z in N],A),len(N),len(A)])
    def mean(s,R): return float(np.mean([F(sum(R[k] for k in s.K if k[0]==src)) for src in s.big]))
    def by(s,R): return ' '.join('%s %.3f'%(src,F(sum(R[k] for k in s.K if k[0]==src))) for src in dict.fromkeys(k[0] for k in s.K))
    def fit(s,K,kind,l2):
        X={k:feats(s.Q[k][0],s.Q[k][2],s.Q[k][3],kind) if s.Q[k][0] else None for k in K}; K=[k for k in K if X[k] is not None and k[0] in s.big]; tot={src:sum(len(s.y[k]) for k in K if k[0]==src) for src in s.big}; w=np.concatenate([np.full(len(s.y[k]),1000/tot[k[0]]) for k in K]); b=learn(np.concatenate([X[k] for k in K]),np.concatenate([s.y[k] for k in K]),w,l2)
        g=np.arange(.2,.7,.025); n={src:np.zeros((len(g),3)) for src in s.big}        # quick count without the grid step
        for k in K:
            z=1/(1+np.exp(-X[k]@b)); tr=len(s.info[k][1][s.p]); n[k[0]]+=[[s.y[k][z>=c].sum(),(z>=c).sum(),tr] for c in g]
        v=np.mean([2*q[:,0]/(q[:,1]+q[:,2]+1e-9) for q in n.values()],0); v=np.convolve(np.pad(v,1,'edge'),[.25,.5,.25],'valid'); return b,float(g[v.argmax()])
    def pick(s,k,b,c,kind):
        C,_,ctx,song=s.Q[k]
        if not C: return []
        z=1/(1+np.exp(-feats(C,ctx,song,kind)@b)); return [(q[0],q[1]) for q,v in zip(C,z) if v>=c]
def rule30(P,k,kk):
    C,E,_,_=P.Q[k]; D={}; c2=[[q[0],q[1],''.join(sorted(({'o':'O' if q[2].get('o',0)>=.6 else 'o'}.get(c,c)) for c in q[2] if c not in 'dm'))] for q in C]; c2=[q for q in c2 if q[2]]; m=[q for q in c2 if set(q[2])&set('oO')]; tr=sum(len(q[2])>1 for q in m)/len(m) if m else 1.
    return E['o'] if tr<kk['limit'] else [(q[0],q[1]) for q in c2 if q[2] in kk['votes']]
def name(q): return ''.join(sorted(({'o':'O' if q[2].get('o',0)>=.6 else 'o'}.get(c,c)) for c in q[2]))
def votes(P,k,rule,ears):
    C,E,_,_=P.Q[k]; C=[(q[0],q[1],{c:v for c,v in q[2].items() if c in 'o'+ears}) for q in C]; C=[q for q in C if q[2]]; m=[q for q in C if 'o' in q[2]]; tr=sum(len(q[2])>1 for q in m)/len(m) if m else 1.
    return E['o'] if tr<rule[0] else [(q[0],q[1]) for q in C if name(q) in rule[1]]
def fit_votes(P,K,ears):
    T_={}; names=set()                                   # quick counts per song and pattern, without the grid step
    for k in K:
        C,E,_,_=P.Q[k]; c=collections.Counter(); g=collections.Counter(); m=[]
        for q,y in zip(C,P.y[k]):
            v={a:b for a,b in q[2].items() if a in 'o'+ears}
            if not v: continue
            x=name((0,0,v)); c[x]+=1; g[x]+=y
            if 'o' in v: m.append(len(v)>1)
        T_[k]=(c,g,np.mean(m) if m else 1.,sum(y for q,y in zip(C,P.y[k]) if 'o' in q[2]),len(E['o']),len(P.info[k][1][P.p])); names|=set(c)
    def val(lim,S):
        n={src:np.zeros(3) for src in P.big}
        for k,(c,g,tr,og,on,A) in T_.items():
            if k[0] in n: n[k[0]]+=(og,on,A) if tr<lim else (sum(g[x] for x in S),sum(c[x] for x in S),A)
        return np.mean([F(v) for v in n.values()])
    res=[]
    for lim in (0,.3,.4,.5,.6,.7,.8,.9):
        S={x for x in names if len(x)>1 or x=='O'}; b=val(lim,S)
        while True:
            v,x=max((val(lim,S^{x}),x) for x in names)
            if v<b+.002: break
            S^={x}; b=v
        res.append((b,lim,S))
    return max(res,key=lambda r:r[0])[1:]
# kinds with 'mono': a further vote can never count against a note, and each ear counts by how far it agrees with the others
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
if __name__=='__main__' and do=='cv':
    srcs=[s for s in SRC if s!='mdb' or (B/'mdb/det').exists()]; D={s:list(songs(s,'choose')) for s in srcs}; Q=gather(D); print({s:len(v) for s,v in D.items()},flush=True)
    for p in PARTS or ALL:
        P=Part(D,Q,p); R={}; kk=json.load(open(T+f'/votes-{p}.json'))
        for c,n in zip('o'+use,[dict(o='ours',w='YourMT3+ whole',s='YourMT3+ stem',d='dettato stem',m='MuScriptor whole')[c] for c in 'o'+use]): R[n]={k:P.count(k,P.Q[k][1][c]) for k in P.K}
        R['3.0.0 (chosen on these)']={k:P.count(k,rule30(P,k,kk)) for k in P.K}
        for ears in ('ws',use): R['votes, fair, '+ears]={k:P.count(k,votes(P,k,fit_votes(P,[q for q in P.K if q!=k],ears),ears)) for k in P.K}
        for kind in ('part','song','part song'):
            for l2 in (1,4): R[f'judge {kind} {l2}']={k:P.count(k,P.pick(k,*P.fit([q for q in P.K if q!=k],kind,l2),kind)) for k in P.K}
        print('==',p,sorted(P.big)); [print('  %-26s %.3f  %s'%(n,P.mean(r),P.by(r))) for n,r in sorted(R.items(),key=lambda q:-P.mean(q[1]))]; sys.stdout.flush()
# export: learns on all choosing songs what choice.json asks for and writes the engine's judge.json. final <old listen.py>: the one score on songs never used, by the engine's own code.
def word_table(P,rule):
    r={}
    for src in P.big:
        c=collections.Counter(); g=collections.Counter()
        for k in P.K:
            if k[0]==src:
                for q,y in zip(P.Q[k][0],P.y[k]): c[name(q)]+=1; g[name(q)]+=y
        for x in c: r.setdefault(x,[]).append((g[x]+1)/(c[x]+2))
    return {x:[round(float(np.mean(v)),3),int(x in rule[1])] for x,v in sorted(r.items())}
def engine_hears(src,who,Y,o,p):
    """The song as the engine's agree() wants it."""
    dd=det(src,who,o); v=DR.get(p); m=MU(src,who)['whole']
    if v: return [dict(q) for q in o['ours']['drums'] if q['pitch']==v],{c:L.by_drum(H,p) for c,H in dict(w=[h[:2] for h in Y['whole']['hits']],s=[h[:2] for h in Y['drums']['hits']],d=[h[:2] for h in dd['drums']],m=[h[:2] for h in m['hits']]).items()}
    b=p=='bass'; return [dict(q) for q in o['ours'][p]],dict(w=[n[:3] for n in Y['whole']['notes'] if (32<=n[3]<40)==b],s=[n[:3] for n in Y[p]['notes']],d=[n[:3] for n in dd[p]],m=[n[:3] for n in m['notes'] if (32<=n[3]<40)==b])
def by_engine(mod,D,p):
    R={}
    for src,S in D.items():
        if p not in SRC[src]: continue
        for who,t,Y,o,bpm,st in S:
            H={q:engine_hears(src,who,Y,o,q) for q in SRC[src]}; a=mod.overall([mod.accord(*H[q]) for q in SRC[src]]); R[src,who]=[(q['t'],q['pitch'] if p not in DR else 0) for q in mod.agree(p,*H[p],song=a)]
    return R
if __name__=='__main__' and do=='export':
    C=json.loads((B/'choice.json').read_text()); D={s:list(songs(s,'choose')) for s in SRC}; Q=gather(D); out=dict(ears='wsdm',parts={})
    for p in PARTS or ALL:
        P=Part(D,Q,p); c=C[p]
        if c[0]=='judge': MONO='mono' in c[1]; b,need=P.fit(P.K,c[1],c[2])[0],c[3]; out['parts'][p]=dict(hears=use,looks_at=c[1].split(),need=round(need,3),weights=[round(float(v),5) for v in b])
        else: r=fit_votes(P,P.K,c[1]); out['parts'][p]=dict(hears=c[1],limit=r[0],votes=word_table(P,r))
    (B/('judge-'+PARTS[0]+'.json' if PARTS else 'judge.json')).write_text('{\n "ears": "wsdm",\n "parts": {\n%s\n }\n}\n'%(',\n'.join('  "%s": %s'%(k,json.dumps(v)) for k,v in out['parts'].items())))
    L._rules.cache_clear(); L._rules=lambda: out; bad=n=0          # the engine must decide exactly as the test does
    for p in PARTS or ALL:
        P=Part(D,Q,p); E=by_engine(L,D,p); z=out['parts'][p]
        for k in P.K:
            A=P.pick(k,np.array(z['weights']),z['need'],' '.join(z['looks_at'])) if 'weights' in z else votes(P,k,(z['limit'],{x for x,v in z['votes'].items() if v[1]}),z['hears']); n+=1; d=sorted((round(a,4),q) for a,q in A)!=sorted((round(a,4),q) for a,q in E[k]); bad+=d
            if d and bad<4: print('differs',p,k,len(A),len(E[k]))
    print('engine against test:',bad,'of',n,'differ')
if __name__=='__main__' and do=='final':
    import importlib.util; sp=importlib.util.spec_from_file_location('beatdecon.listen300',PARTS[0]); old=importlib.util.module_from_spec(sp); sp.loader.exec_module(old)
    D={s:list(songs(s,os.environ.get('GROUP','final'))) for s in SRC}; Q=gather(D); print({s:len(v) for s,v in D.items()}); tab={}; rg=np.random.default_rng(1)
    for p in PARTS[1:] or ALL:
        P=Part(D,Q,p); R={dict(o='our network',w='YourMT3+ whole',s='YourMT3+ stem',d='dettato stem',m='YourMT3+ sister')[c]:{k:P.count(k,P.Q[k][1][c]) for k in P.K} for c in 'o'+use}; N=by_engine(L,D,p); R['NEW']={k:P.count(k,N[k]) for k in P.K}
        r=old._votes()[p]; O={}
        for k in P.K:
            _,t,Y,o,bpm,st=P.info[k]; m,th=engine_hears(k[0],k[1],Y,o,p); O[k]=P.count(k,[(q['t'],q['pitch'] if p not in DR else 0) for q in old.agree(p,m,{c:th[c] for c in 'ws'})])
        R['3.0.0']=O; print('==',p,sorted(P.big),{s:int(sum(O[k][2] for k in P.K if k[0]==s)) for s in D if p in SRC[s]})
        for n,x in sorted(R.items(),key=lambda q:-P.mean(q[1])): print('  %-16s %.3f  %s'%(n,P.mean(x),P.by(x)))
        g=[P.mean({k:x for k,x in R['NEW'].items()})-P.mean(O)]; bo=[]
        for _ in range(300):
            K=[q for s in P.big for q in (lambda c:[c[i] for i in rg.integers(0,len(c),len(c))])([k for k in P.K if k[0]==s])]; f=lambda X:np.mean([F(sum(X[k] for k in K if k[0]==s)) for s in P.big]); bo.append(f(R['NEW'])-f(O))
        print('  new minus 3.0.0: %+.3f (90%% of redraws %+.3f to %+.3f)'%(g[0],*np.percentile(bo,(5,95))),flush=True)
