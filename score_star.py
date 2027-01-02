"""The one score on the new STAR songs: what the plugin writes with the rules before and now, and every ear alone. Run from the plugin's folder.
    score_star.py <heard folder> <answers folder> <rules before> <rules now> <result.json> [score]      (without `score`: only loads and counts, prints no result)"""
import json,sys; from pathlib import Path; sys.path.insert(0,'engine'); import numpy as np; from beatdecon import listen as L, main as M
H,A,old,new,res=map(Path,sys.argv[1:6]); go=sys.argv[6:]==['score']; rules=[json.loads(f.read_text('utf8')) for f in (old,new)]; EARS=dict(o='ours',w='YourMT3+ song',s='YourMT3+ stem',d='dettato stem',m='sister song'); TOL=.05
MAP=dict(BD='kick',SD='snare',SS='snare',CLP='snare',CHH='closed',PHH='closed',OHH='open',CRC='crash',CHC='crash',SPC='crash',RD='crash',RB='crash')
def once(t,g=.03):
    o=[]
    for a in sorted(t):
        if not o or a-o[-1]>g: o.append(a)
    return o
def count(N,T):
    left=sorted(T); n=0
    for a in sorted(N):
        c=[v for v in left if abs(v-a)<=TOL]
        if c: left.remove(min(c,key=lambda v:abs(v-a))); n+=1
    return np.array([n,len(N),len(T)])
def one(i):
    d=json.loads((H/f'{i}.json').read_text()); h=d['heard']; T={c:[] for c in L.NAMES}
    for l in (A/f'{i}.txt').read_text().splitlines():
        if l.strip(): a,k=l.split('\t')[:2]; T[MAP.get(k,'perc')].append(float(a)+d['pad'])
    T={c:once(v) for c,v in T.items()}; R={}
    if 'drums' not in h: return i,{(n,c):count([],T[c]) for c in L.NAMES for n in ('before','now',*EARS.values())}
    th=M.told('drums',h); own=h['own']['drums']
    for c in L.NAMES:
        mine=[q for q in own.get(L.GROUP[c],()) if q['pitch']==L.NOTE[c]]; by={w:L.by_drum(x,c) for w,x in th.items()}
        for n,r in zip(('before','now'),rules): L._rules=lambda r=r:r; R[n,c]=count([q['t'] for q in L.agree(c,mine,by,song=h['accord'])],T[c])
        R[EARS['o'],c]=count([q['t'] for q in mine],T[c])
        for w in by: R[EARS[w],c]=count([q[0] for q in by[w]],T[c])
    return i,R
F=lambda z:2*z[0]/max(1,z[1]+z[2]); ids=sorted(int(f.stem) for f in H.glob('*.json')); V=dict(map(one,ids)); print('songs heard',len(ids),'of 114, missing',[i for i in range(114) if i not in V])
if go:
    out={}
    for g,K in (('whole songs',[i for i in ids if i<14]),('pieces',[i for i in ids if i>=14])):
        rg=np.random.default_rng(0); out[g]={}; print(g,len(K))
        for c in L.NAMES:
            z={n:sum(V[i][n,c] for i in K) for n in ('before','now',*EARS.values())}; X=[[K[j] for j in rg.integers(0,len(K),len(K))] for _ in range(2000)]; a=np.array([[V[i]['before',c],V[i]['now',c]] for i in K]); ix={i:n for n,i in enumerate(K)}; d=[F(s[1])-F(s[0]) for s in (a[[ix[i] for i in q]].sum(0) for q in X)]
            out[g][c]={n:[round(F(v),4),*map(int,v)] for n,v in z.items()}|{'gain 90%':[round(float(v),4) for v in np.percentile(d,[5,95])]}; print('  %-7s before %.3f now %.3f (%+.3f to %+.3f) | %s | true %d'%(c,F(z['before']),F(z['now']),*np.percentile(d,[5,95]),' '.join('%s %.3f'%(n,F(z[n])) for n in EARS.values()),z['now'][2]),flush=True)
    res.write_text(json.dumps(out,indent=1))
