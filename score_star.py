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
def open_new(mine,by_all,song,r=json.loads((Path(__file__).resolve().parent/'frozen-open.json').read_text())):
    """The frozen candidate for open hats: besides the votes it looks at the other drums heard at that moment (near) and at how much every ear writes (busy). by_all: {drum: {ear: times}}."""
    import bisect; E='o'+r['hears']; all_=[]                                # candidates as in listen.agree
    for c in E:
        for q in (mine if c=='o' else [dict(t=a) for a in by_all['open'][c]]):
            near=[p for p in all_ if abs(p['t']-q['t'])<=.05]; p=min(near,key=lambda p:abs(p['t']-q['t'])) if near else None
            if p is None or c in p['by']: p=dict(q,by=''); all_.append(p)
            p['by']+=c
    if not all_: return []
    w=np.array(r['weights']); here=L.accord([dict(q,pitch=46) for q in mine],{c:[(a,a+.1,46) for a in by_all['open'][c]] for c in r['hears']})[0]; z=L._share(all_,dict(hears=r['hears'],looks_at=['part','song'],weights=w[:158]),here,song); z=np.log(z/(1-z))
    ix={(p,c):sorted(by_all[p][c]) for p in by_all for c in E}; O=[p for p in L.NAMES if p!='open']
    def at(t,a,g=.03): j=bisect.bisect_left(t,a-g); return j<len(t) and t[j]<=a+g
    sec=max(20.,max([a for c in E for a in ix['kick',c][-1:]]+[20.])); n=np.array([len(ix['open',c]) for c in E],float); dens=np.log((n+1)/sec*60); rel=np.log((n+1)/(np.median(n)+1)); v=np.array([[c in q['by'] for c in E] for q in all_],float); k=len(all_)
    X=np.concatenate([np.array([[at(ix[p,c],q['t']) for p in O for c in E] for q in all_],float),v*rel,v*dens,np.tile(rel,(k,1)),np.tile(dens,(k,1))/5],1); z=1/(1+np.exp(-(z+X@w[158:]))); return [q['t'] for q,p in zip(all_,z) if p>=r['need']]
def one(i):
    d=json.loads((H/f'{i}.json').read_text()); h=d['heard']; T={c:[] for c in L.NAMES}
    for l in (A/f'{i}.txt').read_text().splitlines():
        if l.strip(): a,k=l.split('\t')[:2]; T[MAP.get(k,'perc')].append(float(a)+d['pad'])
    T={c:once(v) for c,v in T.items()}; R={}
    if 'drums' not in h: return i,{(n,c):count([],T[c]) for c in L.NAMES for n in ('before','now',*EARS.values())}
    th=M.told('drums',h); own=h['own']['drums']; L._rules=lambda: rules[1]; all_={c:dict({w:[q[0] for q in L.by_drum(x,c)] for w,x in th.items()},o=[q['t'] for q in own.get(L.GROUP[c],()) if q['pitch']==L.NOTE[c]]) for c in L.NAMES}
    for c in L.NAMES:
        mine=[q for q in own.get(L.GROUP[c],()) if q['pitch']==L.NOTE[c]]; by={w:L.by_drum(x,c) for w,x in th.items()}
        for n,r in zip(('before','now'),rules): L._rules=lambda r=r:r; R[n,c]=count([q['t'] for q in L.agree(c,mine,by,song=h['accord'])],T[c])
        if c=='open': R['now',c]=count(open_new(mine,all_,h['accord']),T[c])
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
