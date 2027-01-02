# Which votes to believe. votes.py <scratch> fit | final
# Every candidate was heard by some of: ours (o, or O when sure >= .6), YourMT3+ on the whole song (w), on the stem (s), (hearing the song without drums too was tried: no gain).
# fit: picks per part the set of votes to believe, on choosing songs only. Every source of songs counts the same. final: scores the kept choice once on songs never used.
# Bass of Slakh: some samplers sound an octave above the MIDI, so there the note's name counts (the beats check the octave). The score as written is printed too.
import sys,json,collections,itertools,warnings; warnings.filterwarnings('ignore'); T,what=sys.argv[1:3]; sys.path[:0]=['engine','tests','tools']; sys.path+=[T+'/pylib',T+'/ymtlib']
import numpy as np,yaml,pretty_midi; from pathlib import Path; from trackouts import KIT; from beatdecon import listen as L; B=Path(T)
DR=dict(kick=36,snare=38,closed=42,open=46,crash=49,perc=47); MDB=dict(KD=36,SD=38,SDB=38,SDD=38,SDF=38,SDG=38,SDNS=38,SST=38,CHH=42,PHH=42,OHH=46,CRC=49,CHC=49,RDC=49,RDB=49,SPC=49); CLEAR=.005; TOL=.05; FEW=100      # a source with fewer true hits of a part than this has no say in it
def songs(src,group):
    """(name, answers per part, heard, tempo, steadiness)"""
    if src=='beats':
        for sd in (range(211,221) if group=='choose' else range(201,211)):
            d=json.loads((B/f'fresh/{sd}.json').read_text()); o=json.loads((B/f'fresh/{sd}-ours.json').read_text()); t={p:[(a,k) for a,k,_ in d['truth'][p]] for p in('bass','other')}|{k:[(a,0) for a,p,_ in d['truth']['drums'] if p==v] for k,v in DR.items()}; yield sd,t,d['ymt'],o,d['bpm'],1.
    else:
        R=B/('full' if src=='slakh' else 'mdb'); G=json.loads((B/'full/songs/groups.json').read_text())[group] if src=='slakh' else [f.stem for f in sorted((R/'out').glob('*.json')) if json.loads(f.read_text())['group']==group]
        for s in G:
            d=json.loads((R/'out'/f'{s}.json').read_text())
            if src=='slakh':
                M=yaml.safe_load((R/'songs'/s/'metadata.yaml').read_text())['stems']; I=pretty_midi.PrettyMIDI(str(R/'songs'/s/'all_src.mid')).instruments; assert len(M)==len(I); I=[i for i,k in zip(I,sorted(M)) if M[k]['audio_rendered']]; b=lambda i:32<=i.program<40
                t=dict(bass=sorted({(q.start,q.pitch) for i in I if not i.is_drum and b(i) for q in i.notes}),other=sorted({(q.start,q.pitch) for i in I if not i.is_drum and not b(i) for q in i.notes}))|{k:sorted({(round(q.start,3),0) for i in I if i.is_drum for q in i.notes if KIT.get(q.pitch,47)==v}) for k,v in DR.items()}
            else:
                H=[l.split() for l in (R/'truth'/f'MusicDelta_{s}_subclass.txt').read_text().splitlines() if l.strip()]; t={k:sorted((float(a),0) for a,c in H if MDB.get(c,47)==v) for k,v in DR.items()}
            yield s,t,d['ymt'],d,d['bpm'],d['steady']
def near(by,a,k): c=[q for q in by.get(k,()) if abs(q[0]-a)<=TOL]; return min(c,key=lambda q:abs(q[0]-a)) if c else None
def right(g,t):
    by=collections.defaultdict(list); [by[k].append(a) for a,k in sorted(t)]; n=0
    for a,k in sorted(g):
        c=[v for v in by[k] if abs(v-a)<=TOL]
        if c: by[k].remove(min(c,key=lambda v:abs(v-a))); n+=1
    return n
def heard(part,Y,o):
    """candidates [time, key, votes] and what each ear says alone"""
    if part in DR:
        v=DR[part]; O=[(q['t'],0,q['sure']) for q in o['ours']['drums'] if q['pitch']==v]; E=dict(w=[(h[0],0) for h in Y['whole']['hits'] if KIT.get(h[1],47)==v],s=[(h[0],0) for h in Y['drums']['hits'] if KIT.get(h[1],47)==v])
    else:
        b=part=='bass'; ok=lambda n:(32<=n[3]<40)==b; O=[(q['t'],q['pitch'],q['sure']) for q in o['ours'][part]]; E=dict(w=[(n[0],n[2]) for n in Y['whole']['notes'] if ok(n)],n=[(n[0],n[2]) for n in Y['nodrums']['notes'] if ok(n)],s=[(n[0],n[2]) for n in Y[part]['notes']])
    C=[]; by=collections.defaultdict(list)
    for a,k,c,z in [(a,k,'O' if u>=.6 else 'o',0) for a,k,u in O]+[(a,k,c,1) for c,N in E.items() if c!='n' for a,k in N]:
        q=near(by,a,k)
        if q is None or c in q[2] or (c in 'oO' and set(q[2])&set('oO')): q=[a,k,'']; C.append(q); by[k].append(q)
        q[2]+=c
    return C,dict(ours=[(a,k) for a,k,_ in O])|{'YourMT3+ '+dict(w='whole',n='nodrums',s='stem')[c]:N for c,N in E.items()}
def tidy(N,bpm,steady,part): return N if part in DR else [(q['t'],q['pitch']) for q in L.tidy([dict(t=a,end=a+.1,pitch=k) for a,k in sorted(set(N))],bpm,steady)]
F=lambda c:2*c[0]/max(1,c[1]+c[2]); SRC=dict(slakh=list(DR)+['bass','other'],mdb=list(DR),beats=list(DR)+['bass','other'])
def load(group): return {s:list(songs(s,group)) for s in SRC if s!='mdb' or (B/'mdb/out').exists()}
def score(D,part,pick):
    """pick(candidates, alone, heard) -> notes. {source: [right, given, true]}; per song kept too"""
    r={}
    for s,S in D.items():
        if part not in SRC[s]: continue
        for who,t,Y,o,bpm,st in S:
            N=tidy(pick(*CACHE[s,who,part],o),bpm,st,part); A=t[part]
            r.setdefault(s,[]).append((right(N,A),len(N),len(A)))
            if part=='bass' and s=='slakh': n=[(a,k%12) for a,k in N]; m=[(a,k%12) for a,k in A]; r.setdefault('slakh name',[]).append((right(n,m),len(n),len(m)))
    return r
def mean(r,part): return np.mean([F(np.sum(v,0)) for s,v in r.items() if not(part=='bass' and s=='slakh') and np.sum(v,0)[2]>=FEW])
CACHE={}; RIV={}
def fill(D):
    for s,S in D.items():
        for who,t,Y,o,_,_ in S:
            for p in SRC[s]: CACHE[s,who,p]=heard(p,Y,o)
def right_share(D,part,names):
    """How often each pattern of votes is right, every source counting the same"""
    r={}
    for s,S in D.items():
        c=collections.Counter(); g=collections.Counter()
        if part not in SRC[s]: continue
        for who,t,*_ in S:
            by=collections.defaultdict(list); m=12 if part=='bass' and s=='slakh' else 999; [by[k%m].append((a,)) for a,k in t[part]]
            for q in CACHE[s,who,part][0]: x=''.join(sorted(q[2])); c[x]+=1; g[x]+=near(by,q[0],q[1]%m) is not None
        if sum(len(q[1][part]) for q in S)<FEW: continue
        for x in c: r.setdefault(x,[]).append((g[x]+1)/(c[x]+2))
    return {x:round(float(np.mean(r.get(x) or r.get(''.join(sorted(x.replace('O','o'))),[.5]))),3) for x in names}
def show(D,part,keep):
    W={n:(lambda c,a,o,n=n:a[n]) for n in next(CACHE[k] for k in CACHE if k[2]==part)[1]}; W['votes']=chosen(keep)
    if part in('bass','other'): W['mix']=lambda c,a,o:[(q['t'],q['pitch']) for q in o['both'][part]]
    print(part,{s:sum(len(q[1][part]) for q in S) for s,S in D.items() if part in SRC[s]}); R={w:score(D,part,f) for w,f in W.items()}; R|={w:score({'slakh':D['slakh']},part,lambda c,a,o,w=w:RIV[w][id(o),part]) for w in sorted(RIV) if any(k[1]==part for k in RIV[w])}; rg=np.random.default_rng(1)
    for w,r in sorted(R.items(),key=lambda q:-mean(q[1],part)):
        lo={s:np.percentile([F(np.sum([v[j] for j in i],0)) for i in rg.integers(0,len(v),(300,len(v)))],(5,95)) for s,v in r.items()}
        print('   %-18s average %.3f   '%(w,mean(r,part))+'  '.join('%s %.3f (%.2f-%.2f)'%(s,F(np.sum(v,0)),*lo[s]) for s,v in r.items()))
if __name__=='__main__':
    K=B/'votes.json'
    def trust(c): m=[q for q in c if set(q[2])&set('oO')]; return sum(len(q[2])>1 for q in m)/len(m) if m else 1.          # how much of what our ear heard somebody confirms
    def chosen(k): return lambda c,a,o:a['ours'] if trust(c)<k['limit'] else [(q[0],q[1]) for q in c if ''.join(sorted(q[2])) in k['votes']]
    if what=='fit':
        p=sys.argv[3]; D=load('choose'); fill({s:S for s,S in D.items()}); res=[]
        names=sorted({''.join(sorted(q[2])) for (s,w,pp),(c,_) in CACHE.items() if pp==p for q in c})
        for g in (0,.3,.4,.5,.6,.7,.8,.9):
            best=set(x for x in names if len(x)>1 or x=='O'); val=lambda S:mean(score(D,p,chosen(dict(limit=g,votes=S))),p); b=val(best)
            while True:
                v,x=max((val(best^{x}),x) for x in names)
                if v<b+CLEAR: break
                best^={x}; b=v
            res.append((b,g,sorted(best))); print(p,'limit',g,'%.4f'%b,' '.join(sorted(best)),flush=True)
        top=max(r[0] for r in res); b,g,best=next(r for r in res[::-1] if r[0]>=top-CLEAR); best=set(best)               # no clear difference: our own ear, the one the plugin was tested with
        for x in list(names)+[''.join(sorted(x.replace('o','O'))) for x in names]:
            if 'O' in x and sum(''.join(sorted(q[2]))==x for (s,w,pp),(c,_) in CACHE.items() if pp==p for q in c)<5: best=best-{x}|({x} if ''.join(sorted(x.replace('O','o'))) in best else set()); names=sorted(set(names)|{x})
        k=dict(limit=g,votes=sorted(best),share=right_share(D,p,names)); (B/f'votes-{p}.json').write_text(json.dumps(k)); show(D,p,k)
    else:
        D=load('final'); fill(D)
        for s,t,Y,o,_,_ in D['slakh']:                          # the rivals heard the same songs and the same stems
            G=lambda f:json.loads((B/'full/rivals'/f).read_text()); w=G(f'dettato-{s}-whole.json')
            for p in list(DR)+['bass','other']:
                if p in DR:
                    h=lambda N:[(n[0],0) for n in N if n[4] and KIT.get(n[2],47)==DR[p]]; RIV.setdefault('dettato whole',{})[id(o),p]=h(w); RIV.setdefault('dettato stem',{})[id(o),p]=h(G(f'dettato-{s}-drums.json')); RIV.setdefault('ADT_STR stem',{})[id(o),p]=h(G(f'adt-{s}-drums.json'))
                else: RIV['dettato whole'][id(o),p]=[(n[0],n[2]) for n in w if not n[4] and (32<=n[3]<40)==(p=='bass')]; RIV['dettato stem'][id(o),p]=[(n[0],n[2]) for n in G(f'dettato-{s}-{p}.json') if not n[4]]
        print({s:len(v) for s,v in D.items()}); [show(D,p,json.loads((B/f'votes-{p}.json').read_text())) for p in list(DR)+['bass','other']]
