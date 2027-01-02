# one cut-off per part, chosen on notes from songs the weights did not learn from; 'fair' chooses it for each song without that song
import sys,os; T=sys.argv[1]; p=sys.argv[2]; s=open(T+'/mono.py').read(); s=s[:s.index("L_='o'+use")].replace("PP=sys.argv[2:]","PP=[]"); s=s.replace('exec(s)',"s=s.replace('musc-out','ps2-out'); exec(s)",1); exec(s)
M=Part({'made':[('made',mt,mY,mo,120.,1.)]},QM,p); k0=('made','made'); P=Part(D,Q,p); G=[round(x,3) for x in np.arange(.2,.751,.05)]
for kind,l2 in [a.rsplit(':',1) for a in sys.argv[3:]]:
    MONO='mono' in kind; l2=float(l2); C={}
    for k in P.K:
        b=P.fit([q for q in P.K if q!=k],kind,l2)[0]; C[k]=[P.count(k,P.pick(k,b,g,kind)) for g in G]
    def best(K): v=np.array([np.mean([F(sum(C[k][i] for k in K if k[0]==x)) for x in P.big if any(k[0]==x for k in K)]) for i in range(len(G))]); return v,int(np.convolve(np.pad(v,1,'edge'),[.25,.5,.25],'valid').argmax())
    v,i=best(P.K); fair={k:C[k][best([q for q in P.K if q!=k])[1]] for k in P.K}; b=P.fit(P.K,kind,l2)[0]; m=M.count(k0,M.pick(k0,b,G[i],kind)); own={k:P.count(k,P.pick(k,b,G[i],kind)) for k in P.K}
    print('%-6s %-22s fair %.3f  %s | need %.2f | on learning songs %.3f | made beat %s | curve %s'%(p,kind,P.mean(fair),P.by(fair),G[i],P.mean(own),[int(x) for x in m],' '.join('%.3f'%x for x in v)),flush=True)

r={k:P.count(k,votes(P,k,fit_votes(P,[q for q in P.K if q!=k],use),use)) for k in P.K}; print('%-6s votes %-16s fair %.3f  %s | made beat %s'%(p,use,P.mean(r),P.by(r),[int(x) for x in M.count(k0,votes(M,k0,fit_votes(P,P.K,use),use))]),flush=True)
