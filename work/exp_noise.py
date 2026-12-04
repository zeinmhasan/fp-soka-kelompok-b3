import sys, numpy as np
from exp_voi import load, run
from soka.oracle import Oracle
from soka.scoring import quality
secs=float(sys.argv[1]); insts=sys.argv[2].split(',')
for iid in insts:
    P, inst, d = load(iid); orc=Oracle(inst, use_true=True)
    est=np.array(P.est_length,float); true=inst.length.astype(float)
    rs=np.random.default_rng(0); row=[]
    for name in ['n1','n3','n10','top30','top60']:
        if name.startswith('n'):
            s=int(name[1:])/100; L=true*np.exp(rs.normal(0,s,len(true)))
        else:
            k=int(name[3:])/100; L=est.copy(); idx=np.argsort(-est)[:int(k*len(est))]; L[idx]=true[idx]
        a,kk=run(P,L.tolist(),secs); r=orc.evaluate(a,kk)
        row.append(f"{name}:Q{quality(r.fitness,d['anchors']):.0f}")
    print(iid,' '.join(row),flush=True)
