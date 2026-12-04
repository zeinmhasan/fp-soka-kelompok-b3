import random, sys, time, numpy as np
from exp_voi import load
from soka.oracle import Oracle
from soka.scoring import quality
import solver as S
iid=sys.argv[1]
P, inst, d = load(iid); orc=Oracle(inst,use_true=True); true=inst.length.astype(float).tolist()
out=[]
for secs in [3,6,12,24]:
    qs=[]
    for seed in [1,2]:
        md=S.Model(P,true,sla_mult=2.5); key=list(P.deadline)
        md.load(S.mct(md,sorted(range(P.n),key=lambda i:key[i])),key)
        f,sol=S.anneal(md,random.Random(seed),time.process_time()+secs,10**9,0.003,0.00003)
        qs.append(quality(orc.evaluate(*sol).fitness,d['anchors']))
    out.append(f"{secs}s:Q{np.mean(qs):.1f}")
print(iid,' '.join(out),flush=True)
