"""Trade-off Q vs K: SA dengan durasi aktual, bobot SLA dikali `mult`."""
import random, sys, time, numpy as np
from exp_voi import load
from soka.oracle import Oracle
from soka.scoring import quality, compliance, violation_measure
import solver as S
iid=sys.argv[1]; secs=float(sys.argv[2])
P, inst, d = load(iid); orc=Oracle(inst,use_true=True); true=inst.length.astype(float).tolist()
out=[]
for mult in [1.0,1.5,2.0,3.0]:
    qs=[];ks=[]
    for seed in [1,2]:
        md=S.Model(P,true,sla_mult=mult); key=list(P.deadline)
        md.load(S.mct(md,sorted(range(P.n),key=lambda i:key[i])),key)
        f,sol=S.anneal(md,random.Random(seed),time.process_time()+secs,10**9,0.003,0.00003)
        r=orc.evaluate(*sol); qs.append(quality(r.fitness,d['anchors'])); ks.append(compliance(violation_measure(r.metrics,3.0),d['compliance_refs']))
    q=np.mean(qs);k=np.mean(ks); out.append(f"x{mult}: Q{q:.1f} K{k:.1f} tot{0.75*q+0.15*k:.1f}")
print(iid,' | '.join(out),flush=True)
