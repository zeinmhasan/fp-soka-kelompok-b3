"""Per-grup akurasi inversi dalam solver penuh (meniru fase timbangan) untuk satu instance."""
import random, sys, time, numpy as np
from exp_voi import load
from soka.oracle import Oracle, round_sig
import solver as S
iid=sys.argv[1]
P, inst, d = load(iid); orc=Oracle(inst,use_true=True); true=inst.length.astype(float)
class FakeEval:
    def __init__(s): s.used=0; s.remaining=P.budget
    def __call__(s, sols):
        out=[]
        for a,k in sols:
            s.used+=1; s.remaining-=1
            class R: pass
            r=R(); r.fitness=round_sig(orc.evaluate(a,k).fitness); out.append(r)
        return out
# jalankan solve, tapi tangkap L via monkeypatch invert
cap={}
orig=S.invert
def inv(model,bases,**kw):
    L=orig(model,bases,**kw); cap['L']=list(L); cap['bases']=bases; return L
S.invert=inv
sol=S.solve(P,FakeEval(),random.Random(1))
L=np.array(cap['L']); prior=np.array(S.prior_lengths(P.est_length))
for b in cap['bases']:
    idx=np.array(b.probes); rel=L[idx]/true[idx]-1
    print('base p',b.p,'type',P.vms[b.p]['type'],'n',len(idx),'median|err| %.4f p90 %.4f bias %.4f'%(np.median(abs(rel)),np.quantile(abs(rel),.9),np.median(rel)))
probed=set(i for b in cap['bases'] for i in b.probes)
un=np.array([i for i in range(P.n) if i not in probed])
if len(un): print('unprobed',len(un),'prior median|err| %.3f'%np.median(abs(prior[un]/true[un]-1)))
r=orc.evaluate(*sol); print('final true F %.4f'%r.fitness)
tm=S.Model(P,true.tolist()); print('true-model F of final', tm.load(*sol))
