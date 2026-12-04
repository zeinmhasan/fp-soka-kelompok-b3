"""Jalankan solve() dengan evaluator palsu (oracle aktual dibulatkan), lalu cek galat L per base."""
import random, sys, numpy as np
from exp_voi import load
from soka.oracle import Oracle, round_sig
import solver as S
iid=sys.argv[1]
P, inst, d = load(iid); orc=Oracle(inst,use_true=True); true=inst.length.astype(float)
class R: pass
class FakeEval:
    def __init__(s): s.used=0; s.remaining=P.budget
    def __call__(s, sols):
        out=[]
        for a,k in sols:
            s.used+=1; s.remaining-=1; r=R(); r.fitness=round_sig(orc.evaluate(a,k).fitness); out.append(r)
        return out
cap=[]
orig=S.invert
def inv(model,bases,prior,**kw):
    L=orig(model,bases,prior,**kw); cap.append((list(L),list(bases))); return L
S.invert=inv
seed=int(sys.argv[2]) if len(sys.argv)>2 else 1; P.seed=seed; sol=S.solve(P,FakeEval(),random.Random(seed))
for L,bases in cap:
    L=np.array(L); rel=L/true-1
    print('invert #bases',len(bases),'median|err| %.4f p90 %.4f max %.2f'%(np.median(abs(rel)),np.quantile(abs(rel),.9),abs(rel).max()))
L,bases=cap[-1]; L=np.array(L)
for b in bases:
    idx=np.array(list(b.obs)); 
    if len(idx)==0: continue
    rel=L[idx]/true[idx]-1
    tm=S.Model(P,true.tolist()); tm.load(b.assign,b.key)
    other=max(tm.C[j] for j in range(P.m) if j!=b.p)
    print(' base p',b.p,P.vms[b.p]['type'],'n',len(idx),'TRUE Cp/other %.2f'%(tm.C[b.p]/other),'minB %.1f'%min(tm.Bu),'median %.4f max %.2f'%(np.median(abs(rel)),abs(rel).max()))
print('final F', orc.evaluate(*sol).fitness)
rel=L/true-1; worst=np.argsort(-abs(rel))[:10]
for i in worst:
    obs=[(b.p, P.vms[b.p]['type'], round(b.obs[i]-b.f_obs,4)) for b in bases if i in b.obs]
    print('task',i,'ram',P.ram_req[i],'true %.0f est %.0f prior %.0f'%(true[i],L[i],S.prior_lengths(P.est_length)[i]), obs)
