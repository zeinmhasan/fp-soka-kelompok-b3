import random, sys, numpy as np
exec(open('diag3.py').read().split("for L,bases in cap:")[0])
L,bases=cap[-1]; L=np.array(L)
b=[b for b in bases if b.p==37][0]
tm=S.Model(P,true.tolist()); tm.load(b.assign,b.key)
em=S.Model(P,L.tolist()); em.load(b.assign,b.key)
def pe_split(md,p):
    f=[0.0,0.0]; 
    for i in md.q[p]:
        x=0 if f[0]<=f[1] else 1; f[x]+=md.et[p][i]
    return f
print('TRUE  f0,f1', pe_split(tm,37), ' EST f0,f1', pe_split(em,37))
print('ballast on p:', len(tm.q[37]), 'unknown-ram4096 in ballast:', sum(1 for i in tm.q[37] if P.ram_req[i]>2048))
for i in [153,633,40]:
    print(i,'obs',round(b.obs[i]-b.f_obs,4),'pred(true L) %.4f'%S.pred_delta(tm,b,i,true[i]),'pred(est L, x=true) %.4f'%S.pred_delta(em,b,i,true[i]), 'pred(est,est) %.4f'%S.pred_delta(em,b,i,L[i]))
