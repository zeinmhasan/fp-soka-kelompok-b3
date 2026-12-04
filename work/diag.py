"""Diagnostik timbangan: bangun jadwal dasar + probe, evaluasi dgn oracle aktual (dibulatkan), inversi,
bandingkan dengan durasi aktual."""
import random, sys, time, numpy as np
from exp_voi import load
from soka.oracle import Oracle, round_sig
import solver as S
iid = sys.argv[1]
P, inst, d = load(iid); orc = Oracle(inst, use_true=True)
true = inst.length.astype(float); n, m = P.n, P.m
prior = S.prior_lengths(P.est_length)
key0 = list(P.deadline)
mdl = S.Model(P, prior)
a0 = S.mct(mdl, sorted(range(n), key=lambda i: key0[i])); mdl.load(a0, key0)
f, sol0 = S.anneal(mdl, random.Random(1), time.process_time()+2, 10**9, 0.003, 0.00003)
vm_speed = sorted(range(m), key=lambda j: (P.mips[j]*P.pes[j], P.mips[j], j))
z = vm_speed[0]; p = [j for j in vm_speed if P.pes[j]==1 and j!=z][0]
tasks = [i for i in range(n) if p in mdl.eligset[i]]
b, ok = S.make_base(mdl, sol0[0], sol0[1], p, z, avoid=set())
mdl.load(b.assign, b.key)
print('ok', ok, 'C_p', mdl.C[p], 'max other', max(mdl.C[j] for j in range(m) if j!=p), 'ballast', len(mdl.q[p]))
# true model
tm = S.Model(P, true.tolist()); tm.load(b.assign, b.key)
print('TRUE C_p', tm.C[p], 'max other', max(tm.C[j] for j in range(m) if j!=p), 'minB', min(tm.Bu))
b.probes = [i for i in tasks if b.assign[i] != p]
b.f_obs = round_sig(orc.evaluate(b.assign, b.key).fitness)
for i in b.probes:
    a,k = S.probe_solution(b,i); b.obs[i] = round_sig(orc.evaluate(a,k).fitness)
L = np.array(S.invert(S.Model(P, prior), [b], prior=prior))
idx = np.array(b.probes)
rel = L[idx]/true[idx]-1; rel0 = np.array(prior)[idx]/true[idx]-1
print('probed', len(idx), 'prior err median %.3f  after %.4f  p90 %.4f max %.3f' % (np.median(abs(rel0)), np.median(abs(rel)), np.quantile(abs(rel),.9), abs(rel).max()))
worst = idx[np.argsort(-abs(rel))[:8]]
for i in worst: print('  task',i,'true',true[i],'est',L[i],'prior',prior[i], 'home VM', b.assign[i])
