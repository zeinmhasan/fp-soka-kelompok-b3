"""Inti penjadwal (versi pengembangan). Nanti digabung ke solver.py (submission harus 1 berkas).

Model jadwal: setiap VM punya antrean task yang diurutkan menurut key (= prio) lalu id, persis seperti
evaluator. Statistik per VM disimpan, jadi sebuah move hanya menyimulasikan ulang VM yang disentuh.
"""
import math
import time
from bisect import insort

LATE_TOL = 0.05


class Model:
    def __init__(self, P, lengths, sla_mult=1.0):
        self.P = P
        n, m = P.n, P.m
        self.n, self.m = n, m
        self.pes = list(P.pes)
        self.mips = list(P.mips)
        self.rate = list(P.rate)
        self.et = [[lengths[i] / P.mips[j] for i in range(n)] for j in range(m)]
        dl = P.deadline if P.deadline is not None else [math.inf] * n
        self.dl = list(dl)
        self.dlt = [d + LATE_TOL for d in dl]
        w = P.weights
        Mn, Cn = P.bounds["makespan_norm"], P.bounds["cost_norm"]
        self.wM = w["makespan"] / Mn
        self.wC = w["cost"] / Cn
        self.wI = w["imbalance"]
        sla = w.get("sla", 0.0) if P.deadline is not None else 0.0
        self.wT = sla_mult * sla / n / Mn
        self.wK = sla_mult * sla / n
        self.lam = w.get("lambda", 3.0)
        self.D = P.constraints.get("deadline_s")
        self.Cmax = P.constraints.get("cost_max")
        self.elig = [P.eligible_vms(i) for i in range(n)]

    # ------------------------------------------------------------------ simulasi satu VM
    def sim(self, j, q):
        e = self.et[j]
        dl = self.dl
        dlt = self.dlt
        tard = 0.0
        late = 0
        if self.pes[j] == 1:
            t = 0.0
            for i in q:
                t += e[i]
                if t > dl[i]:
                    tard += t - dl[i]
                    if t > dlt[i]:
                        late += 1
            return t, t, tard, late
        f0 = f1 = 0.0
        for i in q:
            if f0 <= f1:
                f0 += e[i]
                t = f0
            else:
                f1 += e[i]
                t = f1
            if t > dl[i]:
                tard += t - dl[i]
                if t > dlt[i]:
                    late += 1
        return (f0 if f0 > f1 else f1), f0 + f1, tard, late

    # ------------------------------------------------------------------ state
    def load(self, assign, key):
        m = self.m
        self.assign = list(assign)
        self.key = list(key)
        k = self.key
        self.q = [[] for _ in range(m)]
        for i in sorted(range(self.n), key=lambda i: (k[i], i)):
            self.q[assign[i]].append(i)
        self.C = [0.0] * m
        self.Bu = [0.0] * m
        self.T = [0.0] * m
        self.K = [0] * m
        self.cost = 0.0
        self.sumB = 0.0
        self.sumT = 0.0
        self.sumK = 0
        for j in range(m):
            self._put(j, self.sim(j, self.q[j]))
        self.F = self.total()
        return self.F

    def _put(self, j, st):
        C, busy, tard, late = st
        b = busy / self.pes[j]
        self.cost += (busy - self.Bu[j] * self.pes[j]) * self.rate[j]
        self.sumB += b - self.Bu[j]
        self.sumT += tard - self.T[j]
        self.sumK += late - self.K[j]
        self.C[j] = C
        self.Bu[j] = b
        self.T[j] = tard
        self.K[j] = late

    def total(self):
        M = max(self.C)
        mb = self.sumB / self.m
        F = self.wM * M + self.wC * self.cost + self.wT * self.sumT + self.wK * self.sumK
        if mb > 0:
            F += self.wI * (max(self.Bu) - min(self.Bu)) / mb
        if self.D and M > self.D:
            F += self.lam * (M - self.D) / self.D
        if self.Cmax and self.cost > self.Cmax:
            F += self.lam * (self.cost - self.Cmax) / self.Cmax
        return F

    def solution(self):
        return list(self.assign), list(self.key)

    # ------------------------------------------------------------------ moves (diterapkan, bisa di-undo)
    def _ins(self, q, i):
        k = self.key
        q2 = list(q)
        insort(q2, i, key=lambda t: (k[t], t))
        return q2

    def _snap(self, j):
        return (j, self.q[j], self.C[j], self.Bu[j] * self.pes[j], self.T[j], self.K[j])

    def _restore(self, s):
        j, q, C, busy, T, K = s
        self.q[j] = q
        self._put(j, (C, busy, T, K))

    def move(self, i, b):
        a = self.assign[i]
        undo = (self._snap(a), self._snap(b), ((i, a),), None)
        qa = list(self.q[a])
        qa.remove(i)
        self.q[a] = qa
        self.q[b] = self._ins(self.q[b], i)
        self._put(a, self.sim(a, qa))
        self._put(b, self.sim(b, self.q[b]))
        self.assign[i] = b
        return self.total(), undo

    def swap(self, i, k):
        a, b = self.assign[i], self.assign[k]
        undo = (self._snap(a), self._snap(b), ((i, a), (k, b)), None)
        qa = list(self.q[a])
        qa.remove(i)
        qb = list(self.q[b])
        qb.remove(k)
        self.assign[i], self.assign[k] = b, a
        self.q[a] = self._ins(qa, k)
        self.q[b] = self._ins(qb, i)
        self._put(a, self.sim(a, self.q[a]))
        self._put(b, self.sim(b, self.q[b]))
        return self.total(), undo

    def rekey(self, i, nk):
        a = self.assign[i]
        undo = (self._snap(a), None, (), (i, self.key[i]))
        qa = list(self.q[a])
        qa.remove(i)
        self.key[i] = nk
        self.q[a] = self._ins(qa, i)
        self._put(a, self.sim(a, self.q[a]))
        return self.total(), undo

    def undo(self, u):
        sa, sb, moved, rk = u
        if rk is not None:
            self.key[rk[0]] = rk[1]
        for i, src in moved:
            self.assign[i] = src
        self._restore(sa)
        if sb is not None:
            self._restore(sb)


# ---------------------------------------------------------------------- heuristik awal
def mct(model, order):
    """List scheduling: task (menurut `order`) ke VM dengan completion time minimum."""
    free = [[0.0] * model.pes[j] for j in range(model.m)]
    assign = [0] * model.n
    et = model.et
    for i in order:
        bj, bt = 0, math.inf
        for j in model.elig[i]:
            f = free[j]
            t = (f[0] if len(f) == 1 or f[0] <= f[1] else f[1]) + et[j][i]
            if t < bt:
                bj, bt = j, t
        f = free[bj]
        x = 0 if len(f) == 1 or f[0] <= f[1] else 1
        f[x] = bt
        assign[i] = bj
    return assign


# ---------------------------------------------------------------------- simulated annealing
def anneal(model, rng, t_stop, iters, T0, T1, p_swap=0.3, p_key=0.15, p_crit=0.3):
    m = model
    n = m.n
    cur = m.F
    best = cur
    best_sol = m.solution()
    elig = m.elig
    assign = m.assign
    q = m.q
    C = m.C
    rnd = rng.random
    rr = rng.randrange
    lt0, lt1 = math.log(T0), math.log(T1)
    t_start = time.process_time()
    span = max(t_stop - t_start, 1e-9)
    tprog = 0.0
    jM = 0
    dl = m.dl
    for it in range(iters):
        if (it & 255) == 0:
            now = time.process_time()
            if now > t_stop:
                break
            tprog = (now - t_start) / span
            jM = C.index(max(C))
        prog = it / iters
        T = math.exp(lt0 + (lt1 - lt0) * (prog if prog > tprog else tprog))
        if rnd() < p_crit and q[jM]:
            qc = q[jM]
            i = qc[rr(len(qc))]
        else:
            i = rr(n)
        r = rnd()
        if r < p_key:
            # urutan: kembali ke deadline (EDD) atau tunda ke belakang antrean
            cur_k = m.key[i]
            nk = dl[i] + 1e12 if cur_k <= dl[i] + 1.0 else dl[i]
            if nk == cur_k:
                continue
            F, u = m.rekey(i, nk)
        elif r < p_key + p_swap:
            k = rr(n)
            a, b = assign[i], assign[k]
            if a == b or b not in elig[i] or a not in elig[k]:
                continue
            F, u = m.swap(i, k)
        else:
            e = elig[i]
            b = e[rr(len(e))]
            if b == assign[i]:
                continue
            F, u = m.move(i, b)
        d = F - cur
        if d <= 0 or rnd() < math.exp(-d / T):
            cur = F
            if F < best - 1e-12:
                best = F
                best_sol = m.solution()
        else:
            m.undo(u)
    return best, best_sol
