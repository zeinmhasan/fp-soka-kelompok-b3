"""SOKA Judge - Hybrid Task Scheduling 2026 - kelompok B-3.

Ide: durasi aktual task tidak diketahui, tetapi evaluator menjawab fitness yang dihitung dengan rumus yang
kita ketahui persis. Jadi kita bisa "menimbang" task satu per satu:

  1. Prior (0 FE)    : estimasi dikoreksi dengan tabel galat calibration.json -> durasi awal L.
  2. Jadwal awal     : list scheduling + simulated annealing (SA) di surrogate -> 1 FE untuk dievaluasi.
  3. Timbangan (FE)  : jadwal dasar dibuat sedemikian rupa sehingga satu VM lambat (VM timbangan) jelas
                       menjadi VM penentu makespan, dan satu VM dikosongkan (beban minimum = 0). Probe untuk
                       task i = jadwal dasar + task i dipindah ke ujung antrean VM timbangan. Selisih fitness
                       probe dan jadwal dasar hampir seluruhnya berasal dari durasi task i.
  4. Inversi (0 FE)  : untuk setiap probe, cari L_i sehingga selisih fitness PREDIKSI (simulator kita, rumus
                       sama dengan evaluator) = selisih fitness HASIL EVALUATOR. Diulang beberapa putaran
                       (Gauss-Seidel) karena besaran agregat (rata-rata beban, dsb.) ikut bergantung pada L.
  5. Optimasi (0 FE) : SA di surrogate yang sudah memakai durasi hasil timbangan; kandidat terbaik dievaluasi.

Log ditulis ke stderr.
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import math
import sys
import time
from bisect import insort

from soka_sdk import BudgetExhausted, run

LATE_TOL = 0.05
BIG_KEY = 1e12         # prio probe: pasti paling belakang di antrean
DEFER = 1e9            # prio task yang "ditunda" oleh SA (deadline + DEFER), tetap < BIG_KEY
CPU_FRAC = 0.80        # bagian CPU limit yang boleh dipakai
WALL_FRAC = 0.80       # bagian wall-time limit yang boleh dipakai
MARGIN = 0.30          # VM timbangan harus > (1 + MARGIN) x completion VM lain (pemberat sudah ditimbang)
MARGIN_PRIOR = 0.80    # ... bila pemberat belum ditimbang (galat estimasi ~40%)
SLA_MULT = 2.5         # pengali bobot SLA di objective SA
SA_SHARE = 0.45        # minimal bagian jatah CPU untuk SA final
EXTRA_ROUNDS = 2       # putaran timbangan tambahan bila FE & CPU cukup


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ============================================================================ 1. prior dari calibration.json
# rata-rata 1/r (r = est/aktual) per 20 bin peringkat panjang task, dihitung dari conditional_table kit
_INV_R = [0.7131, 0.7314, 0.7362, 0.7222, 0.7642, 0.7676, 0.7937, 0.8220, 0.8959, 0.9931,
          1.0326, 1.1004, 1.0895, 1.1579, 1.1711, 1.3025, 1.3376, 1.4061, 1.4593, 1.5389]


def prior_lengths(est):
    """Durasi awal: est x faktor koreksi rata-rata menurut peringkat est (task pendek cenderung
    di-overestimate, task panjang di-underestimate)."""
    n = len(est)
    order = sorted(range(n), key=lambda i: est[i])
    L = [0.0] * n
    for r, i in enumerate(order):
        b = min(int((r + 0.5) / n * 20), 19)
        L[i] = max(est[i] * _INV_R[b], 1.0)
    return L


# ============================================================================ 2. simulator inkremental
class Model:
    """Jadwal = satu antrean per VM, diurutkan menurut (key, id) seperti evaluator. Statistik per VM
    disimpan, jadi sebuah move hanya menyimulasikan ulang VM yang disentuh."""

    def __init__(self, P, L, sla_mult=1.0):
        n, m = P.n, P.m
        self.n, self.m = n, m
        self.pes = list(P.pes)
        self.mips = list(P.mips)
        self.rate = list(P.rate)
        self.L = list(L)
        self.et = [[L[i] / P.mips[j] for i in range(n)] for j in range(m)]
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
        self.eligset = [set(e) for e in self.elig]

    def set_length(self, i, x):
        self.L[i] = x
        for j in range(self.m):
            self.et[j][i] = x / self.mips[j]

    def sim(self, j, q):
        """Simulasi satu VM: (completion, busy, total tardiness, jumlah task terlambat)."""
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
        self.cost = self.sumB = self.sumT = 0.0
        self.sumK = 0
        for j in range(m):
            self._put(j, self.sim(j, self.q[j]))
        self.F = self.total()
        return self.F

    def resim(self, j):
        self._put(j, self.sim(j, self.q[j]))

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

    # ---- move (langsung diterapkan; kembalikan (F baru, catatan undo))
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

    def move(self, i, b, nk=None):
        """Pindahkan task i ke VM b (nk: sekalian ganti key-nya)."""
        a = self.assign[i]
        undo = (self._snap(a), self._snap(b), ((i, a),), (i, self.key[i]))
        qa = list(self.q[a])
        qa.remove(i)
        self.q[a] = qa
        if nk is not None:
            self.key[i] = nk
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


# ============================================================================ 3. heuristik + SA
def mct(model, order):
    """List scheduling: task (urut `order`) ke VM eligible dengan completion time paling kecil."""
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


def anneal(model, rng, t_stop, iters, T0, T1, p_swap=0.3, p_key=0.15, p_crit=0.3):
    """Simulated annealing di surrogate. Move: pindah VM, tukar VM dua task, atau ubah urutan
    (kembali ke urutan deadline / tunda ke ujung antrean). Pendinginan geometris T0 -> T1 menurut
    iterasi atau waktu (mana yang lebih jauh)."""
    m = model
    n = m.n
    cur = m.F
    best = cur
    best_sol = m.solution()
    elig = m.elig
    eligset = m.eligset
    assign = m.assign
    q = m.q
    C = m.C
    dl = m.dl
    rnd = rng.random
    rr = rng.randrange
    lt0, lt1 = math.log(T0), math.log(T1)
    t_start = time.process_time()
    span = max(t_stop - t_start, 1e-9)
    tprog = 0.0
    jM = 0
    T = T0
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
            if dl[i] == math.inf:      # tanpa deadline: urutan tidak diubah (prio harus bilangan hingga)
                continue
            ck = m.key[i]
            nk = dl[i] + DEFER if ck <= dl[i] + 1.0 else dl[i]
            if nk == ck or nk != nk:
                continue
            F, u = m.rekey(i, nk)
        elif r < p_key + p_swap:
            k = rr(n)
            a, b = assign[i], assign[k]
            if a == b or b not in eligset[i] or a not in eligset[k]:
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


# ============================================================================ 4. timbangan (probe)
class Base:
    """Jadwal dasar untuk menimbang: VM timbangan `p` jelas paling lambat selesai, VM `z` kosong."""

    def __init__(self, assign, key, p, z):
        self.assign, self.key, self.p, self.z = assign, key, p, z
        self.f_obs = None
        self.probes = []      # task yang ditimbang di jadwal dasar ini
        self.obs = {}         # task id -> fitness probe (hasil evaluator)


def _cheapest_other(m, i, banned):
    cands = [j for j in m.elig[i] if j not in banned]
    if not cands:
        return None
    return min(cands, key=lambda j: m.C[j] + m.et[j][i])


def make_base(model, assign, key, p, z, avoid, known=None):
    """Bangun jadwal dasar dari (assign, key):
    - VM z dikosongkan (beban minimum = 0, jadi suku load-balance tidak "lompat" antar-probe);
    - task `avoid` (yang akan ditimbang di sini) dikeluarkan dari p;
    - VM p diberi pemberat (task terbesar) sampai completion p > (1 + MARGIN) x completion VM lain;
    - VM 2-core: ditambah task pengisi supaya kedua core selesai hampir bersamaan, sehingga task yang
      ditaruh di ujung antrean pasti menambah completion VM itu.
    `known`: himpunan task yang durasinya sudah ditimbang (diutamakan sebagai pemberat/pengisi)."""
    m = model
    n = m.n
    m.load(list(assign), list(key))
    banned = (z, p)
    for i in list(m.q[z]):
        b = _cheapest_other(m, i, banned)
        if b is not None:
            m.move(i, b)
    # VM 2-core: pembagian beban antar-core harus bisa diprediksi, jadi pemberat hanya task yang sudah ditimbang
    strict = known is not None and m.pes[p] == 2
    for i in list(m.q[p]):
        if i in avoid or (strict and i not in known):
            b = _cheapest_other(m, i, banned)
            if b is not None:
                m.move(i, b)
    free = [i for i in range(n) if p in m.eligset[i] and m.assign[i] != p and i not in avoid and m.assign[i] != z
            and not (strict and i not in known)]
    if known:
        pool = sorted(free, key=lambda i: (i not in known, -m.L[i]))
    else:
        pool = sorted(free, key=lambda i: -m.L[i])
    used = set()
    margin = MARGIN if known else MARGIN_PRIOR
    for i in pool:
        other = max(m.C[j] for j in range(m.m) if j != p)
        if m.C[p] > (1.0 + margin) * other:
            break
        m.move(i, p)
        used.add(i)
    if m.pes[p] == 2:
        # pengisi: task (sebaiknya yang sudah ditimbang) dengan durasi ~ selisih kedua core
        fill = [i for i in free if i not in used and (known is None or i in known)]
        fill.sort(key=lambda i: m.et[p][i])
        for r in range(6):
            f0 = f1 = 0.0
            for i in m.q[p]:
                if f0 <= f1:
                    f0 += m.et[p][i]
                else:
                    f1 += m.et[p][i]
            gap = abs(f0 - f1)
            if gap < 0.002 * max(f0, f1) or not fill:
                break
            # task dengan et paling dekat ke gap
            lo, hi = 0, len(fill)
            while lo < hi:
                mid = (lo + hi) // 2
                if m.et[p][fill[mid]] < gap:
                    lo = mid + 1
                else:
                    hi = mid
            cand = [c for c in (lo - 1, lo) if 0 <= c < len(fill)]
            c = min(cand, key=lambda c: abs(m.et[p][fill[c]] - gap))
            if abs(m.et[p][fill[c]] - gap) >= gap:
                break
            i = fill.pop(c)
            m.move(i, p, BIG_KEY / 2 + r)
    other = max(m.C[j] for j in range(m.m) if j != p)
    ok = m.C[p] > (1.0 + margin) * other
    return Base(list(m.assign), list(m.key), p, z), ok


def probe_solution(base, i):
    a = list(base.assign)
    k = list(base.key)
    a[i] = base.p
    k[i] = BIG_KEY
    return a, k


def pred_delta(model, base, i, x):
    """Selisih fitness prediksi (probe - dasar) bila durasi task i = x. Model harus sudah di-load dengan
    jadwal dasar; state model dikembalikan seperti semula."""
    old = model.L[i]
    a = model.assign[i]
    model.set_length(i, x)
    model.resim(a)
    f_base = model.total()
    F, u = model.move(i, base.p, BIG_KEY)
    model.undo(u)
    model.set_length(i, old)
    model.resim(a)
    return F - f_base


def ulp(f):
    """Lebar langkah pembulatan 4 angka penting di sekitar f."""
    if not f or f <= 0:
        return 1e-3
    return 10.0 ** (math.floor(math.log10(f)) - 3)


def invert(model, bases, prior, prior_sd=0.5, sweeps=10, t_stop=math.inf):
    """Estimasi durasi gabungan (Bayesian, kuadrat terkecil berbobot):
    setiap observasi probe dilinearkan di sekitar estimasi sekarang, d(x) ~ d0 + s*(x - x0), lalu untuk tiap
    task   x = (sum s*(target - d0 + s*x0)/v + prior/pv) / (sum s^2/v + 1/pv)
    dengan v = varians galat pembulatan (probe + dasar) dan pv = varians prior. Task yang sinyalnya di bawah
    resolusi evaluator otomatis kembali ke prior. Diulang karena besaran agregat ikut berubah; langkah yang
    menaikkan total galat J dibatalkan setengahnya (pengaman agar tidak berosilasi/meledak)."""
    n = model.n
    L_prev, J_prev = None, math.inf
    for sw in range(sweeps):
        num = [0.0] * n
        den = [0.0] * n
        J = 0.0
        for b in bases:
            if b.f_obs is None or not b.obs:
                continue
            model.load(b.assign, b.key)
            ub = ulp(b.f_obs) ** 2
            for i, f in b.obs.items():
                if f is None:
                    continue
                target = f - b.f_obs
                x0 = model.L[i]
                h = max(0.03 * x0, 1.0)
                d0 = pred_delta(model, b, i, x0)
                d1 = pred_delta(model, b, i, x0 + h)
                s = (d1 - d0) / h
                v = (ub + ulp(f) ** 2) / 12.0
                J += (d0 - target) ** 2 / v
                num[i] += s * (target - d0 + s * x0) / v
                den[i] += s * s / v
        for i in range(n):
            J += ((model.L[i] - prior[i]) / (prior_sd * prior[i])) ** 2
        if J > J_prev * (1.0 + 1e-9):
            # langkah terakhir memperburuk: mundur setengah langkah
            for i in range(n):
                model.set_length(i, 0.5 * (model.L[i] + L_prev[i]))
            continue
        L_prev, J_prev = list(model.L), J
        if time.process_time() > t_stop:
            break
        change = 0.0
        for i in range(n):
            if den[i] == 0.0:
                continue
            pv = (prior_sd * prior[i]) ** 2
            x = (num[i] + prior[i] / pv) / (den[i] + 1.0 / pv)
            x0 = model.L[i]
            x = min(max(x, 0.5 * x0, 0.02 * prior[i]), 2.0 * x0, 50.0 * prior[i])
            change = max(change, abs(x - x0) / max(x0, 1.0))
            model.set_length(i, x)
        if change < 0.001:
            break
    for i in range(n):
        model.set_length(i, L_prev[i])
    return list(model.L)


def robust_invert(model, bases, prior, k_sigma=8.0):
    """invert() lalu buang observasi yang residualnya jauh di luar galat pembulatan (mis. VM timbangan
    ternyata tidak kritis), kemudian estimasi ulang."""
    L = invert(model, bases, prior)
    dropped = 0
    for b in bases:
        if b.f_obs is None or not b.obs:
            continue
        model.load(b.assign, b.key)
        ub = ulp(b.f_obs) ** 2
        for i in list(b.obs):
            f = b.obs[i]
            if f is None:
                continue
            res = pred_delta(model, b, i, model.L[i]) - (f - b.f_obs)
            if abs(res) > k_sigma * math.sqrt((ub + ulp(f) ** 2) / 12.0):
                del b.obs[i]
                dropped += 1
    if dropped:
        log(f"[invert] {dropped} observasi dibuang (outlier)")
        L = invert(model, bases, prior)
    return L


# ============================================================================ main
def solve(problem, evaluate, rng):
    P = problem
    n, m = P.n, P.m
    t0 = time.process_time()
    w0 = time.monotonic()
    t_end = t0 + CPU_FRAC * P.cpu_limit_s
    w_end = w0 + WALL_FRAC * P.time_limit_s

    def cpu_left():
        return max(0.0, min(t_end - time.process_time(), (w_end - time.monotonic()) / 1.5))

    key0 = list(P.deadline) if P.deadline is not None else [float(i) for i in range(n)]
    prior = prior_lengths(P.est_length)
    model = Model(P, prior)
    marks = sorted({math.ceil(c * P.budget) for c in (0.10, 0.25, 0.50)})

    best = {"f": math.inf, "sol": None}

    def ev(sols):
        sols = sols[:max(0, evaluate.remaining)]
        if not sols:
            raise BudgetExhausted()
        out = [r.fitness for r in evaluate(sols)]
        for s, f in zip(sols, out):
            if f is not None and f < best["f"]:
                best["f"], best["sol"] = f, s
        return out

    def optimise(L, secs, sla_mult=SLA_MULT):
        """SA di surrogate dengan durasi L, mulai dari EDD + list scheduling. Bobot SLA diperbesar
        (sla_mult) karena deadline juga dinilai di Compliance; eksperimen: Q tidak turun, K naik."""
        mdl = Model(P, L, sla_mult)
        mdl.load(mct(mdl, sorted(range(n), key=lambda i: key0[i])), key0)
        return anneal(mdl, rng, time.process_time() + secs, 10 ** 9, 0.003, 0.00003)

    # ---- fase 1: jadwal awal dari prior (0 FE), lalu 1 FE
    f_sur, sol0 = optimise(prior, 0.10 * cpu_left())
    log(f"[init] surrogate {f_sur:.4f} cpu {time.process_time() - t0:.1f}s")
    L = list(prior)
    try:
        ev([sol0])
        log(f"[init] real {best['f']:.4f}")

        # ---- fase 2: rancang jadwal dasar
        vm_speed = sorted(range(m), key=lambda j: (P.mips[j] * P.pes[j], P.mips[j], j))
        z = vm_speed[0]
        single = [j for j in vm_speed if P.pes[j] == 1 and j != z]
        dual = [j for j in vm_speed if P.pes[j] == 2 and j != z]
        p_of = {}
        for i in range(n):
            js = [j for j in single if j in model.eligset[i]] or [j for j in dual if j in model.eligset[i]]
            p_of[i] = js[0] if js else None
        groups1, groups2 = {}, {}
        for i in range(n):
            p = p_of[i]
            if p is not None:
                (groups1 if P.pes[p] == 1 else groups2).setdefault(p, []).append(i)
        log(f"[probe] 1-core {[(p, len(v)) for p, v in groups1.items()]} "
            f"2-core {[(p, len(v)) for p, v in groups2.items()]}")

        def twin(p, r):
            """VM ke-r yang sama tipenya dengan p (untuk putaran timbangan berikutnya)."""
            same = [j for j in vm_speed if j != z and P.pes[j] == P.pes[p] and P.mips[j] == P.mips[p]
                    and P.ram[j] == P.ram[p]]
            return same[r % len(same)] if same else p

        def plan(groups, known, start, r=0):
            bases = []
            for p0, tasks in groups.items():
                p = twin(p0, r)
                tasks = sorted(tasks, key=lambda i: -model.L[i])
                done = set()
                for rnd_ in range(1, 5):
                    avoid = set() if rnd_ == 1 else set(tasks) - done
                    b, ok = make_base(model, start[0], start[1], p, z, avoid=avoid, known=known)
                    todo = [i for i in tasks if i not in done and b.assign[i] != p]
                    if not todo:
                        break
                    b.probes = todo
                    bases.append(b)
                    done |= set(todo)
                    if not ok:
                        log(f"[probe] VM {p}: margin tidak tercapai")
                    if len(done) == len(tasks):
                        break
            return bases

        def run_probes(bases, all_bases):
            """Evaluasi jadwal dasar + probe (task besar dulu). Sebelum melewati checkpoint FE (10/25/50%),
            hasil sementara dioptimasi dan dievaluasi supaya Efficiency bagus."""
            nonlocal L
            fs = ev([(b.assign, b.key) for b in bases])
            for b, f in zip(bases, fs):
                b.f_obs = f
            queue = [(b, i) for b in bases for i in b.probes]
            queue.sort(key=lambda bi: -model.L[bi[1]])
            pos = 0
            while pos < len(queue):
                nxt = [mk for mk in marks if mk > evaluate.used + 1]
                limit = len(queue) - pos
                if nxt and nxt[0] - 2 - evaluate.used < limit and cpu_left() > 1.0:
                    limit = max(0, nxt[0] - 2 - evaluate.used)
                if limit == 0:
                    # checkpoint sudah dekat: optimasi singkat dengan info sementara, lalu evaluasi
                    L = invert(Model(P, L), all_bases, prior, sweeps=4)
                    f_s, s_ = optimise(L, 0.15 * cpu_left())
                    ev([s_])
                    log(f"[interim] FE {evaluate.used} best {best['f']:.4f} cpu {time.process_time() - t0:.1f}s")
                    continue
                chunk = queue[pos:pos + limit]
                outs = ev([probe_solution(b, i) for b, i in chunk])
                for (b, i), f in zip(chunk, outs):
                    b.obs[i] = f
                pos += len(chunk)

        c_probe, w_probe = time.process_time(), time.monotonic()
        # tahap A: grup VM 1-core paling lambat (pemberat belum ditimbang -> margin besar)
        slow_t = min((P.mips[p], P.ram[p]) for p in groups1) if groups1 else None
        gA = {p: v for p, v in groups1.items() if (P.mips[p], P.ram[p]) == slow_t}
        gB = {p: v for p, v in groups1.items() if p not in gA}
        gB.update(groups2)
        bases = plan(gA, None, sol0)
        run_probes(bases, bases)
        L = robust_invert(Model(P, L), bases, prior)
        # tahap B: grup lain (VM lebih cepat / 2-core) dengan pemberat yang sudah ditimbang
        if gB:
            model = Model(P, L)
            known = set(i for b in bases for i in b.obs)
            bB = plan(gB, known, sol0)
            run_probes(bB, bases + bB)
            bases = bases + bB
            L = robust_invert(Model(P, L), bases, prior)
        log(f"[probe] {sum(len(b.obs) for b in bases)} probe, FE {evaluate.used}, cpu {time.process_time() - t0:.1f}s")
        cpu_round = time.process_time() - c_probe   # biaya satu putaran timbangan (CPU & wall)
        wall_round = time.monotonic() - w_probe

        # ---- putaran timbangan tambahan: VM timbangan lain -> galat pembulatan independen. Hanya bila FE
        # cukup DAN sesudahnya SA final masih kebagian >= SA_SHARE dari jatah CPU (wall time juga dihitung,
        # karena di server evaluasi FE memakan wall time).
        for r in range(1, EXTRA_ROUNDS + 1):
            need = sum(len(b.obs) for b in bases) + 8
            sa_need = SA_SHARE * (t_end - t0)
            cpu_after = t_end - time.process_time() - 1.2 * cpu_round
            wall_after = (w_end - time.monotonic() - 1.2 * wall_round) / 1.5
            if evaluate.remaining < need + 50 or min(cpu_after, wall_after) < sa_need:
                log(f"[round {r}] dilewati (FE/waktu tidak cukup)")
                break
            model = Model(P, L)
            known = set(range(n))
            newb = plan(gA, known, sol0, r) + (plan(gB, known, sol0, r) if gB else [])
            run_probes(newb, bases + newb)
            bases = bases + newb
            L = robust_invert(Model(P, L), bases, prior)
            log(f"[round {r}] FE {evaluate.used}, cpu {time.process_time() - t0:.1f}s")

        # ---- fase 3: optimasi dengan durasi hasil timbangan
        f_sur, sol = optimise(L, 0.85 * cpu_left())
        fs = ev([sol])
        log(f"[final] surrogate {f_sur:.4f} real {fs[0]} FE {evaluate.used} cpu {time.process_time() - t0:.1f}s")
        if fs[0] is not None and fs[0] <= best["f"]:
            return sol
    except BudgetExhausted:
        pass
    return best["sol"]


if __name__ == "__main__":
    run(solve)
