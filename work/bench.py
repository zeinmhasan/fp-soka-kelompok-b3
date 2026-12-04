"""Benchmark lokal: jalankan solver di semua public instance x beberapa seed, hitung Q/S/E/K seperti server.

    python bench.py solver.py [--inst P-G-T,P-S-T] [--seeds 1,2,3] [--jobs 6] [--time-scale 1.0]

Local judge bawaan (judge.py) memakai modul `resource` (khusus Linux), jadi di Windows kita panggil
harness.run_solver langsung tanpa preexec_fn. CPU limit tidak dipaksa oleh OS di sini: solver wajib
membatasi dirinya sendiri lewat time.process_time() / problem.cpu_limit_s.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

KIT = Path(__file__).resolve().parents[1] / "soka-kit" / "soka-kit"
sys.path.insert(0, str(KIT))

from soka.harness import run_solver  # noqa: E402
from soka.instance import Instance  # noqa: E402
from soka.scoring import compliance, efficiency, quality, stability, violation_measure  # noqa: E402

ALL = ["P-G-T", "P-G-N", "P-R-T", "P-R-N", "P-S-T", "P-S-N"]


def run_one(solver: Path, iid: str, seed: int, time_scale: float) -> dict:
    pub = KIT / "instances" / f"{iid}.json"
    if not pub.exists():
        pub = Path(__file__).with_name("synth") / f"{iid}.json"
    inst = Instance.load(pub)
    # time_scale < 1 meniru server yang lebih lambat: jatah CPU & wall diperkecil
    inst.limits = dict(inst.limits)
    inst.limits["cpu_time_limit_s"] = inst.limits.get("cpu_time_limit_s", 30) * time_scale
    with tempfile.TemporaryDirectory() as td:
        wd = Path(td)
        shutil.copy(solver, wd / solver.name)
        shutil.copy(Path(__file__).with_name("soka_sdk.py"), wd / "soka_sdk.py")
        wall = inst.limits.get("wall_time_limit_s", 60) * time_scale
        t0 = time.time()
        res = run_solver([sys.executable, "-u", solver.name], inst, seed, cwd=wd, time_limit_s=wall)
    d = json.loads(pub.read_text())
    lam = inst.weights.get("lambda", 3.0)
    meas = violation_measure(res.metrics, lam) if res.feasible else None
    return {
        "inst": iid, "seed": seed, "status": res.status, "fe": res.fe_used, "budget": inst.limits["budget_fe"],
        "wall": round(time.time() - t0, 1), "fitness": res.fitness, "metrics": res.metrics,
        "checkpoints": res.checkpoints, "measure": meas, "anchors": d.get("anchors"), "refs": d.get("compliance_refs"),
        "final_source": res.final_source, "stderr": res.stderr_tail[-1500:], "message": res.message,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("solver")
    ap.add_argument("--inst", default=",".join(ALL))
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--out", default=None, help="simpan hasil mentah (JSON)")
    ap.add_argument("--show-stderr", action="store_true")
    a = ap.parse_args()
    solver = Path(a.solver).resolve()
    insts = [s.strip() for s in a.inst.split(",") if s.strip()]
    seeds = [int(s) for s in a.seeds.split(",")]
    jobs = [(i, s) for i in insts for s in seeds]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        results = list(ex.map(run_one, [solver] * len(jobs), [j[0] for j in jobs], [j[1] for j in jobs],
                              [a.time_scale] * len(jobs)))

    print(f"\n{'inst':6} {'seed':>4} {'status':6} {'FE':>12} {'wall':>6} {'fitness':>8} {'Q':>6} {'K':>6} "
          f"{'late':>5} {'cp10/25/50':>26}")
    tot = {"Q": [], "S": [], "E": [], "K": []}
    for iid in insts:
        rs = [r for r in results if r["inst"] == iid]
        if rs[0]["anchors"] is None:
            for r in rs:
                print(f"{iid:6} {r['seed']:>4} {r['status']:6} {r['fe']:>6}/{r['budget']:<5} {r['wall']:>6} "
                      f"{r['fitness']:>8.4f}  late {r['metrics'].get('sla_violations', -1)}")
                if a.show_stderr or r["status"] != "OK":
                    print("   ", r["message"], "\n   ", r["stderr"].replace("\n", "\n    "))
            continue
        for r in rs:
            q = quality(r["fitness"], r["anchors"])
            k = compliance(r["measure"], r["refs"])
            cp = r["checkpoints"]
            cps = "/".join(f"{cp.get(x, math.inf):.4f}" for x in ("10%", "25%", "50%"))
            print(f"{iid:6} {r['seed']:>4} {r['status']:6} {r['fe']:>6}/{r['budget']:<5} {r['wall']:>6} "
                  f"{r['fitness']:>8.4f} {q:>6.1f} {k:>6.1f} {r['metrics'].get('sla_violations', -1):>5} {cps:>26}")
            if a.show_stderr or r["status"] != "OK":
                print("   ", r["message"], "\n   ", r["stderr"].replace("\n", "\n    "))
        fits = [r["fitness"] for r in rs]
        A = rs[0]["anchors"]
        Q = quality(median(fits), A)
        S = stability(fits)
        E = efficiency([r["checkpoints"] for r in rs], A)
        K = sum(compliance(r["measure"], r["refs"]) for r in rs) / len(rs)
        tot["Q"].append(Q), tot["S"].append(S), tot["E"].append(E), tot["K"].append(K)
        total = 0.6 * Q + 0.1 * S + 0.15 * E + 0.15 * K
        print(f"  -> {iid}: median {median(fits):.4f}  Q {Q:.1f}  S {S:.1f}  E {E:.1f}  K {K:.1f}  = {total:.1f}")
    if not tot["Q"]:
        return
    avg = {c: sum(v) / len(v) for c, v in tot.items()}
    nilai = 0.6 * avg["Q"] + 0.1 * avg["S"] + 0.15 * avg["E"] + 0.15 * avg["K"]
    print(f"\nRATA-RATA  Q {avg['Q']:.1f}  S {avg['S']:.1f}  E {avg['E']:.1f}  K {avg['K']:.1f}  ->  nilai ~ {nilai:.1f}")
    if a.out:
        Path(a.out).write_text(json.dumps(results, default=str))


if __name__ == "__main__":
    main()
