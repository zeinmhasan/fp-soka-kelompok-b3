"""Eksperimen: berapa nilai informasi durasi aktual? SA di surrogate dengan (a) estimasi mentah,
(b) estimasi x koreksi rata-rata, (c) durasi aktual. Semua dinilai oracle aktual (tanpa FE)."""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

KIT = Path(__file__).resolve().parents[1] / "soka-kit" / "soka-kit"
sys.path.insert(0, str(KIT))
from soka.instance import Instance  # noqa: E402
from soka.oracle import Oracle  # noqa: E402
from soka.scoring import quality, compliance, violation_measure  # noqa: E402

from soka_sdk import Problem  # noqa: E402
from core import Model, anneal, mct  # noqa: E402


def load(iid):
    pub = KIT / "instances" / f"{iid}.json"
    d = json.loads(pub.read_text())
    inst = Instance.load(pub)
    P = Problem({"instance": d, "budget": d["limits"]["budget_fe"], "time_limit_s": d["limits"]["wall_time_limit_s"],
                 "cpu_limit_s": d["limits"]["cpu_time_limit_s"], "seed": 1})
    return P, inst, d


def run(P, L, secs, seed=1):
    rng = random.Random(seed)
    mdl = Model(P, L)
    key = list(P.deadline)
    a0 = mct(mdl, sorted(range(P.n), key=lambda i: key[i]))
    mdl.load(a0, key)
    f, (a, k) = anneal(mdl, rng, time.process_time() + secs, 10**9, 0.003, 0.00003)
    return a, k


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 5
    for iid in sys.argv[2].split(",") if len(sys.argv) > 2 else ["P-G-T", "P-G-N", "P-R-T", "P-R-N", "P-S-T", "P-S-N"]:
        P, inst, d = load(iid)
        orc = Oracle(inst, use_true=True)
        est = np.array(P.est_length, float)
        true = inst.length.astype(float)
        out = []
        for name, L in [("est", est), ("true", true)]:
            a, k = run(P, L.tolist(), secs)
            r = orc.evaluate(a, k, detail=False)
            q = quality(r.fitness, d["anchors"])
            kk = compliance(violation_measure(r.metrics, 3.0), d["compliance_refs"])
            out.append(f"{name}: F={r.fitness:.4f} Q={q:.1f} K={kk:.1f} late={r.metrics.get('sla_violations')}")
        print(iid, " | ".join(out), " anchors GA %.4f BKS %.4f" % (d["anchors"]["A2"], d["anchors"]["A3"]), flush=True)
