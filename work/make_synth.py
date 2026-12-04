"""Instance sintetis n=1000, m=64 (hanya untuk uji waktu; tanpa anchor). Task diambil dari public instance."""
import json, sys, numpy as np
from pathlib import Path
KIT = Path(__file__).resolve().parents[1] / "soka-kit" / "soka-kit"
sys.path.insert(0, str(KIT))
from soka.instance import Instance, make_limits
from soka.vmconfig import make_vms
fam, tier = sys.argv[1], sys.argv[2]   # fam: G/R/S
srcs = {"G": ["P-G-N", "P-G-T"], "R": ["P-R-N", "P-R-T"], "S": ["P-S-N", "P-S-T"]}[fam]
est, L, ram = [], [], []
rs = np.random.default_rng(7)
for s in srcs:
    i = Instance.load(KIT / "instances" / f"{s}.json")
    est += list(i.est_length); L += list(i.length); ram += list(i.ram_req)
idx = rs.choice(len(est), 1000, replace=len(est) < 1000)
inst = Instance(id=f"X-{fam}-{tier}", family=fam, vms=make_vms(64), est_length=np.array(est)[idx],
                ram_req=np.array(ram)[idx], length=np.array(L)[idx])
inst.compute_bounds()
mips = np.mean([v["mips"] for v in inst.vms])
inst.deadline = inst.est_length / mips + rs.uniform(0.15, 1.0, 1000) * inst.bounds["makespan_norm"]
inst.limits = make_limits(1000, tier)
inst.save(Path(__file__).parent / "synth")
print(inst.limits)
