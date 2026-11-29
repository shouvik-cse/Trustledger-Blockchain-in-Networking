"""Hyper-parameter selection for CBR on held-out TUNING seeds (100-103)."""
import itertools, json, numpy as np
from trustledger.netsim import SimConfig, run
import trustledger.netsim as NS
from trustledger import trust as T

scen = {"greyhole": dict(), "onoff": dict(on_off=True), "smartliar": dict(liar_frac=0.5, frac_malicious=0.3)}
grid = dict(lam=[0.85, 0.9, 0.95], rho=[1.0, 1.5, 2.0], cred_power=[1.0, 2.0], tau=[0.35, 0.4])
rows = []
orig = T.CBR.__init__
for combo in itertools.product(*grid.values()):
    kw = dict(zip(grid.keys(), combo))
    def init(self, n, _kw=kw, **k):
        k2 = dict(k); k2.update(_kw); orig(self, n, **k2)
    T.CBR.__init__ = init
    score, det = 0, {}
    for name, sk in scen.items():
        rs = [run(SimConfig(seed=s, epochs=30, **sk), "trustledger") for s in range(100, 104)]
        tp = np.mean([np.mean(r.tpr_exposed[-10:]) for r in rs]); fp = np.mean([np.mean(r.fpr[-10:]) for r in rs])
        det[name] = (round(tp, 3), round(fp, 4)); score += tp - 5 * fp
    rows.append((score / 3, kw, det))
T.CBR.__init__ = orig
rows.sort(key=lambda r: -r[0])
for r in rows[:8]:
    print(round(r[0], 3), r[1], r[2])
json.dump([{"score": r[0], "params": r[1], "detail": r[2]} for r in rows], open("results/tuning.json", "w"), indent=1)
