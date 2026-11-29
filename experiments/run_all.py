"""Run every experiment of the paper and dump raw results to results/*.json.

Usage:  PYTHONPATH=. python3 experiments/run_all.py [section ...]
Sections: crypto consensus auth security sybil sweep ledger
Evaluation seeds are 0..9 (tuning used 100..103 only).
"""
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from trustledger.crypto import KeyPair, merkle_proof, merkle_root, merkle_verify
from trustledger.ledger import Ledger, Transaction, receipt_msg
from trustledger.consensus import NetParams, pbft_round, centralized_round
from trustledger.netsim import SimConfig, run

OUT = "results"
SEEDS = list(range(10))
os.makedirs(OUT, exist_ok=True)


def dump(name, obj):
    with open(f"{OUT}/{name}.json", "w") as fh:
        json.dump(obj, fh, indent=1)
    print(f"[saved] {OUT}/{name}.json")


def timeit(fn, reps):
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps * 1e3  # ms


# ------------------------------------------------------------------ E1 crypto
def exp_crypto():
    kp = KeyPair()
    msg = b"x" * 256
    sig = kp.sign(msg)
    from trustledger.crypto import verify
    res = {"sign_ms": timeit(lambda: kp.sign(msg), 2000),
           "verify_ms": timeit(lambda: verify(kp.public_hex, msg, sig), 2000)}
    vals = [KeyPair() for _ in range(7)]
    devs = [KeyPair() for _ in range(64)]
    L = Ledger([v.public_hex for v in vals])
    regs = []
    for i, d in enumerate(devs):
        t = Transaction.make("REGISTER", {"device_id": f"d{i}", "device_pub": d.public_hex, "hw": "a"}, vals[0])
        for v in vals[:3]:
            t.endorse(v)
        regs.append(t)
    b = L.build_block(regs, vals[0]); Ledger.certify(b, vals[:5]); L.append(b)
    rows = []
    for ntx in [1, 10, 50, 100, 250, 500, 1000]:
        txs = []
        for k in range(ntx):
            r, t = k % 64, (k + 1) % 64
            sg = devs[t].sign(receipt_msg(f"d{r}", f"d{t}", 1, 10)).hex()
            txs.append(Transaction.make("REPORT", {"reporter": f"d{r}", "epoch": 1, "obs": {str(t): [9, 1]},
                                                    "rcpt": {str(t): [10, sg]}}, devs[r], ts=float(k)))
        t0 = time.perf_counter()
        blk = L.build_block(txs, vals[1]); Ledger.certify(blk, vals[:5])
        t_build = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter(); L.validate_block(blk); t_val = (time.perf_counter() - t0) * 1e3
        leaves = [x.leaf() for x in txs]
        pr = merkle_proof(leaves, 0)
        assert merkle_verify(leaves[0], pr, merkle_root(leaves))
        rows.append({"ntx": ntx, "build_ms": t_build, "validate_ms": t_val,
                     "block_bytes": blk.size_bytes(), "tx_bytes": blk.size_bytes() / ntx,
                     "merkle_proof_bytes": 33 * len(pr)})
    res["blocks"] = rows
    # authentication against local replica
    ch = os.urandom(32)
    resp = devs[5].sign(ch)
    res["auth_local_ms"] = timeit(lambda: L.authenticate("d5", ch, resp), 2000)
    # real proof-of-work hashing rate on this CPU (baseline)
    import hashlib
    t0 = time.perf_counter(); n = 0
    hdr = b"h" * 80
    while time.perf_counter() - t0 < 1.0:
        hashlib.sha256(hdr + n.to_bytes(8, "little")).digest(); n += 1
    res["pow_hashrate_hs"] = n / (time.perf_counter() - t0)
    # actually mine a few 16-bit blocks
    times = []
    for k in range(5):
        t0 = time.perf_counter(); nonce = 0
        while True:
            h = hashlib.sha256(hdr + bytes([k]) + nonce.to_bytes(8, "little")).digest()
            if h[0] == 0 and h[1] == 0:
                break
            nonce += 1
        times.append((time.perf_counter() - t0) * 1e3)
    res["pow16_mine_ms"] = times
    dump("crypto", res)
    return res


# --------------------------------------------------------------- E2 consensus
def exp_consensus():
    c = json.load(open(f"{OUT}/crypto.json"))
    p = NetParams(sign_ms=c["sign_ms"], verify_ms=c["verify_ms"])
    tx_bytes = int(np.median([r["tx_bytes"] for r in c["blocks"]]))
    out = {"tx_bytes": tx_bytes, "scale": [], "blocksize": [], "byz": [], "central": []}
    R = 200
    for n in [4, 7, 10, 13, 16, 22, 31, 43]:
        rng = np.random.default_rng(n)
        rr = [pbft_round(n, 100, tx_bytes, p, rng) for _ in range(R)]
        lat = [r.latency_ms for r in rr]
        out["scale"].append({"n": n, "lat_mean": float(np.mean(lat)), "lat_p95": float(np.percentile(lat, 95)),
                             "msgs": float(np.mean([r.messages for r in rr])),
                             "tps": 100 / (np.mean(lat) / 1e3)})
    for ntx in [10, 50, 100, 250, 500, 1000]:
        rng = np.random.default_rng(ntx)
        lat = [pbft_round(7, ntx, tx_bytes, p, rng).latency_ms for _ in range(R)]
        cl = [centralized_round(ntx, tx_bytes, p, rng) for _ in range(R)]
        out["blocksize"].append({"ntx": ntx, "lat_mean": float(np.mean(lat)), "lat_p95": float(np.percentile(lat, 95)),
                                 "tps": ntx / (np.mean(lat) / 1e3), "central_lat": float(np.mean(cl))})
    n = 7
    cases = {"honest": {}, "f silent backups": {5: "silent", 6: "silent"},
             "silent leader": {0: "silent"}, "equivocating leader": {0: "equivocate"},
             "f+1 silent (beyond bound)": {4: "silent", 5: "silent", 6: "silent"}}
    for name, byz in cases.items():
        rng = np.random.default_rng(7)
        rr = [pbft_round(n, 100, tx_bytes, p, rng, byz) for _ in range(R)]
        okr = [r for r in rr if r.committed]
        out["byz"].append({"case": name, "commit_rate": len(okr) / R,
                           "lat_mean": float(np.mean([r.latency_ms for r in okr])) if okr else None,
                           "view_changes": float(np.mean([r.view_changes for r in rr]))})
    # PoW reference: expected finality = k * 2^d / hashrate (k confirmations)
    H = c["pow_hashrate_hs"]
    out["pow"] = [{"bits": d, "k": k, "finality_ms": k * (2 ** d) / H * 1e3} for d in (16, 20, 24) for k in (1, 6)]
    dump("consensus", out)


# -------------------------------------------------------------------- E3 auth
def exp_auth():
    c = json.load(open(f"{OUT}/crypto.json"))
    rng = np.random.default_rng(3)
    timeout, retries, N = 500.0, 3, 20000
    rows = []
    for rho in [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95]:
        # centralised CA/OCSP over WAN, the CA is the DoS target
        lat_c, ok_c = [], 0
        for _ in range(N):
            t = 0.0
            for a in range(retries):
                if rng.random() >= rho:
                    t += 2 * rng.lognormal(math.log(40), 0.4) + c["verify_ms"]
                    ok_c += 1; lat_c.append(t); break
                t += timeout
        # TrustLedger: device -> its edge gateway (local replica). The attacker can
        # flood up to f=2 of 7 validators with the same intensity; a device whose
        # gateway is flooded fails over to another replica.
        lat_t, ok_t = [], 0
        for _ in range(N):
            t, served = 0.0, False
            for a in range(retries):
                attacked = rng.random() < 2 / 7
                if (not attacked) or rng.random() >= rho:
                    t += 2 * rng.lognormal(math.log(8), 0.35) + c["auth_local_ms"]
                    served = True; break
                t += timeout
            if served:
                ok_t += 1; lat_t.append(t)
        rows.append({"rho": rho, "central_success": ok_c / N, "central_lat_mean": float(np.mean(lat_c)) if lat_c else None,
                     "central_lat_p95": float(np.percentile(lat_c, 95)) if lat_c else None,
                     "tl_success": ok_t / N, "tl_lat_mean": float(np.mean(lat_t)),
                     "tl_lat_p95": float(np.percentile(lat_t, 95))})
    dump("auth", rows)


# ----------------------------------------------------------- E4 security runs
SCHEMES = ["none", "local", "avg", "cbr_offchain", "trustledger"]
ABLATION = ["tl_nocred", "tl_noforget"]
SCEN = {"greyhole": dict(), "onoff": dict(on_off=True),
        "smartliar": dict(liar_frac=0.5, frac_malicious=0.3), "sybil": dict(n_sybil=40)}


def _job(args):
    scen, sch, seed, kw = args
    r = run(SimConfig(seed=seed, **kw), sch)
    return scen, sch, seed, {"pdr": r.pdr, "tpr": r.tpr, "tpr_exposed": r.tpr_exposed, "fpr": r.fpr,
                             "rejected": r.rejected_tx}


def _pool_run(jobs):
    with Pool(2) as pl:
        return pl.map(_job, jobs, chunksize=2)


def exp_security():
    jobs = [(sc, sch, s, kw) for sc, kw in SCEN.items() for sch in SCHEMES + ABLATION for s in SEEDS]
    out = {}
    for sc, sch, s, r in _pool_run(jobs):
        out.setdefault(sc, {}).setdefault(sch, []).append(r)
    dump("security", out)


def exp_sweep():
    out = {"frac": {}, "sybil": {}}
    jobs = []
    for fm in [0.1, 0.2, 0.3, 0.4]:
        for sch in SCHEMES:
            for s in SEEDS:
                jobs.append((f"frac:{fm}", sch, s, dict(frac_malicious=fm)))
    for ns in [0, 10, 25, 50, 100]:
        for sch in ["avg", "cbr_offchain", "trustledger"]:
            for s in SEEDS:
                jobs.append((f"sybil:{ns}", sch, s, dict(n_sybil=ns)))
    for key, sch, s, r in _pool_run(jobs):
        kind, val = key.split(":")
        d = out[kind].setdefault(val, {}).setdefault(sch, [])
        d.append({k: float(np.mean(r[k][-10:])) for k in ("pdr", "tpr", "tpr_exposed", "fpr")})
    dump("sweep", out)


# --------------------------------------------- E6 full on-chain end-to-end run
def exp_ledger():
    out = []
    for sc in ["greyhole", "sybil"]:
        kw = SCEN[sc]
        for seed in [0, 1]:
            cfg = SimConfig(seed=seed, **kw)
            t0 = time.perf_counter()
            a = run(cfg, "trustledger", ledger_mode=True)
            wall = time.perf_counter() - t0
            b = run(cfg, "trustledger", ledger_mode=False)
            out.append({"scenario": sc, "seed": seed, "wall_s": wall, "blocks": a.ledger_blocks,
                        "ledger_MB": a.ledger_bytes / 1e6, "accepted_tx": a.accepted_tx,
                        "rejected_tx": a.rejected_tx,
                        "identical_to_fastpath": bool(np.allclose(a.pdr, b.pdr) and np.allclose(a.fpr, b.fpr)
                                                      and np.allclose(a.tpr, b.tpr)),
                        "pdr_last10": float(np.mean(a.pdr[-10:]))})
            print(out[-1])
    dump("ledger_e2e", out)


if __name__ == "__main__":
    secs = sys.argv[1:] or ["crypto", "consensus", "auth", "security", "sweep", "ledger"]
    for s in secs:
        t = time.time()
        globals()[f"exp_{s}"]()
        print(f"== {s} done in {time.time() - t:.1f}s")
