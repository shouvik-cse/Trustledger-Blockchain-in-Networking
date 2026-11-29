"""Packet-level multi-hop network simulation with insider attackers.

Topology: random geometric graph (IoT / mesh / SDN-IoT data plane).
Attackers (registered insiders):
  * grey-hole forwarding: drop transit packets with prob p_drop
  * on-off: behave honestly on alternate periods
  * bad-mouthing collusion: report honest neighbours as failing, colluders as good
  * Sybil: S fabricated identities flood bad-mouthing reports
Forwarding is hop-by-hop along shortest paths that avoid distrusted nodes;
every forwarder runs a watchdog on its next hop (with observation noise).
In TrustLedger mode every epoch's reports are signed, packed into a block,
certified by 2f+1 validators and validated by the ledger before use.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

import networkx as nx
import numpy as np

from .crypto import KeyPair, canonical
from .ledger import Ledger, Transaction, ValidationError, receipt_msg
from . import trust as T


@dataclass
class SimConfig:
    n: int = 150
    radius: float = 0.16
    frac_malicious: float = 0.2
    p_drop: float = 0.8
    on_off: bool = False
    on_off_period: int = 5
    liar_frac: float = 0.0        # share of insiders that forward honestly but bad-mouth
    badmouth: bool = True
    n_sybil: int = 0
    flows: int = 40
    pkts_per_flow: int = 10
    epochs: int = 40
    obs_noise: float = 0.05
    n_validators: int = 7
    seed: int = 0


@dataclass
class SimResult:
    pdr: List[float] = field(default_factory=list)
    tpr: List[float] = field(default_factory=list)
    tpr_exposed: List[float] = field(default_factory=list)
    fpr: List[float] = field(default_factory=list)
    ledger_blocks: int = 0
    ledger_bytes: int = 0
    rejected_tx: int = 0
    accepted_tx: int = 0


def build_topology(cfg: SimConfig, rng) -> nx.Graph:
    for k in range(200):
        G = nx.random_geometric_graph(cfg.n, cfg.radius, seed=int(rng.integers(1 << 30)))
        if nx.is_connected(G):
            return G
    raise RuntimeError("could not build connected topology; increase radius")


class LedgerBackend:
    """Commits all epoch reports to a real permissioned ledger."""

    def __init__(self, n_dev: int, n_val: int, sybil_ids: List[int], compromised_validator=True):
        self.vals = [KeyPair() for _ in range(n_val)]
        self.ledger = Ledger([v.public_hex for v in self.vals])
        self.dev_keys: Dict[int, KeyPair] = {}
        f = self.ledger.f
        txs = []
        for i in range(n_dev):
            kp = KeyPair()
            self.dev_keys[i] = kp
            tx = Transaction.make("REGISTER", {"device_id": f"d{i}", "device_pub": kp.public_hex,
                                               "hw": f"attest-{i}"}, self.vals[i % n_val], ts=0.0)
            for v in self.vals[: f + 1]:
                tx.endorse(v)
            txs.append(tx)
        self._commit(txs, 0.0)
        self.rejected = 0
        # Sybil identities: the attacker controls ONE validator and tries to register them
        for s in sybil_ids:
            kp = KeyPair()
            self.dev_keys[s] = kp
            tx = Transaction.make("REGISTER", {"device_id": f"d{s}", "device_pub": kp.public_hex,
                                               "hw": "forged"}, self.vals[-1], ts=0.0)
            tx.endorse(self.vals[-1])
            try:
                self.ledger.validate_tx(tx)
                self._commit([tx], 0.0)
            except ValidationError:
                self.rejected += 1

    def _commit(self, txs, ts):
        b = self.ledger.build_block(txs, self.vals[len(self.ledger.chain) % len(self.vals)], ts=ts)
        Ledger.certify(b, self.vals[: 2 * self.ledger.f + 1])
        self.ledger.append(b)

    def _report_tx(self, r, epoch, obs, handoffs):
        kp = self.dev_keys[r]
        rc = {}
        for t in obs:
            cnt = int(handoffs.get(r, {}).get(t, 0))
            tkp = self.dev_keys.get(t)
            if tkp is None:
                continue
            rc[str(t)] = [cnt, tkp.sign(receipt_msg(f"d{r}", f"d{t}", epoch, cnt)).hex()]
        payload = {"reporter": f"d{r}", "epoch": epoch,
                   "obs": {str(t): [round(a, 3), round(b, 3)] for t, (a, b) in obs.items()},
                   "rcpt": rc}
        return Transaction.make("REPORT", payload, kp, ts=float(epoch))

    def submit_epoch(self, epoch, attempts, handoffs):
        """attempts: {reporter: [obs_try1, obs_try2, ...]} -- first valid one is kept."""
        ok = []
        for r, tries in attempts.items():
            if r not in self.dev_keys:
                self.rejected += 1
                continue
            for obs in tries:
                tx = self._report_tx(r, epoch, obs, handoffs)
                try:
                    self.ledger.validate_tx(tx)
                    ok.append(tx)
                    break
                except ValidationError:
                    self.rejected += 1
        start = len(self.ledger.reports)
        self._commit(ok, float(epoch))
        out = []
        for rid, ep, obs in self.ledger.reports[start:]:
            out.append((int(rid[1:]), {int(t): (v[0], v[1]) for t, v in obs.items()}))
        return out, len(ok)


def run(cfg: SimConfig, scheme: str, ledger_mode: bool = False) -> SimResult:
    rng = np.random.default_rng(cfg.seed)
    G = build_topology(cfg, rng)
    n = cfg.n
    nodes = list(G.nodes)
    n_mal = int(round(cfg.frac_malicious * n))
    mal = set(rng.choice(nodes, n_mal, replace=False).tolist()) if n_mal else set()
    honest = set(nodes) - mal
    mal_sorted = sorted(mal)
    liars = set(mal_sorted[: int(round(cfg.liar_frac * len(mal_sorted)))])
    droppers = mal - liars
    sybils = list(range(n, n + cfg.n_sybil))
    N = n + cfg.n_sybil
    nbrs = {u: list(G.neighbors(u)) for u in nodes}

    eng = {
        "none": lambda: T.NoDefense(N),
        "avg": lambda: T.AvgReputation(N),
        "local": lambda: T.LocalTrust(N),
        "cbr_offchain": lambda: T.CBR(N),
        "trustledger": lambda: T.CBR(N),
        "tl_nocred": lambda: T.CBR(N, use_credibility=False),
        "tl_noforget": lambda: T.CBR(N, use_forgetting=False),
    }[scheme]()
    receipts = scheme.startswith("t")          # TrustLedger variants: on-chain receipts + admission
    backend = LedgerBackend(n, cfg.n_validators, sybils) if (ledger_mode and receipts) else None
    res = SimResult()
    honest_list = sorted(honest)
    exposed: Set[int] = set()

    for ep in range(cfg.epochs):
        active = (not cfg.on_off) or ((ep // cfg.on_off_period) % 2 == 0)
        obs: Dict[int, Dict[int, List[float]]] = {u: {} for u in nodes}
        handoffs: Dict[int, Dict[int, int]] = {u: {} for u in nodes}
        iso = eng.isolated
        sent = delivered = 0
        dist_cache: Dict[int, Dict[int, int]] = {}
        for _ in range(cfg.flows):
            s, d = rng.choice(honest_list, 2, replace=False)
            s, d = int(s), int(d)
            if d not in dist_cache:
                H = G.subgraph([v for v in nodes if v not in iso or v == d]) if iso else G
                dist_cache[d] = nx.single_source_shortest_path_length(H, d)
            dist = dist_cache[d]
            for _p in range(cfg.pkts_per_flow):
                sent += 1
                u = s
                if u not in dist:
                    continue
                for _hop in range(4 * n):
                    if u == d:
                        delivered += 1
                        break
                    cand = [v for v in nbrs[u] if dist.get(v, 1 << 30) == dist[u] - 1
                            and not eng.distrusts(u, v)]
                    if not cand:
                        break                          # route failure
                    v = cand[int(rng.integers(len(cand)))]
                    dropped = (v in droppers and active and v != d and rng.random() < cfg.p_drop)
                    ok_obs = (not dropped) if rng.random() >= cfg.obs_noise else dropped
                    handoffs[u][v] = handoffs[u].get(v, 0) + 1
                    rec = obs[u].setdefault(v, [0.0, 0.0])
                    rec[0 if ok_obs else 1] += 1
                    if dropped:
                        break
                    u = v
        res.pdr.append(delivered / max(sent, 1))

        # ---- build reports (malicious nodes lie)
        attempts: Dict[int, List[T.Obs]] = {}
        for u in nodes:
            honest_obs = {v: (a, b) for v, (a, b) in obs[u].items()}
            if u in mal and cfg.badmouth:
                fabricated = {v: ((5.0, 0.0) if v in mal else (0.0, 5.0)) for v in nbrs[u]}
                bounded = {v: ((c, 0.0) if v in mal else (0.0, float(c)))
                           for v, c in handoffs[u].items()}
                tries = [fabricated, bounded]
            else:
                tries = [honest_obs]
            tries = [t for t in tries if t]
            if tries:
                attempts[u] = tries
        for sid in sybils:   # Sybils bad-mouth random honest nodes
            tg = rng.choice(honest_list, 8, replace=False)
            attempts[sid] = [{int(t): (0.0, 5.0) for t in tg}]

        if backend is not None:
            rep_list, acc = backend.submit_epoch(ep, attempts, handoffs)
            res.accepted_tx += acc
        elif receipts:
            # fast path, identical acceptance rule to Ledger.validate_tx
            rep_list = []
            for r, tries in attempts.items():
                if r >= n:
                    res.rejected_tx += 1
                    continue
                for o in tries:
                    if all(a + b <= handoffs[r].get(t, 0) + 1e-9 for t, (a, b) in o.items()):
                        rep_list.append((r, o))
                        break
                    res.rejected_tx += 1
        else:
            rep_list = [(r, tries[0]) for r, tries in attempts.items()]
        eng.update(rep_list)

        if scheme == "local":
            det = eng.detected(nbrs, honest)
        else:
            det = set(i for i in eng.isolated if i < n)
        res.tpr.append(len(det & droppers) / max(len(droppers), 1))
        exposed_now = {v for u in nodes for v in handoffs[u] if v in droppers}
        exposed |= exposed_now
        res.tpr_exposed.append(len(det & exposed) / max(len(exposed), 1))
        res.fpr.append(len(det & honest) / max(len(honest), 1))

    if backend is not None:
        res.ledger_blocks = len(backend.ledger.chain)
        res.ledger_bytes = sum(b.size_bytes() for b in backend.ledger.chain)
        res.rejected_tx = backend.rejected
        ok, _ = backend.ledger.verify_chain()
        assert ok, "ledger audit failed"
    return res
