"""Discrete-event simulation of PBFT agreement among validator nodes
(SDN controllers / edge gateways), with Byzantine behaviours and view change.

Every replica has a single CPU: incoming messages are queued and each costs one
ECDSA verification (cost measured on the host); outgoing messages cost one
signature. Network one-way delay is log-normal; block transfer adds size/bw.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class NetParams:
    delay_median_ms: float = 8.0      # edge/metro one-way latency
    delay_sigma: float = 0.35         # log-normal shape
    bandwidth_mbps: float = 100.0
    sign_ms: float = 0.05             # replaced by measured value
    verify_ms: float = 0.10           # replaced by measured value
    msg_bytes: int = 180              # signed PBFT control message
    view_change_timeout_ms: float = 250.0


@dataclass
class RoundResult:
    latency_ms: float
    messages: int
    committed: bool
    view_changes: int


def _delay(rng, p: NetParams, nbytes: int) -> float:
    d = rng.lognormal(math.log(p.delay_median_ms), p.delay_sigma)
    return d + nbytes * 8 / (p.bandwidth_mbps * 1e3)  # ms


def pbft_round(n: int, n_tx: int, tx_bytes: int, p: NetParams, rng,
               byzantine: Optional[Dict[int, str]] = None, leader: int = 0,
               _vc: int = 0, _t0: float = 0.0, _msgs: int = 0) -> RoundResult:
    """Simulate one PBFT instance for a block of n_tx transactions.

    byzantine: {node: 'silent' | 'equivocate'}; silent nodes never send,
    an equivocating leader sends two conflicting proposals to two halves.
    Returns latency until 2f+1 *honest* replicas have committed.
    """
    byz = byzantine or {}
    f = (n - 1) // 3
    q = 2 * f + 1
    block_bytes = n_tx * tx_bytes + 200
    block_verify = n_tx * p.verify_ms + p.verify_ms     # tx sigs + leader sig
    cpu_free = [_t0] * n
    ev: List = []
    seq = 0
    msgs = _msgs

    def send(t, src, dst, kind, digest, nbytes):
        nonlocal seq, msgs
        msgs += 1
        seq += 1
        heapq.heappush(ev, (t + _delay(rng, p, nbytes), seq, dst, kind, src, digest))

    # leader proposal
    lb = byz.get(leader)
    t = _t0 + p.sign_ms
    if lb != "silent":
        for j in range(n):
            if j == leader:
                continue
            digest = "A" if (lb != "equivocate" or j % 2 == 0) else "B"
            send(t, leader, j, "PP", digest, block_bytes)

    accepted = {}                     # node -> digest accepted in pre-prepare
    prep: Dict[int, Dict[str, set]] = {i: {} for i in range(n)}
    comm: Dict[int, Dict[str, set]] = {i: {} for i in range(n)}
    prepared, committed = set(), {}
    if lb != "silent":
        accepted[leader] = "A"

    def broadcast(t, src, kind, digest):
        for j in range(n):
            if j != src:
                send(t, src, j, kind, digest, p.msg_bytes)

    # leader also sends prepare in this simplified variant (as a replica)
    if lb is None:
        broadcast(t, leader, "P", "A")
        prep[leader].setdefault("A", set()).add(leader)

    while ev:
        t, _, node, kind, src, dg = heapq.heappop(ev)
        if node in byz:
            continue                                   # Byzantine nodes don't help
        cost = block_verify if kind == "PP" else p.verify_ms
        start = max(t, cpu_free[node])
        done = start + cost
        cpu_free[node] = done
        if kind == "PP":
            if node in accepted:
                continue
            accepted[node] = dg
            prep[node].setdefault(dg, set()).add(node)
            cpu_free[node] += p.sign_ms
            broadcast(cpu_free[node], node, "P", dg)
        elif kind == "P":
            prep[node].setdefault(dg, set()).add(src)
        elif kind == "C":
            comm[node].setdefault(dg, set()).add(src)
        # state transitions
        d = accepted.get(node)
        if d and node not in prepared and len(prep[node].get(d, ())) >= q:
            prepared.add(node)
            comm[node].setdefault(d, set()).add(node)
            cpu_free[node] += p.sign_ms
            broadcast(cpu_free[node], node, "C", d)
        if d and node in prepared and node not in committed and len(comm[node].get(d, ())) >= q:
            committed[node] = cpu_free[node]
        if len(committed) >= q:
            break

    if len(committed) >= q:
        lat = sorted(committed.values())[q - 1]
        return RoundResult(lat, msgs, True, _vc)

    # ---- no progress: timeout -> view change (all-to-all VC + NEW-VIEW), next leader
    if _vc >= n:
        return RoundResult(float("inf"), msgs, False, _vc)
    t_vc = _t0 + p.view_change_timeout_ms
    honest = [i for i in range(n) if i not in byz]
    msgs += len(honest) * (n - 1)                       # VIEW-CHANGE broadcast
    vc_delay = max(_delay(rng, p, p.msg_bytes * (q)) for _ in range(n)) + q * p.verify_ms
    msgs += n - 1                                       # NEW-VIEW
    nl = (leader + 1) % n
    return pbft_round(n, n_tx, tx_bytes, p, rng, byz, nl, _vc + 1,
                      t_vc + vc_delay + p.sign_ms, msgs)


def centralized_round(n_tx: int, tx_bytes: int, p: NetParams, rng) -> float:
    """Single SDN controller (no replication): batch upload, verification, signed ack."""
    return (_delay(rng, p, n_tx * tx_bytes) + n_tx * p.verify_ms + p.sign_ms
            + _delay(rng, p, p.msg_bytes))
