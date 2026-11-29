"""Reputation engines computed from ledger-recorded behaviour reports.

CBR (proposed): Credibility-weighted Beta Reputation
  * Beta evidence (alpha, beta) per node, exponential forgetting (lambda)
  * negative evidence amplified by rho > 1  (counters on-off attackers)
  * each reporter's evidence is weighted by credibility
        c_r = E_r * a_r
    where E_r is the reporter's own reputation and a_r an agreement score
    (EWMA of 1 - |reported failure ratio - robust consensus|), the consensus
    being the credibility-weighted median per target (counters bad-mouthing)
  * isolation when E < tau with enough evidence; isolated nodes lose their
    voice (c_r = 0).

Baselines
  * AvgReputation: plain shared average of all reports (no credibility,
    no forgetting) -- a naive centralised trust server.
  * LocalTrust: each node only trusts its own watchdog observations (no sharing).
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Set, Tuple

import numpy as np

Obs = Dict[int, Tuple[float, float]]   # target -> (success, fail)


def _wmedian(vals: np.ndarray, w: np.ndarray) -> float:
    if w.sum() <= 0:
        return float(np.median(vals))
    o = np.argsort(vals)
    cw = np.cumsum(w[o])
    return float(vals[o][np.searchsorted(cw, 0.5 * cw[-1])])


class CBR:
    name = "TrustLedger (CBR)"

    def __init__(self, n: int, lam=0.95, rho=2.0, tau=0.4, min_ev=4.0,
                 use_credibility=True, use_forgetting=True, eta=0.4, k_vote=3.0,
                 cred_power=2.0, min_reporters=3):
        self.n = n
        self.alpha = np.zeros(n)
        self.beta = np.zeros(n)
        self.agree = np.full(n, 0.6)
        self.k_vote = k_vote
        self.cred_power, self.min_reporters = cred_power, min_reporters
        self.lam = lam if use_forgetting else 1.0
        self.rho = rho if use_forgetting else 1.0
        self.tau, self.min_ev, self.eta = tau, min_ev, eta
        self.use_cred = use_credibility
        self.isolated: Set[int] = set()

    def rep(self) -> np.ndarray:
        return (self.alpha + 1) / (self.alpha + self.beta + 2)

    def credibility(self) -> np.ndarray:
        c = self.rep() * self.agree ** self.cred_power if self.use_cred else np.ones(self.n)
        c = c.copy()
        for i in self.isolated:
            c[i] = 0.0
        return c

    def update(self, reports: Iterable[Tuple[int, Obs]]):
        reports = list(reports)
        cred = self.credibility()
        # per-target reported failure ratios
        per_t: Dict[int, List[Tuple[int, float, float, float]]] = {}
        for r, obs in reports:
            for t, (s, fl) in obs.items():
                if s + fl > 0:
                    per_t.setdefault(t, []).append((r, s, fl, fl / (s + fl)))
        dev_sum = np.zeros(self.n)
        dev_cnt = np.zeros(self.n)
        da = np.zeros(self.n)
        db = np.zeros(self.n)
        for t, lst in per_t.items():
            ratios = np.array([x[3] for x in lst])
            w = np.array([cred[x[0]] * (x[1] + x[2]) for x in lst])
            cons = _wmedian(ratios, w)
            contested = len(lst) >= self.min_reporters
            for (r, s, fl, ratio) in lst:
                if contested:
                    vw = min(1.0, (s + fl) / self.k_vote)
                    dev_sum[r] += vw * abs(ratio - cons)
                    dev_cnt[r] += vw
                if r == t:
                    continue
                # one bounded vote per (reporter, target, epoch): volume cannot buy influence
                vol = min(1.0, (s + fl) / self.k_vote)
                da[t] += cred[r] * vol * (1 - ratio)
                db[t] += cred[r] * vol * ratio
        self.alpha = self.lam * self.alpha + da
        self.beta = self.lam * self.beta + self.rho * db
        if self.use_cred:
            m = dev_cnt > 0
            self.agree[m] = (1 - self.eta) * self.agree[m] + self.eta * (1 - dev_sum[m] / dev_cnt[m])
        E = self.rep()
        ev = self.alpha + self.beta
        for i in range(self.n):
            if E[i] < self.tau and ev[i] >= self.min_ev:
                self.isolated.add(i)

    def distrusts(self, observer: int, target: int) -> bool:
        return target in self.isolated


class AvgReputation:
    name = "Shared average"

    def __init__(self, n: int, tau=0.4, min_ev=6.0):
        self.n = n
        self.s = np.zeros(n)
        self.f = np.zeros(n)
        self.tau, self.min_ev = tau, min_ev
        self.isolated: Set[int] = set()

    def update(self, reports):
        for r, obs in reports:
            for t, (s, fl) in obs.items():
                if r != t:
                    self.s[t] += s
                    self.f[t] += fl
        E = (self.s + 1) / (self.s + self.f + 2)
        for i in range(self.n):
            if E[i] < self.tau and self.s[i] + self.f[i] >= self.min_ev:
                self.isolated.add(i)

    def distrusts(self, observer, target):
        return target in self.isolated


class LocalTrust:
    name = "Local watchdog"

    def __init__(self, n: int, tau=0.4, min_ev=6.0):
        self.n = n
        self.s: Dict[Tuple[int, int], float] = {}
        self.f: Dict[Tuple[int, int], float] = {}
        self.tau, self.min_ev = tau, min_ev
        self.isolated: Set[int] = set()      # global notion unused for routing
        self._local_bad: Set[Tuple[int, int]] = set()

    def update(self, reports):
        for r, obs in reports:
            for t, (s, fl) in obs.items():
                k = (r, t)
                self.s[k] = self.s.get(k, 0) + s
                self.f[k] = self.f.get(k, 0) + fl
                E = (self.s[k] + 1) / (self.s[k] + self.f[k] + 2)
                if E < self.tau and self.s[k] + self.f[k] >= self.min_ev:
                    self._local_bad.add(k)

    def distrusts(self, observer, target):
        return (observer, target) in self._local_bad

    def detected(self, neighbors: Dict[int, List[int]], honest: Set[int]) -> Set[int]:
        """A node counts as detected if >= half of its honest neighbours distrust it."""
        out = set()
        for v, nb in neighbors.items():
            hn = [u for u in nb if u in honest]
            if hn and sum((u, v) in self._local_bad for u in hn) >= len(hn) / 2:
                out.add(v)
        return out


class NoDefense:
    name = "No defense"

    def __init__(self, n: int, **_):
        self.isolated: Set[int] = set()

    def update(self, reports):
        pass

    def distrusts(self, observer, target):
        return False
