# MIT License. Copyright (c) 2026 Woq. See LICENSE.
"""Populations with known true values, for the coverage and lower-tail simulations (plan 4.6 as
amended on woqsi/ops#8: gating intervals are judged on the lower-tail miss rate, <= 5% at n >= 100
and <= 3.5% at n >= 500, reported next to two-sided coverage).

A population is: a true class with shares `prev`; each human and the judge give a label from their
own confusion row given the true class, independently. All true values (kappa, weighted kappa,
recall, precision, alpha judge-human minus alpha human-human) follow exactly from that.

Many simulated datasets go through ONE judgeproof run: each dataset is a value of a group column,
and every group gets its own report (contract 2.4: `groups` carry the same fields as `all`).
Each group's bootstrap starts from the same seed, so datasets share the resample pattern but not the
data; coverage over independent datasets stays an unbiased estimate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import ref


def confusion(k, acc, near=None):
    """k x k rows P(label | true class): `acc` on the diagonal; the rest spread evenly, or, with `near`,
    in proportion to near**distance (ordinal near-misses)."""
    m = np.zeros((k, k))
    for t in range(k):
        off = np.array([0 if j == t else (1.0 if near is None else near ** abs(j - t)) for j in range(k)])
        m[t] = (1 - acc) * off / off.sum()
        m[t, t] = acc
    return m


@dataclass
class Population:
    name: str
    prev: np.ndarray
    human: np.ndarray            # P(human label | truth)
    judge: np.ndarray            # P(judge label | truth)
    labels: list = field(default_factory=list)

    @property
    def k(self):
        return len(self.prev)

    def joint_hj(self):
        return np.einsum("t,th,tj->hj", self.prev, self.human, self.judge)

    def joint_hh(self):
        return np.einsum("t,th,tk->hk", self.prev, self.human, self.human)

    def true_kappa(self, weights=None):
        return float(ref.kappa_cm(self.joint_hj(), ref.disagreement(np.arange(self.k), weights)))

    def true_recall(self, lab):
        p = self.joint_hj()
        return float(p[lab, lab] / p[lab].sum())

    def true_precision(self, lab):
        p = self.joint_hj()
        return float(p[lab, lab] / p[:, lab].sum())

    def true_alpha_difference(self, weights=None):
        """Large-sample alpha (n-1 -> n) for 2-value units: o = P + P^T."""
        d = ref.disagreement(np.arange(self.k), weights)

        def a(p):
            o = p + p.T
            o = o / o.sum()
            q = o.sum(1)
            return 1 - (o * d).sum() / (q[:, None] * q[None, :] * d).sum()
        return float(a(self.joint_hj()) - a(self.joint_hh()))

    def draw(self, rng, n, n_humans=1):
        t = rng.choice(self.k, size=n, p=self.prev)
        cum_h = self.human.cumsum(1)
        cum_j = self.judge.cumsum(1)
        u = rng.random((n, n_humans))
        hs = np.minimum((u[:, :, None] > cum_h[t][:, None, :]).sum(-1), self.k - 1)
        js = np.minimum((rng.random(n)[:, None] > cum_j[t]).sum(-1), self.k - 1)
        return hs, js


def binary(minority, judge_acc, human_acc=1.0):
    """Two labels, 'fail' is the minority. human_acc 1.0 = the human is the truth (single format)."""
    prev = np.array([1 - minority, minority])
    return Population(f"binary m={minority} judge_acc={judge_acc} human_acc={human_acc}", prev,
                      confusion(2, human_acc), confusion(2, judge_acc), ["pass", "fail"])


def ordinal(judge_acc, k=5, near=0.35, human_acc=1.0):
    prev = np.array([0.1, 0.2, 0.3, 0.25, 0.15])[:k]
    prev = prev / prev.sum()
    return Population(f"ordinal k={k} judge_acc={judge_acc}", prev, confusion(k, human_acc, near),
                      confusion(k, judge_acc, near), [str(i + 1) for i in range(k)])


def dataset_rows(pop, rng, n, sims, n_humans=1):
    """CSV rows for `sims` datasets of `n` items each; group column 'sim'. Single format when
    n_humans == 1, else wide (ann_1..ann_m)."""
    rows = []
    for s in range(sims):
        hs, js = pop.draw(rng, n, n_humans)
        for i in range(n):
            rows.append([f"s{s:04d}-{i:05d}", *[pop.labels[h] for h in hs[i]], pop.labels[js[i]], f"s{s:04d}"])
    header = ["id", *(["human"] if n_humans == 1 else [f"ann_{m + 1}" for m in range(n_humans)]), "judge", "sim"]
    return header, rows


@dataclass
class Tally:
    """Lower-tail misses and two-sided coverage of one interval over many datasets."""
    truth: float
    n: int = 0
    lower_miss: int = 0          # lower bound above the truth: the gate would pass a worse judge
    upper_miss: int = 0
    undefined: int = 0           # interval null (a gate on it fails closed, so not a false pass)
    warned: int = 0              # the report carried a warning relevant to this interval

    def add(self, ci, warned=False):
        self.n += 1
        self.warned += bool(warned)
        if ci is None or ci[0] is None or ci[1] is None:
            self.undefined += 1
            return
        lo, hi = ci
        self.lower_miss += lo > self.truth + 1e-12
        self.upper_miss += hi < self.truth - 1e-12

    @property
    def lower_rate(self):
        return self.lower_miss / self.n

    @property
    def coverage(self):
        return 1 - (self.lower_miss + self.upper_miss + self.undefined) / self.n

    def row(self, name):
        return (f"{name:<60} truth {self.truth:+.3f}  lower-tail {self.lower_rate:6.2%}  "
                f"two-sided {self.coverage:6.2%}  undefined {self.undefined / self.n:5.1%}  "
                f"warned {self.warned / self.n:5.1%}  (sims {self.n})")


def limit_for(n):
    """Lower-tail limit by items (amended plan 4.6); None below 100 (report only)."""
    if n >= 500:
        return 0.035
    if n >= 100:
        return 0.05
    return None


def allowed(limit, sims, z):
    """Monte Carlo allowance: limit + z standard errors at the limit."""
    return limit + z * np.sqrt(limit * (1 - limit) / sims)
