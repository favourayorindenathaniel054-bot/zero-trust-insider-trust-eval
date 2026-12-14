"""Continuous trust state and risk-adaptive access policy.

Each identity carries a Beta(alpha, beta) opinion about its own
trustworthiness, in the sense of subjective logic (Josang, 2001). Daily
behavioural evidence from the risk encoder updates the opinion:

    e_t   = max(0, (p_t - p0) / (1 - p0))          negative evidence
    r_t   = 1 - e_t                                 positive evidence
    alpha = lam * alpha + r_t
    beta  = lam * beta  + w * e_t

p_t is the calibrated anomaly probability of day t, p0 a tolerance below
which behaviour is treated as ordinary variation, lam in (0,1] a forgetting
factor that lets old evidence decay, and w >= 1 an asymmetry weight so that
trust is lost faster than it is regained. The trust expectation is

    T_t = (alpha + 1) / (alpha + beta + 2)

and its uncertainty u_t = 2 / (alpha + beta + 2). The policy engine maps T_t
to ALLOW, STEP_UP (re-authentication / reduced privilege) or DENY.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ALLOW, STEP_UP, DENY = 0, 1, 2


@dataclass
class TrustParams:
    lam: float = 0.9
    w: float = 4.0
    p0: float = 0.9


def beta_trust(p, users, prm: TrustParams):
    """Vectorised over rows sorted by (user, day). Returns (T, u)."""
    e = np.clip((p - prm.p0) / (1 - prm.p0), 0, 1)
    r = 1 - e
    T = np.empty_like(p)
    U = np.empty_like(p)
    a = b = 0.0
    prev = None
    for i in range(len(p)):
        if users[i] != prev:
            a = b = 0.0
            prev = users[i]
        a = prm.lam * a + r[i]
        b = prm.lam * b + prm.w * e[i]
        T[i] = (a + 1) / (a + b + 2)
        U[i] = 2 / (a + b + 2)
    return T, U


def ewma_risk(p, users, lam=0.9):
    R = np.empty_like(p)
    r = 0.0
    prev = None
    for i in range(len(p)):
        if users[i] != prev:
            r, prev = 0.0, users[i]
        r = lam * r + (1 - lam) * p[i]
        R[i] = r
    return R


@dataclass
class Policy:
    """Thresholds on a risk score (higher = riskier) chosen to meet a friction
    budget on the calibration window: `step_budget` is the share of user-days
    that may be challenged and `deny_budget` the share that may be blocked."""
    step_budget: float = 0.02
    deny_budget: float = 0.002

    def fit(self, risk_cal):
        self.t_step = np.quantile(risk_cal, 1 - self.step_budget)
        self.t_deny = np.quantile(risk_cal, 1 - self.deny_budget)
        return self

    def decide(self, risk):
        a = np.full(len(risk), ALLOW, dtype=np.int8)
        a[risk >= self.t_step] = STEP_UP
        a[risk >= self.t_deny] = DENY
        return a
