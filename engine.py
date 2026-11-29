"""Exact attack-tree probabilities, expected annual loss and Monte Carlo helpers.

Leaf PoS      p = e * k[ta][skill class] * (1 - d) * product(defence multipliers)
Tree PoS      exact, by enumerating all success/failure states of the (<= 9) leaves of an abuse case,
              so steps shared between paths are handled without an independence assumption.
EAL           sum over abuse cases and loss events of  lam * E[loss indicator * severity] * mean loss.
"""
import itertools
from math import exp, log

import numpy as np

from . import model as M

Z90 = 1.2815515655446004


def lognorm_params(p50, p90):
    return log(p50), log(p90 / p50) / Z90


def lognorm_mean(p50, p90):
    mu, s = lognorm_params(p50, p90)
    return exp(mu + s * s / 2)


def leaves_of(tree):
    if isinstance(tree, str):
        return {tree}
    out = set()
    for c in tree[1]:
        out |= leaves_of(c)
    return out


def eval_bool(tree, state):
    if isinstance(tree, str):
        return state[tree]
    vals = [eval_bool(c, state) for c in tree[1]]
    return np.logical_and.reduce(vals) if tree[0] == "AND" else np.logical_or.reduce(vals)


def indep_prob(tree, p):
    """Probability assuming every node is independent (shared steps counted more than once)."""
    if isinstance(tree, str):
        return p[tree]
    vals = [indep_prob(c, p) for c in tree[1]]
    if tree[0] == "AND":
        return float(np.prod(vals))
    return 1.0 - float(np.prod([1 - v for v in vals]))


class Compiled:
    """Pre-computed state matrices for one abuse case."""

    def __init__(self, ac_id, ac):
        self.id, self.ac = ac_id, ac
        steps = set()
        for t in ac["trees"].values():
            steps |= leaves_of(t)
        for sev in ac["severity"].values():
            steps |= set(sev)
        self.leaves = sorted(steps)
        n = len(self.leaves)
        self.S = np.array(list(itertools.product([False, True], repeat=n)), dtype=bool)
        state = {s: self.S[:, i] for i, s in enumerate(self.leaves)}
        self.truth, self.sev = {}, {}
        for loss, tree in ac["trees"].items():
            self.truth[loss] = eval_bool(tree, state)
            f = np.ones(len(self.S))
            for step, factor in ac["severity"].get(loss, {}).items():
                f = f * np.where(state[step], 1.0, factor)
            self.sev[loss] = f

    def state_probs(self, p):
        pv = np.array([p[s] for s in self.leaves])
        return np.prod(np.where(self.S, pv, 1 - pv), axis=1)


def compile_all():
    return {i: Compiled(i, ac) for i, ac in M.ABUSE_CASES.items()}


def leaf_p(step_id, ta, mult=None, e_mult=None):
    s = M.STEPS[step_id]
    e = min(1.0, s["e"] * (e_mult or {}).get(step_id, 1.0))
    k = M.THREAT_ACTORS[ta]["k"][s["sc"]]
    p = e * k * (1 - s["d"]) * (mult or {}).get(step_id, 1.0)
    return min(1.0, max(0.0, p))


def defence_effects(dps, override=None):
    """Combine defence packages: step multipliers and loss multipliers multiply."""
    steps, loss = {}, {}
    for dp in dps:
        eff = (override or {}).get(dp) or M.DEFENCES[dp]
        for s, m in eff["steps"].items():
            steps[s] = steps.get(s, 1.0) * m
        for l, m in eff["loss"].items():
            loss[l] = loss.get(l, 1.0) * m
    return steps, loss


def ac_results(comp, dps=(), lam_mult=None, loss_mult=None, e_mult=None, override=None):
    """Per loss event: P(reached), expected severity-weighted indicator, expected loss (SEK M)."""
    ac = comp.ac
    steps_m, loss_m = defence_effects(dps, override)
    p = {s: leaf_p(s, ac["ta"], steps_m, e_mult) for s in comp.leaves}
    sp = comp.state_probs(p)
    lam = ac["lam"] * (lam_mult or {}).get(comp.id, 1.0)
    out = {}
    for loss in ac["trees"]:
        reach = float(sp[comp.truth[loss]].sum())
        sevw = float((sp * comp.truth[loss] * comp.sev[loss]).sum())
        L = M.LOSSES[loss]
        mean = lognorm_mean(L["p50"], L["p90"]) * (loss_mult or {}).get(loss, 1.0) * loss_m.get(loss, 1.0)
        out[loss] = dict(p_reach=reach, p_attempt_loss=sevw, lam=lam, rate=lam * reach,
                         mean_loss=mean, eal=lam * sevw * mean)
    return out


def total_eal(compiled, dps=(), **kw):
    return sum(r["eal"] for c in compiled.values() for r in ac_results(c, dps, **kw).values())


def eal_table(compiled, dps=(), **kw):
    rows = []
    for cid, c in compiled.items():
        for loss, r in ac_results(c, dps, **kw).items():
            rows.append(dict(ac=cid, ta=c.ac["ta"], loss=loss, **r))
    return rows


# ------------------------------------------------------------------ Monte Carlo of annual loss
def annual_loss_samples(compiled, dps=(), n=200_000, seed=1, lam_mult=None, loss_mult=None, e_mult=None):
    rng = np.random.default_rng(seed)
    total = np.zeros(n)
    steps_m, loss_m = defence_effects(dps)
    for comp in compiled.values():
        ac = comp.ac
        p = {s: leaf_p(s, ac["ta"], steps_m, e_mult) for s in comp.leaves}
        sp = comp.state_probs(p)
        lam = ac["lam"] * (lam_mult or {}).get(comp.id, 1.0)
        # Joint sampling: each attempt draws ONE state of the abuse case's steps, so loss events
        # that share steps (L2 and L4 after the same Domain Admin compromise) occur together.
        attempts = rng.poisson(lam, n)
        tot = int(attempts.sum())
        if tot == 0:
            continue
        sim_idx = np.repeat(np.arange(n), attempts)
        states = rng.choice(len(sp), size=tot, p=sp / sp.sum())
        for loss in ac["trees"]:
            hit = comp.truth[loss][states]
            m = int(hit.sum())
            if m == 0:
                continue
            L = M.LOSSES[loss]
            mu, sigma = lognorm_params(L["p50"], L["p90"])
            scale = (loss_mult or {}).get(loss, 1.0) * loss_m.get(loss, 1.0)
            losses = rng.lognormal(mu, sigma, m) * comp.sev[loss][states[hit]] * scale
            total += np.bincount(sim_idx[hit], weights=losses, minlength=n)
    return total


def exceedance(samples, grid):
    s = np.sort(samples)
    return [(float(x), float(1 - np.searchsorted(s, x, side="right") / len(s))) for x in grid]


def risk_metrics(samples):
    q95 = float(np.quantile(samples, .95))
    q99 = float(np.quantile(samples, .99))
    k = max(1, int(round(0.05 * len(samples))))
    cvar95 = float(np.sort(samples)[-k:].mean())          # mean of the worst 5% of years
    return dict(mean=float(samples.mean()), p50=float(np.quantile(samples, .5)),
                p90=float(np.quantile(samples, .9)), p95=q95, p99=q99, cvar95=cvar95,
                p_any_loss=float((samples > 0).mean()))


# ------------------------------------------------------------------ cost helpers
def tco(dp_ids):
    return sum(M.DEFENCES[d]["once"] + M.HORIZON_YEARS * M.DEFENCES[d]["year"] for d in dp_ids)


def ramped_override(dp_ids, source=None):
    """Effective 3-year-average effect of each package: m_eff = 1 - ramp * (1 - m).

    ramp < 1 models deployment lag (for example 18 months for protocol gateways)."""
    src = source or M.DEFENCES
    out = {}
    for d in dp_ids:
        r = M.DEFENCES[d]["ramp"]
        out[d] = dict(steps={s: 1 - r * (1 - m) for s, m in src[d]["steps"].items()},
                      loss={l: 1 - r * (1 - m) for l, m in src[d]["loss"].items()})
    return out


def benefit(compiled, base_eal, dp_ids, **kw):
    """3-year risk reduction (SEK M) using ramped effects."""
    ov = ramped_override(dp_ids, kw.pop("source", None))
    return M.HORIZON_YEARS * (base_eal - total_eal(compiled, dp_ids, override=ov, **kw))
