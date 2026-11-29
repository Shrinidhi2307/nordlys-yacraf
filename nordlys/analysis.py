"""Sensitivity, parameter uncertainty and defence-portfolio analysis."""
import itertools

import numpy as np

from . import engine as E
from . import model as M


def single_defence_table(compiled, base):
    rows = []
    for dp, d in M.DEFENCES.items():
        eal = E.total_eal(compiled, (dp,))
        ben = E.benefit(compiled, base, (dp,))
        cost = E.tco((dp,))
        rows.append(dict(dp=dp, name=d["name"], tco3=cost, eal_after=eal, eal_reduction=base - eal,
                         benefit3=ben, net3=ben - cost, bcr=ben / cost, ramp=d["ramp"]))
    return sorted(rows, key=lambda r: -r["bcr"])


def portfolios(compiled, base):
    dps = list(M.DEFENCES)
    rows = []
    for r in range(len(dps) + 1):
        for combo in itertools.combinations(dps, r):
            eal = E.total_eal(compiled, combo, override=E.ramped_override(combo)) if combo else base
            cost = E.tco(combo)
            ben = M.HORIZON_YEARS * (base - eal)
            rows.append(dict(dps=" ".join(combo), n=len(combo), tco3=cost, avg_eal=eal,
                             benefit3=ben, net3=ben - cost))
    return rows


def best_under_budget(rows, budgets):
    out = []
    for b in budgets:
        feas = [r for r in rows if r["tco3"] <= b]
        best = max(feas, key=lambda r: r["benefit3"])
        best_net = max(feas, key=lambda r: r["net3"])
        out.append(dict(budget=b, best_risk_reduction=best, best_net_value=best_net))
    return out


def tornado(compiled, base):
    rows = []
    for ac in M.ABUSE_CASES:
        lo = E.total_eal(compiled, lam_mult={ac: .5})
        hi = E.total_eal(compiled, lam_mult={ac: 2.0})
        rows.append(dict(param=f"lambda {ac}", low=lo, high=hi, swing=hi - lo))
    for l in M.LOSSES:
        lo = E.total_eal(compiled, loss_mult={l: .5})
        hi = E.total_eal(compiled, loss_mult={l: 2.0})
        rows.append(dict(param=f"loss {l}", low=lo, high=hi, swing=hi - lo))
    for s in M.STEPS:
        lo = E.total_eal(compiled, e_mult={s: .5})
        hi = E.total_eal(compiled, e_mult={s: 1.5})
        rows.append(dict(param=f"e {s}", low=lo, high=hi, swing=hi - lo))
    return sorted(rows, key=lambda r: -r["swing"])


def uncertainty(compiled, chosen, n=1500, seed=11):
    """Joint parameter uncertainty: lognormal noise on e, lambda, loss size and defence effects."""
    rng = np.random.default_rng(seed)
    dps = list(M.DEFENCES)
    base_s, ben = [], {d: [] for d in dps}
    bcr = {d: [] for d in dps}
    chosen_net, chosen_after = [], []
    for _ in range(n):
        e_mult = {s: float(rng.lognormal(0, .30)) for s in M.STEPS}
        lam_mult = {a: float(rng.lognormal(0, .50)) for a in M.ABUSE_CASES}
        loss_mult = {l: float(rng.lognormal(0, .25)) for l in M.LOSSES}
        src = {}
        for d in dps:
            dd = M.DEFENCES[d]
            src[d] = dict(steps={s: float(min(1.0, max(0.01, m * rng.lognormal(0, .25)))) for s, m in dd["steps"].items()},
                          loss={l: float(min(1.0, max(0.01, m * rng.lognormal(0, .25)))) for l, m in dd["loss"].items()})
        kw = dict(lam_mult=lam_mult, loss_mult=loss_mult, e_mult=e_mult)
        base = E.total_eal(compiled, **kw)
        base_s.append(base)
        for d in dps:
            b = M.HORIZON_YEARS * (base - E.total_eal(compiled, (d,), override=E.ramped_override((d,), src), **kw))
            ben[d].append(b)
            bcr[d].append(b / E.tco((d,)))
        after = E.total_eal(compiled, chosen, override=E.ramped_override(chosen, src), **kw)
        chosen_after.append(after)
        chosen_net.append(M.HORIZON_YEARS * (base - after) - E.tco(chosen))
    base_s = np.array(base_s)
    bcr = {d: np.array(v) for d, v in bcr.items()}
    ranks = np.argsort(np.argsort(-np.array([bcr[d] for d in dps]), axis=0), axis=0)  # 0 = best
    rows = []
    for i, d in enumerate(dps):
        rows.append(dict(dp=d, bcr_p5=float(np.quantile(bcr[d], .05)), bcr_p50=float(np.quantile(bcr[d], .5)),
                         bcr_p95=float(np.quantile(bcr[d], .95)), p_bcr_gt1=float((bcr[d] > 1).mean()),
                         p_top3=float((ranks[i] < 3).mean()), p_top5=float((ranks[i] < 5).mean())))
    summary = dict(base_p5=float(np.quantile(base_s, .05)), base_p50=float(np.quantile(base_s, .5)),
                   base_p95=float(np.quantile(base_s, .95)), base_mean=float(base_s.mean()),
                   chosen_net_p5=float(np.quantile(chosen_net, .05)), chosen_net_p50=float(np.quantile(chosen_net, .5)),
                   chosen_net_p95=float(np.quantile(chosen_net, .95)), p_chosen_net_pos=float((np.array(chosen_net) > 0).mean()),
                   chosen_after_p50=float(np.quantile(chosen_after, .5)))
    return rows, summary


def greedy_path(compiled, base, thresholds=(100.0, 250.0), n=150_000):
    """Add packages one at a time by highest marginal benefit-cost ratio (ramped 3-year benefit).

    Records cumulative cost, steady-state EAL and tail metrics along the path."""
    chosen, remaining, path = (), list(M.DEFENCES), []
    cur_ben = 0.0
    while remaining:
        best = None
        for d in remaining:
            cand = chosen + (d,)
            ben = M.HORIZON_YEARS * (base - E.total_eal(compiled, cand, override=E.ramped_override(cand)))
            mb = ben - cur_ben
            bcr = mb / E.tco((d,))
            if best is None or bcr > best[1]:
                best = (d, bcr, ben, mb)
        d, bcr, ben, mb = best
        chosen, cur_ben = chosen + (d,), ben
        remaining.remove(d)
        s = E.annual_loss_samples(compiled, chosen, n=n, seed=5)
        m = E.risk_metrics(s)
        path.append(dict(step=len(chosen), added=d, marginal_bcr=bcr, marginal_benefit3=mb,
                         cum_tco3=E.tco(chosen), cum_benefit3=ben, cum_net3=ben - E.tco(chosen),
                         eal_steady=E.total_eal(compiled, chosen), p95=m["p95"], cvar95=m["cvar95"],
                         p_exceed_100=float((s > thresholds[0]).mean()),
                         p_exceed_250=float((s > thresholds[1]).mean())))
    return path


def breakeven_multiplier(compiled, base, chosen, dp, ac, grid=None):
    """Smallest multiplier on an abuse case's attempt rate at which the package's marginal
    benefit-cost ratio (on top of the chosen portfolio) reaches 1. None if not reached."""
    grid = grid or [1, 1.5, 2, 3, 5, 8, 12, 20, 40, 80, 160]
    more = tuple(chosen) + (dp,)
    for m in grid:
        lm = {ac: m}
        b0 = E.total_eal(compiled, chosen, override=E.ramped_override(chosen), lam_mult=lm) if chosen else \
            E.total_eal(compiled, lam_mult=lm)
        b1 = E.total_eal(compiled, more, override=E.ramped_override(more), lam_mult=lm)
        if M.HORIZON_YEARS * (b0 - b1) / E.tco((dp,)) >= 1:
            return m
    return None
