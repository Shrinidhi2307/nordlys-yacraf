"""Resilience view: attack duration versus detection time (does the attack finish before it is noticed?).

This is reported separately from EAL. The static detection term d in the PoS formula already
captures prevention and detection in time; this view shows the race explicitly and is not
added to EAL, so detection is not counted twice."""
import numpy as np

from . import engine as E
from . import model as M

STEP_SIGMA = 0.6     # lognormal spread of step durations
DET_SIGMA = 1.0      # lognormal spread of detection time
# median days to detect an ongoing campaign, by zone: (baseline, with DP5 monitoring and SOC)
DETECT = {"IT": (30.0, 2.0), "OT": (90.0, 4.0)}
AC_ZONE = {"AC1": "IT", "AC2": "OT", "AC3": "OT", "AC4": "IT", "AC5": "OT", "AC6": "IT"}


def _time(tree, succ, dur):
    if isinstance(tree, str):
        return np.where(succ[tree], dur[tree], np.inf)
    ts = [_time(c, succ, dur) for c in tree[1]]
    return np.sum(ts, axis=0) if tree[0] == "AND" else np.min(ts, axis=0)


def run(dps=(), n=100_000, seed=7):
    rng = np.random.default_rng(seed)
    steps_m, _ = E.defence_effects(dps)
    has_soc = "DP5" in dps
    rows = []
    for cid, ac in M.ABUSE_CASES.items():
        leaves = set()
        for t in ac["trees"].values():
            leaves |= E.leaves_of(t)
        succ = {s: rng.random(n) < E.leaf_p(s, ac["ta"], steps_m) for s in leaves}
        dur = {s: rng.lognormal(np.log(M.STEPS[s]["ttc"]), STEP_SIGMA, n) for s in leaves}
        base, soc = DETECT[AC_ZONE[cid]]
        tdet = rng.lognormal(np.log(soc if has_soc else base), DET_SIGMA, n)
        for loss, tree in ac["trees"].items():
            t = _time(tree, succ, dur)
            ok = np.isfinite(t)
            undet = ok & (t < tdet)
            rows.append(dict(ac=cid, loss=loss, p_success=float(ok.mean()),
                             median_days_to_impact=float(np.median(t[ok])) if ok.any() else float("nan"),
                             p_success_before_detection=float(undet.mean()),
                             share_undetected_given_success=float(undet.sum() / max(ok.sum(), 1))))
    return rows
