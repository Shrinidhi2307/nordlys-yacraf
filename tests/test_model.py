import itertools
import math

import numpy as np

from nordlys import engine as E
from nordlys import model as M


def test_ids_are_consistent():
    comps = {f"C{i:02d}" for i in range(1, 21)}
    vulns = {f"V{i:02d}" for i in range(1, 16)}
    for sid, s in M.STEPS.items():
        assert set(s["comp"]) <= comps, sid
        assert set(s["vuln"]) <= vulns, sid
        assert s["sc"] in M.SKILL_CLASSES
        assert 0 < s["e"] <= 1 and 0 <= s["d"] < 1
    for ac in M.ABUSE_CASES.values():
        assert ac["ta"] in M.THREAT_ACTORS
        for loss, tree in ac["trees"].items():
            assert loss in M.LOSSES
            assert E.leaves_of(tree) <= set(M.STEPS)
    for dp in M.DEFENCES.values():
        assert set(dp["steps"]) <= set(M.STEPS)
        assert all(0 < m <= 1 for m in dp["steps"].values())
        assert all(0 < m <= 1 for m in dp["loss"].values())


def test_every_step_and_vulnerability_is_used():
    used = set()
    for ac in M.ABUSE_CASES.values():
        for t in ac["trees"].values():
            used |= E.leaves_of(t)
        for sev in ac["severity"].values():
            used |= set(sev)
    assert used == set(M.STEPS)


def test_leaf_probabilities_are_probabilities():
    for s in M.STEPS:
        for ta in M.THREAT_ACTORS:
            assert 0 <= E.leaf_p(s, ta) <= 1


def test_exact_equals_independent_when_no_shared_steps():
    comp = E.compile_all()
    for cid, c in comp.items():
        p = {s: E.leaf_p(s, c.ac["ta"]) for s in c.leaves}
        for loss, tree in c.ac["trees"].items():
            exact = E.ac_results(c)[loss]["p_reach"]
            assert math.isclose(exact, E.indep_prob(tree, p), rel_tol=1e-9)


def test_exact_matches_sampling():
    comp = E.compile_all()["AC2"]
    p = {s: E.leaf_p(s, comp.ac["ta"]) for s in comp.leaves}
    rng = np.random.default_rng(3)
    n = 400_000
    state = {s: rng.random(n) < p[s] for s in comp.leaves}
    est = E.eval_bool(comp.ac["trees"]["L1"], state).mean()
    exact = E.ac_results(comp)["L1"]["p_reach"]
    assert abs(est - exact) < 4 * math.sqrt(exact * (1 - exact) / n)


def test_state_probabilities_sum_to_one():
    for c in E.compile_all().values():
        p = {s: E.leaf_p(s, c.ac["ta"]) for s in c.leaves}
        assert math.isclose(c.state_probs(p).sum(), 1.0, rel_tol=1e-9)


def test_lognormal_mean_formula():
    rng = np.random.default_rng(1)
    mu, s = E.lognorm_params(50, 200)
    x = rng.lognormal(mu, s, 2_000_000)
    assert abs(np.median(x) - 50) / 50 < 0.01
    assert abs(np.quantile(x, 0.9) - 200) / 200 < 0.02
    assert abs(x.mean() - E.lognorm_mean(50, 200)) / E.lognorm_mean(50, 200) < 0.02


def test_defences_never_increase_risk():
    comp = E.compile_all()
    base = E.total_eal(comp)
    for d in M.DEFENCES:
        assert E.total_eal(comp, (d,)) <= base + 1e-12


def test_monte_carlo_mean_matches_analytic_eal():
    comp = E.compile_all()
    s = E.annual_loss_samples(comp, n=400_000, seed=9)
    assert abs(s.mean() - E.total_eal(comp)) / E.total_eal(comp) < 0.05


def test_ramped_effect_is_weaker_than_full_effect():
    comp = E.compile_all()
    full = E.total_eal(comp, ("DP6",))
    ramped = E.total_eal(comp, ("DP6",), override=E.ramped_override(("DP6",)))
    assert ramped >= full


def test_tco():
    assert E.tco(("DP1",)) == 6 + 3 * 2.0
