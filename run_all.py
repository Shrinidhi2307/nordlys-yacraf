"""Run the full analysis and write CSV/JSON/PNG results to ./results.

Usage:  python run_all.py [--appetite 0.02] [--no-figures]

Decision rule for the recommended portfolio (assumed board risk appetite, Section 6 of the report):
add defence packages in order of marginal benefit-cost ratio until P(annual cyber loss > SEK 100 M)
is at most the appetite (default 2 %). The extended option continues until DP5 is included.
"""
import argparse
import csv
import json
import os

from nordlys import analysis as A
from nordlys import engine as E
from nordlys import model as M
from nordlys import resilience as R

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def write_csv(name, rows):
    if not rows:
        return
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def ramped_eal(compiled, dps):
    return E.total_eal(compiled, dps, override=E.ramped_override(dps)) if dps else E.total_eal(compiled)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--appetite", type=float, default=0.02)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    compiled = E.compile_all()

    # 1. leaf PoS table (the model input to every calculation)
    pos = []
    for s, st in M.STEPS.items():
        row = dict(step=s, name=st["name"], comp=" ".join(st["comp"]), vuln=" ".join(st["vuln"]),
                   attack=st["attack"], skill=st["sc"], e=st["e"], d=st["d"], ttc_days=st["ttc"])
        for ta in M.THREAT_ACTORS:
            row[f"PoS_{ta}"] = E.leaf_p(s, ta)
        pos.append(row)
    write_csv("step_pos.csv", pos)

    # 2. baseline EAL by abuse case and loss event
    base_rows = E.eal_table(compiled)
    for r in base_rows:
        c = compiled[r["ac"]]
        p = {s: E.leaf_p(s, c.ac["ta"]) for s in c.leaves}
        r["p_reach_indep_approx"] = E.indep_prob(c.ac["trees"][r["loss"]], p)
    write_csv("baseline_eal.csv", base_rows)
    base = sum(r["eal"] for r in base_rows)

    # 3. annual loss distribution (joint Monte Carlo)
    samples = E.annual_loss_samples(compiled, n=300_000)
    metrics = E.risk_metrics(samples)
    grid = [10, 25, 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000]
    exc = [dict(loss_sek_m=x, p_exceed=p) for x, p in E.exceedance(samples, grid)]
    write_csv("loss_exceedance.csv", exc)

    # 4. single defence packages with tail metrics
    single = A.single_defence_table(compiled, base)
    base_tail = E.risk_metrics(E.annual_loss_samples(compiled, n=150_000, seed=5))
    for r in single:
        t = E.risk_metrics(E.annual_loss_samples(compiled, (r["dp"],), n=150_000, seed=5))
        r["p95_after"], r["cvar95_after"] = t["p95"], t["cvar95"]
        r["cvar95_reduction"] = base_tail["cvar95"] - t["cvar95"]
    write_csv("defence_single.csv", single)

    # 5. all 2048 portfolios, best under budgets, greedy path
    rows = A.portfolios(compiled, base)
    write_csv("portfolios_all.csv", sorted(rows, key=lambda r: r["tco3"]))
    best = A.best_under_budget(rows, [15, 30, 45, 60, 90, 1e9])
    flat = []
    for b in best:
        for kind in ("best_risk_reduction", "best_net_value"):
            flat.append(dict(budget=b["budget"] if b["budget"] < 1e8 else "none", objective=kind, **b[kind]))
    write_csv("portfolio_best.csv", flat)
    path = A.greedy_path(compiled, base)
    write_csv("greedy_path.csv", path)

    # 6. recommended portfolios from the decision rule
    core_n = next(r["step"] for r in path if r["p_exceed_100"] <= args.appetite)
    core = tuple(r["added"] for r in path[:core_n])
    ext_n = next(r["step"] for r in path if r["added"] == "DP5")
    extended = tuple(r["added"] for r in path[:max(ext_n, core_n)])
    options = {"baseline": (), "core": core, "extended": extended}
    opt_rows = []
    for name, dps in options.items():
        s = E.annual_loss_samples(compiled, dps, n=300_000, seed=2)
        m = E.risk_metrics(s)
        opt_rows.append(dict(option=name, dps=" ".join(dps), tco3=E.tco(dps), eal_steady=E.total_eal(compiled, dps),
                             benefit3_ramped=M.HORIZON_YEARS * (base - ramped_eal(compiled, dps)),
                             p_any_loss=m["p_any_loss"], p95=m["p95"], p99=m["p99"], cvar95=m["cvar95"],
                             p_exceed_100=float((s > 100).mean()), p_exceed_250=float((s > 250).mean())))
        if name != "baseline":
            write_csv(f"residual_eal_{name}.csv", E.eal_table(compiled, dps))
    write_csv("options.csv", opt_rows)

    # 7. marginal analysis around the core portfolio and break-even attempt rates
    marg = []
    ref = M.HORIZON_YEARS * (base - ramped_eal(compiled, core))
    for d in M.DEFENCES:
        if d in core:
            rest = tuple(x for x in core if x != d)
            mb = ref - M.HORIZON_YEARS * (base - ramped_eal(compiled, rest))
            tag = "in core"
        else:
            more = core + (d,)
            mb = M.HORIZON_YEARS * (base - ramped_eal(compiled, more)) - ref
            tag = "candidate"
        marg.append(dict(dp=d, status=tag, marginal_benefit3=mb, tco3=E.tco((d,)), marginal_bcr=mb / E.tco((d,))))
    write_csv("marginal_analysis.csv", marg)
    be = []
    for dp, ac in [("DP3", "AC2"), ("DP6", "AC2"), ("DP5", "AC2"), ("DP7", "AC3"), ("DP11", "AC5"), ("DP4", "AC1")]:
        be.append(dict(dp=dp, abuse_case=ac, breakeven_lambda_multiplier=A.breakeven_multiplier(compiled, base, core, dp, ac)))
    write_csv("breakeven.csv", be)

    # 8. sensitivity, uncertainty, resilience
    torn = A.tornado(compiled, base)
    write_csv("tornado.csv", torn)
    unc = {}
    for name in ("core", "extended"):
        rows_u, summ = A.uncertainty(compiled, options[name])
        unc[name] = summ
        if name == "core":
            write_csv("uncertainty_defences.csv", rows_u)
    res_base, res_soc = R.run(()), R.run(("DP5",))
    write_csv("resilience_baseline.csv", res_base)
    write_csv("resilience_dp5.csv", res_soc)

    summary = dict(baseline_eal=base, baseline_metrics=metrics, appetite=args.appetite,
                   core=list(core), extended=list(extended), options=opt_rows, uncertainty=unc)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Baseline EAL: SEK {base:.2f} M/yr; P95 {metrics['p95']:.0f} M; CVaR95 {metrics['cvar95']:.0f} M; "
          f"P(any loss) {metrics['p_any_loss']:.2f}")
    for r in opt_rows:
        print(f"{r['option']:9s} {r['dps']:24s} TCO3 {r['tco3']:6.1f}  EAL {r['eal_steady']:6.2f}  "
              f"P>100 {r['p_exceed_100']:.4f}  P>250 {r['p_exceed_250']:.4f}  CVaR95 {r['cvar95']:.0f}")
    if not args.no_figures:
        from nordlys import figures
        figures.make_all(OUT, base_rows, exc, single, torn, path, samples)


if __name__ == "__main__":
    main()
