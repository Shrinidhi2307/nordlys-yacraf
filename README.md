# Nordlys Energi AB: Yacraf-style quantitative cyber risk model

Companion code for the report *Nordlys Energi AB: Yacraf Cyber Risk Analysis* (KTH EP2791 project).
The case is fictional; every numeric input is an assumption, documented in the report.

This is a standalone implementation of the Yacraf concepts used in the report (business goals,
loss events, components, vulnerabilities, threat actors, abuse cases, attack trees, defences).
It is **not** the course's Yacraf calculator tool. Before submission, port the model
(`nordlys/model.py`) into the course tool and check that the results agree with `results/`.

## Run

```bash
pip install numpy matplotlib pytest
python run_all.py            # writes results/*.csv, summary.json, fig_*.png (about 10 s)
python -m pytest -q          # 11 consistency tests
```

## Layout

| Path | Content |
| --- | --- |
| `nordlys/model.py` | All model data: loss events, threat actors, 24 attack steps, 6 abuse cases (attack trees), 11 defence packages |
| `nordlys/engine.py` | Leaf PoS, exact tree probabilities, EAL, joint Monte Carlo of annual loss |
| `nordlys/analysis.py` | Single and combined defences, greedy path, tornado, parameter uncertainty, break-even |
| `nordlys/resilience.py` | Attack duration versus detection time |
| `run_all.py` | Runs everything and writes `results/` |
| `tests/` | Consistency tests (ids, probabilities, exact vs sampled, monotonicity) |

## Method in one screen

* Leaf step PoS: `e * k[actor][skill class] * (1 - d) * defence multipliers`
  (all three factors are necessary conditions, so they are multiplied, never added).
* AND nodes multiply, OR nodes use `1 - prod(1 - p)`. Exact probabilities come from enumerating the
  success/failure states of the (at most 9) leaves of an abuse case, so shared steps are handled.
* Annual loss: Poisson attempts per abuse case; each attempt draws one joint state; each reached loss
  event draws a lognormal loss fitted to its p50 and p90.
* Defence effects are residual multipliers (1 = no effect). A ramp factor models deployment lag.
* Decision rule: add packages by marginal benefit-cost ratio until P(annual loss > SEK 100 M)
  is at most the assumed risk appetite (2 %).

## Known limitations

* Inputs are assumed, not measured; the report tests their influence (tornado, joint uncertainty).
* Steps are independent given the state; attacker adaptation after a failed step is not modelled.
* The detection-race view (`resilience.py`) is reported separately and is not added to EAL.
* Loss distributions are not correlated across loss events beyond shared attack steps.
