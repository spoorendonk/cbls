# Application: unit commitment with valve-point costs

Unit commitment decides which thermal generators run in each hour of a horizon
and how much each one produces, so that demand and a spinning reserve are met at
the least fuel and start-up cost. With the valve-point effect, each unit's fuel
cost carries a term `|d·sin(e·(Pmin − P))|`, non-convex and non-smooth in the
dispatch, which CP-SAT cannot state. This page solves the formulation and
instances of Pedroso, Kubo and Viana,
[*Unit commitment with valve-point loading effect*](https://arxiv.org/abs/1404.4944)
(2014).

% Drawn by figures/make_schedule.py from a cbls solve; one copy per colour mode.

```{figure} figures/schedule-light.svg
:figclass: only-light
:align: center
:width: 560px
:alt: Bands of generator output stacked hour by hour, rising to a midday peak and falling again, under a dashed step line of committed capacity.

The unit commitment cbls finds for Pedroso et al.'s `ucp13` over 24 hours.
Each band is one generator's output, stacked to meet the hourly demand
exactly. The dashed line is the committed capacity, which must also cover a
spinning reserve.
```

```{figure} figures/schedule-dark.svg
:figclass: only-dark
:align: center
:width: 560px
:alt: Bands of generator output stacked hour by hour, rising to a midday peak and falling again, under a dashed step line of committed capacity.

The unit commitment cbls finds for Pedroso et al.'s `ucp13` over 24 hours.
Each band is one generator's output, stacked to meet the hourly demand
exactly. The dashed line is the committed capacity, which must also cover a
spinning reserve.
```

## The problem

Units $u \in \mathcal{U}$, periods $t \in \{1, \ldots, T\}$. The commitment
$y_{u,t} \in \{0, 1\}$ and the dispatch $p_{u,t} \geq 0$ are the decisions.

$$\min \sum_{u, t} \left[ y_{u,t} F_u(p_{u,t}) + SC_{u,t} \right], \qquad
F_u(P) = a_u + b_u P + c_u P^2 + \left| d_u \sin\big(e_u (P_u^{\min} - P)\big) \right|$$

subject to:

- **demand:** $\sum_u p_{u,t} = D_t$ in every period $t$;
- **spinning reserve:** $\sum_u P_u^{\max} y_{u,t} \geq D_t + R_t$ in every
  period $t$, on committed capacity, not on dispatch;
- **dispatch limits:** $P_u^{\min} y_{u,t} \leq p_{u,t} \leq P_u^{\max} y_{u,t}$;
- **minimum up and down times**, including what each unit's state before the
  horizon still owes;
- **start-up cost** $SC_{u,t}$: hot if the unit ran within its last
  $\tau_u^{\text{cold}}$ periods, cold otherwise (every start-up is cold on
  these instances).

There are no ramp rates, in the source or here.

| Instance | Units | Periods | Source |
|---|---:|---:|---|
| `ucp13` | 13 | 1, 3, 6, 12, 24 | Pedroso et al.'s data, checked field by field |
| `ucp40` | 40 | 1, 3, 6, 12, 24 | Pedroso et al.'s data, checked field by field |
| `ucp100` | 100 | 1, 3, 6, 12, 24, 48, 168 | constructed from `ucp40` |
| `ucp200` | 200 | 1, 3, 6, 12, 24, 48, 168 | constructed from `ucp40` |

Pedroso et al. publish bounds for `ucp13` and `ucp40` only. The construction,
the published bounds and the runner's flags are in the
[benchmark's README](https://github.com/spoorendonk/cbls/blob/main/docs/benchmarks/uc-chped/README.md).

In cbls, each $y_{u,t}$ is a `Bool` and each $p_{u,t}$ a `Float`; the fuel cost
is an expression over `sin` and `abs`, the start-up price an `if_then_else`
over a `max` of past commitments
([`uc_model.h`](https://github.com/spoorendonk/cbls/blob/main/benchmarks/uc-chped/uc_model.h)).

## Fidelity

[FIDELITY.md](https://github.com/spoorendonk/cbls/blob/main/benchmarks/uc-chped/FIDELITY.md)
audits the model equation by equation against the source:

- The objective, start-up costs, reserve and minimum up and down times match.
- Demand is `>=` by default, a relaxation: a valve-point cost is not monotone,
  so producing more than demand can cost less. It leaves the proven 1- and
  3-period optima unchanged.
- `--demand-equality` solves the source's `=`; the verifier then rejects supply
  above demand too, and each row records `demand=eq`. The results use it.

## How to run it

Build the runner from the repository root, after `cmake -B build`:

```bash
cmake --build build --target cbls_uc_chped
```

Solve `ucp13` over 3 periods for 2 s with the source's equality demand, verify
it, and write the row and the solution to a temporary directory:

```bash
out=$(mktemp -d)
./build/cbls_uc_chped benchmarks/instances/uc-chped --instance ucp13 --periods 3 \
    --time-limit 2 --seed 1 --demand-equality --verify \
    --out "$out/ucp13.csv" --solution-out "$out/ucp13.jsonl"
```

Check each solution independently of the engine, from the instance file alone,
against Pedroso et al.'s `=` model at 1e-6 (prints `OK` per solution):

```bash
.venv/bin/python benchmarks/uc-chped/check_solutions.py benchmarks/instances/uc-chped "$out/ucp13.jsonl"
```

- Without `--instance`, `--periods` and `--time-limit`, the runner solves the
  whole roster at its per-horizon budgets (10 s at 1 period up to 600 s at 168).
- `--threads N` runs the parallel portfolio; `cbls_uc_chped --help` lists every
  flag.
- The SCIP references, Pedroso et al.'s Algorithm 1 ported to SCIP (`pwl`) and
  SCIP's MINLP with the true valve-point term (`exact`), are in
  [`benchmarks/uc-chped/pedroso/`](https://github.com/spoorendonk/cbls/blob/main/benchmarks/uc-chped/pedroso/README.md)
  (GPL-3.0-or-later).

## Results

At equal time and threads, cbls has the lowest primal integral on 23 of the 24
rows: it reaches good solutions first. Pedroso et al.'s method ends with the
best or tied final gap on 21. Setup and table: [Results](results.md#uc-chped).
