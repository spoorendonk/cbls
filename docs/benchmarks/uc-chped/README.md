# UC-CHPED

Unit commitment with valve-point fuel costs, on the instances of Pedroso, Kubo
and Viana (2014). The model, its fidelity and a first run are on the
[application page](../../uc-chped.md); the audit is
[FIDELITY.md](../../../benchmarks/uc-chped/FIDELITY.md); results are in
[docs/results.md](../../results.md#uc-chped). This page is the runner's
reference.

## Sources

- Pedroso, Kubo and Viana (2014), *Unit commitment with valve-point loading
  effect*, [arXiv:1404.4944](https://arxiv.org/abs/1404.4944): the formulation,
  the `ucp13` and `ucp40` instances (their GPL
  [`ucp_data.py`](http://www.dcc.fc.up.pt/~jpp/code/valve/ucp_data.py)) and
  the bounds of their Table 2.
- Kazarlis, Bakirtzis and Petridis (1996): minimum up and down times, start-up
  costs and initial states, mapped cyclically onto larger fleets.
- Sinha, Chakrabarti and Chattopadhyay (2003): the 13-unit cost coefficients;
  the Taipower 40-unit system: the 40-unit ones.

## Instances

| Instance | Units | Costs | Kazarlis mapping | Demand peak (MW) | Periods |
|---|---:|---|---|---:|---|
| `ucp13` | 13 | Sinha et al. | `[0,1,2, 0,1,...,9]` | 2670 | 1-24 |
| `ucp40` | 40 | Taipower | `i % 10` | 11480 | 1-24 |
| `ucp100` | 100 | `ucp40`'s, `i % 40` | `i % 10` | 28700 | 1-168 |
| `ucp200` | 200 | `ucp40`'s, `i % 40` | `i % 10` | 57400 | 1-168 |

- Reserve is 10 % of demand. `ucp13` and `ucp40` are the authors' instances
  field for field (FIDELITY.md, section 7); `ucp100` and `ucp200` scale
  `ucp40` by 2.5 and 5 and are this repository's construction.
- The 48- and 168-period horizons repeat the 24-hour profile, day `d` scaled by
  `1 + 0.03·(sin(2πd/7) − 1)` and rounded to the MW: no two days of a week are
  equal, and no extended day's demand or reserve exceeds the base profile's in
  the same hour, so every period keeps the base instance's capacity slack.
  `tests/python/test_uc_chped_instances.py` checks
  `demand + reserve <= sum(P_max)` in every period of every instance.
- `benchmarks/instances/uc-chped/data.py` defines them; `gen_jsonl.py` writes
  the `*.jsonl` files the runner reads.

## Published bounds

Pedroso et al.'s Table 2, a MIP at one hour, refined until its upper bound,
priced at the true valve-point cost, meets the lower one. Both instances are
ours field for field; an exact solve reproduces the proven optima.

| Periods | `ucp13` LB | `ucp13` UB | Gap (%) | `ucp40` LB | `ucp40` UB | Gap (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11,701 | 11,701 | 0.00 | 55,645 | 55,645 | 0.00 |
| 3 | 38,850 | 38,850 | 0.00 | 178,396 | 178,547 | 0.08 |
| 6 | 91,406 | 91,784 | 0.41 | 416,108 | 416,606 | 0.12 |
| 12 | 231,587 | 232,537 | 0.41 | 1,112,371 | 1,113,801 | 0.13 |
| 24 | 464,053 | 466,187 | 0.46 | 2,235,971 | 2,238,504 | 0.11 |

`ucp100` and `ucp200` have no published bounds.

## Reference solvers

[`benchmarks/uc-chped/pedroso/`](../../../benchmarks/uc-chped/pedroso/README.md),
GPL-3.0-or-later (the rest of cbls is MIT), solves the source's model (demand
`=`) with SCIP:

- `--method pwl`: Pedroso et al.'s Algorithm 1, ported from Gurobi. It
  interpolates the fuel cost through the valve points (a lower bound while
  `c <= e*f^2/2` per unit), prices the dispatch at the true cost (an upper
  bound), and refines until they meet.
- `--method exact`: the true `|sin|` term, by SCIP's spatial branch and bound.

## Running the benchmark

`cbls_uc_chped [INST_DIR]` solves every (instance, horizon) at its budget
(10 s at 1 period up to 600 s at 168) and prints one line each. The published
table, `benchmarks/instances/uc-chped/comparison.csv`, is written only by the
full protocol from a clean Release build:

```bash
set -o pipefail
cmake --build build --target cbls_uc_chped &&
sha=$(.venv/bin/python benchmarks/uc-chped/preflight.py) &&
./build/cbls_uc_chped --out benchmarks/instances/uc-chped/comparison.csv \
                      --commit "$sha" --verify 2>&1 |
    tee benchmarks/instances/uc-chped/comparison.log.tmp &&
mv benchmarks/instances/uc-chped/comparison.log.tmp benchmarks/instances/uc-chped/comparison.log
```

- `preflight.py` refuses a tree with modified tracked files and a `build/` that
  is not Release, is instrumented, or belongs to another checkout; it prints
  the commit the runner records.
- The published table runs `solve()` single-threaded at the engine's defaults
  with compound moves off. Writing it requires `--commit` and `--verify` and
  refuses `--instance`, `--periods`, `--threads`, `--demand-equality`,
  `--uc-hook` and `--time-limit`. Point `--out` at a scratch path and none of
  this applies.
- `feasible` is the engine's verdict at the row's `feas_tol`; `verified` is
  `verify_uc_chped()`'s independent check (1e-4 on unit-commitment rules,
  1e-6 on the generic `verify_model()` pass).

| Flag | Effect |
|---|---|
| `--out FILE` | the results table (CSV) |
| `--instance NAME`, `--periods N` | restrict the roster and its horizons |
| `--time-limit S`, `--seed N`, `--feas-tol T` | override the per-horizon budget, the seed, the tolerance |
| `--threads N` | run the `ParallelSearch` portfolio; recorded as `threads=N` |
| `--demand-equality` | solve and verify demand as the source's `=`; recorded as `demand=eq` |
| `--verify` | check every row with `verify_uc_chped()` |
| `--commit SHA` | the engine commit recorded on every row |
| `--solution-out FILE` | one JSON line of `(y, p)` per row with an objective; needs `--demand-equality` and `--feas-tol` at most 1e-6 |
| `--trace FILE` | the anytime trace below |
| `--uc-hook ed\|full` | the unit-commitment inner solver ([inner-solver-hooks.md](../../inner-solver-hooks.md)); `ed` re-dispatches, `full` adds a commitment search; refuses `--no-time-limit` |

`cbls_uc_chped --help` lists every flag, the `--uc-*` hook knobs too; each is
recorded in the row's `search_config`.
`benchmarks/uc-chped/check_solutions.py INST_DIR FILE` rechecks a
`--solution-out` file against Pedroso et al.'s `=` model at 1e-6, from the
instance file alone.

## Scoring a campaign

`benchmarks/uc-chped/score.py RESULTS/seed*/comparison.csv [--out table.md]`
reads one `comparison.csv` per seed and gives, per (instance, horizon), the
gap to Pedroso et al.'s bounds as median [min, max] over the seeds.

- `--scip pwl.jsonl --scip exact.jsonl` adds each SCIP method's LB, UB and gap,
  and cbls's gap to the best of them. A `pwl` LB from a unit that breaks the
  method's condition is starred and not used as a bound.
- `--trace SEED:CSV`, once per seed, adds the equal-time table: primal integral
  over [0, budget] and final gap for cbls and each SCIP method, against the
  row's lowest known objective. It needs `--demand-equality` runs.
- `--roster NAME:T,T ...` scores a subset and says so.
- It refuses an incomplete roster, unverified rows, and mixed commits, search
  configurations or tolerances; the module's docstring has the full list.

## The anytime trace

`--trace PATH` writes the incumbent against wall time, with columns
`instance,periods,time_limit_s,time_seconds,batches,objective,new_best,commit_sha`.

- A row is written on each improvement (`new_best` 1) and about every second
  (`new_best` 0) while a finite-objective incumbent exists. Read flatness off
  `objective`: an improvement can be below the printed precision.
- Every solve ends with a closing row at its end time; a horizon that never had
  an incumbent has only that row, with an empty `objective`.
- `time_seconds` starts at `solve()`, after the greedy commitment and its
  warm start. `batches` is the ViolationLS batch count, monotone only on one
  thread.
- `benchmarks/instances/uc-chped/anytime_trace.csv` is reserved for the
  published run, as `comparison.csv` is; `--trace` and `--out` may not name the
  same file or each other's.

Committed traces of earlier runs are in
[`benchmarks/instances/uc-chped/traces/`](../../../benchmarks/instances/uc-chped/traces/).

## Files

| File | Contents |
|---|---|
| [`benchmarks/instances/uc-chped/`](../../../benchmarks/instances/uc-chped/) | `data.py`, `gen_jsonl.py`, the `*.jsonl` instances, `comparison.csv`, the equal-time rows |
| [`benchmarks/uc-chped/chped_data.py`](../../../benchmarks/uc-chped/chped_data.py) | 13- and 40-unit cost and limit data |
| [`benchmarks/uc-chped/data.h`](../../../benchmarks/uc-chped/data.h) | C++ data structures and JSONL loader |
| [`benchmarks/uc-chped/uc_model.h`](../../../benchmarks/uc-chped/uc_model.h) | the cbls model |
| [`benchmarks/uc-chped/uc_chped.cpp`](../../../benchmarks/uc-chped/uc_chped.cpp) | the runner |
| [`benchmarks/uc-chped/uc_hook.h`](../../../benchmarks/uc-chped/uc_hook.h) | the unit-commitment inner solver |
| [`tests/test_uc_chped.cpp`](../../../tests/test_uc_chped.cpp) | Catch2 tests |
