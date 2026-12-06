# Inner-solver hooks: the UC hook, its evidence chain and tests

The user contract of `InnerSolverHook` is on the site's C++ reference
(`docs/cpp.md`, **Extension points**) and in `include/cbls/inner_solver.h`,
which states it in full. This note is the developer side: the
unit-commitment hook in `benchmarks/uc-chped/uc_hook.h` as the worked example,
how its results are checked, and the tests that pin the contract.

`FloatIntensifyHook` (`include/cbls/inner_solver.h`, `src/inner_solver.cpp`)
is the generic hook, which the mipfeas, minlplib and uc-chped runners pass by
default; `solve()` itself runs none unless given one.

## The unit-commitment hook

UC-CHPED ([`benchmarks.md`](benchmarks.md#uc-chped)) decides an on/off commitment
`y[u][t]` and a dispatch `p[u][t]` per unit and period, with valve-point
fuel costs. cbls searches both. For a fixed `y` the dispatch is a small
per-period problem, and for a fixed dispatch rule a commitment local search
is cheap to score. `UCHook` adds both:

1. **Read** the point's `y` and `p` through variable handles kept from model
   construction (`UCModel::y`, `UCModel::p`). Handles stay valid on every
   worker's copy of the model, so each worker's hook reads the same handles.
2. **Classify** the point with the search's own test,
   `vm.max_real_violation() <= feasibility_tolerance`, not
   `vm.is_feasible()`, which counts the objective-bound row. Hook and
   engine then agree on what feasible means.
3. **Budget infeasible calls.** It sets `wants_infeasible()` from
   `--uc-infeasible`. An infeasible call is skipped once the hook's own time
   exceeds `UCHookConfig::infeasible_share` of the wall time since it was
   constructed, or when its commitment repeats the last call's.
4. **Repair** (`--uc-repair`) a commitment that breaks min up/down or capacity,
   or skip the call.
5. **Search:** a first-improvement descent over each unit's on/off blocks,
   scored by re-dispatching only the periods a move touches, then an iterated
   local search (`--uc-ils`, a slice of the row's budget per call) that polls
   `stop`.
6. **Write back** the new `(y, p)` only if it beats the point's cost. If the
   point was infeasible, it must beat the best cost the hook has seen instead.
   The hook re-evaluates the model and keeps the write-back only if the model
   holds it real-feasible and cheaper. Otherwise it restores the point read,
   value for value.

Each part of the contract shows up in that sequence:
- **Self-budgeting:** step 3.
- **Polling `stop`:** steps 4-6. A stopped call is not remembered as searched,
  so the next one may retry it.
- **Leaving the point:** step 6's rollback.
- **State across restarts:** `UCHook`'s header says what it keeps and why.
  `best_seen_` stays at least the worker's incumbent, so after a restart it is
  only a stricter bar.
- **Reproducibility:** the hook's throttle and ILS read the wall clock, so the
  runner refuses the hook under `--no-time-limit`; that arm needs
  `--uc-hook off`.

## Running it, and checking what it writes

The runner builds the hook by default (#504): `--uc-hook full`, with the knobs
`equal-time-hook/readme_run.json` records as defaults, each overridable by its
`--uc-*` flag (`--no-uc-infeasible`, `--no-uc-repair` for the two switches).
`ed` only re-dispatches; `off` is the generic search. `comparison.csv`'s
protocol is `off`, and the runner refuses the hook, the default included, when
`--out` is the published table. Every knob is recorded in the row's
`search_config`.

```bash
build/cbls_uc_chped benchmarks/instances/uc-chped --instance ucp13 --periods 3 \
  --demand-equality --verify --out /tmp/o.csv --solution-out /tmp/s.jsonl
.venv/bin/python benchmarks/uc-chped/check_solutions.py \
  benchmarks/instances/uc-chped /tmp/s.jsonl
```

`--solution-out` writes one JSON line of `(y, p)` per measured row that has an
objective, and none for a row that ends infeasible or that the verifier vetoed.
`check_solutions.py`, written from Pedroso's formulation and not from cbls's
model, recomputes feasibility and cost from the instance file alone. That
check is the hook's evidence chain: a cost the checker cannot reproduce is not
a result. `tests/python/test_uc_chped_hook.py` runs the pair.

## Tests that pin the contract

- `tests/test_inner_solver.cpp` (`[inner_solver]`): the stop a custom hook is
  handed (deadline, host cancel), the infeasible-batch path (recorded repair,
  resync to an infeasible result, a default hook never called, bit-identical
  under an iteration budget), and `ParallelSearch`'s factory hooks on it.
- `tests/test_search.cpp`: "solve does not start the inner-solver hook past the
  deadline".
- `tests/test_counters.cpp`, `tests/test_tracer.cpp`: the call counters and the
  tracer's inner-solver event.
- `tests/test_uc_hook.cpp`, `tests/python/test_uc_chped_hook.py`: the UC hook
  and its checked solutions.
