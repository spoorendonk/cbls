# Benchmarks

What each benchmark measures and may claim. Runners, scoring rules and instance
files: each `benchmarks/instances/<name>/README.md` and
[`docs/benchmarks/uc-chped/README.md`](uc-chped/README.md); shared runner code:
[`benchmarks/common/README.md`](../../benchmarks/common/README.md). Results:
[docs/results.md](../results.md).

## Layout

Per benchmark, under `benchmarks/<name>/`: a runner (`<name>.cpp`), a model
builder (`*_model.h`), a verifier (`verify_*.h`), and, where the instances are
not read from files, `data.h`. Reference solvers:

| Benchmark | Reference |
|---|---|
| `mipfeas` | `cpsat_solve.py` (CP-SAT) |
| `minlplib` | `reference_solve.py` (SCIP / PySCIPOpt) |
| `uc-chped` | `pedroso/ucp_valve_scip.py` (SCIP / PySCIPOpt; GPL-3.0-or-later) |
| `cvrp` | `reference_solve.py` (PyVRP), `ortools_solve.py` (OR-Tools) |
| `setcover` | none: its optima are proven and pinned |

## Benchmark priority

A benchmark carries a comparative claim on one of two grounds: its model has
terms CP-SAT cannot express (transcendental or non-convex over continuous
variables), or the baseline runs the same algorithm on the same formulation.
Nothing else is comparative.

| # | Benchmark | Compared against | Claim |
|---|---|---|---|
| 1 | `mipfeas` | CP-SAT at its defaults | correctness and performance against the solver that ships the same jump-based algorithm (its `fj` and `ls` workers); MILP, so no expressiveness claim |
| 2 | `minlplib` | SCIP (nonlinear) | performance on non-convex MINLP, which CP-SAT's local search cannot express |
| 3 | `uc-chped` | Pedroso et al. 2014, SCIP | a published unit-commitment formulation with valve-point costs |

- Every comparison solver runs at its own defaults, CP-SAT with presolve and
  its full portfolio; differences are recorded per row, not evened out.
  Xpress, Gurobi and CPLEX are never compared.
- One worked example per structured variable type sits beside the table,
  measured but not comparative: `Set` → `setcover` (ten OR-Library instances,
  `Set` and Bool encodings), `List` → `cvrp` (CVRPLIB X set; not yet run).

## Structured variables

- **`Set`: measured, negative.** The `Set` encoding of `setcover` lands at
  3.4-5.1 times the proven optimum, the same data in Bools within 4-9 %
  (`benchmarks/instances/setcover/README.md`).
- **`List`: no evidence either way.** No `List` result is published; CVRP will
  be the first.
- **Why:** no structured variable gets a Feasibility Jump entry
  (`FeasibilityJump::jumpable` takes Bool, Int and Float only), and the
  structural ops (`At`, `Count`, the `Lambda` family) have no derivative. A
  `Set` or `List` is moved by sampled structural moves; with a neighbour list a
  `ListPartition` gets granular best-improvement moves, and LNS, when on, ruins
  and recreates it.

## Adding a benchmark

1. Plan on the benchmark's issue first, against
   [`dev/architecture.md`](https://github.com/spoorendonk/cbls/blob/main/dev/architecture.md).
2. Instances: a download or generation script in `benchmarks/instances/<name>/`
   (`setcover/download.py`, `uc-chped/gen_jsonl.py`).
3. A reference solver in `benchmarks/<name>/`, SCIP unless it cannot handle the
   formulation (`benchmarks/minlplib/reference_solve.py`).
4. Best-known values from papers and competitions, pinned per
   [`dev/measuring.md`](https://github.com/spoorendonk/cbls/blob/main/dev/measuring.md).
5. The model, runner and Catch2 tests (`tests/test_<name>.cpp`), all targets in
   the root `CMakeLists.txt`. New ops, moves or hooks go in `include/cbls/` and
   `src/`, never in the benchmark.
6. Verify every solution independently of the engine, and compare objective,
   gap and time with the reference.

## Retiring a benchmark

- Find every issue that points at it: grep open issue bodies for the epic
  number and the benchmark's name (sub-issue lists miss body links), and the
  tree for hard-coded test counts.
- Close its sub-issues as not planned, the epic as completed. `gh issue close
  --reason` does nothing on a closed issue; use `gh api --method PATCH
  /repos/:owner/:repo/issues/<num> -f state=closed -f state_reason=not_planned`.
- Edit, do not close, a live issue that only cites the retired code.
