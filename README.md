# CBLS

A constraint-based local search engine for mixed discrete-continuous models whose
terms an exact MIP or CP solver cannot take as written: non-convex, transcendental
or discontinuous ones. It implements ViolationLS (Davies et al., CPAIOR 2024) over
an expression DAG, as a C++17 library, a command-line solver and a Python module.

<!-- method-figure:start (docs/index.md draws its own) -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/method-dark.svg">
  <img alt="Left, a small model as an expression DAG, with the cone one variable move re-evaluates highlighted. Right, the search loop of batches, feasibility checks and kicks." src="docs/figures/method-light.svg" width="760">
</picture>
<!-- method-figure:end -->

## How it works

1. **The model is an expression DAG** over Bool, Int, Float, List and Set
   variables. A one-variable move re-evaluates only that variable's cone, and
   undoes from a log.
2. **The objective is a soft row**, `obj <= bound`. The bound starts open and
   tightens each time a better feasible point is found, so optimising is a
   sequence of feasibility problems.
3. **Batches search:** Feasibility Jump moves one variable at a time, Novelty
   Jump makes compound moves, and Structural batches move List and Set
   variables. Each row has a guided-local-search weight, which grows while the
   row stays violated.
4. **An inner solver polishes the continuous variables** at each feasible point,
   with Newton steps and line search, if asked for (`intensify=True`).
5. **On stagnation** the search kicks: it perturbs, runs large neighbourhood
   search if asked for (`lns=`), or, with several threads, adopts a state from
   the pool the workers share.

There is no temperature and no acceptance rule, and no bound or proof of
optimality. [docs/architecture.md](https://github.com/spoorendonk/cbls/blob/main/docs/architecture.md)
has the detail.

## Modelling

A nonlinear mixed model, the one in the figure. `s` is one node with two uses:

```python
import cbls

m = cbls.Model()
x, y = m.Int(0, 10, "x"), m.Float(0, 10, "y")
s = x + y
m.add_constraint(s >= 3)
m.minimize(x * x + s * cbls.sin(y))
m.close()

result = cbls.solve(m, time_limit=1)
print(result.feasible, result.objective, result.value(x), result.value(y))
```

Bools and Ints with constraints, a lot-sizing choice with set-up costs:

```python
import cbls

m = cbls.Model()
cost, setup = [4, 3, 5], [20, 30, 10]
on = [m.Bool() for _ in cost]
n = [m.Int(0, 40) for _ in cost]
for i in range(3):
    m.add_constraint(n[i] <= 40 * on[i])
m.add_constraint(sum(n) >= 60)
m.minimize(sum(c * a + f * b for c, a, f, b in zip(cost, n, setup, on)))
m.close()

result = cbls.solve(m, time_limit=1)
print(result.objective, [result.value(a) for a in n])
```

A permutation as one `List` variable, the shortest closed tour of 12 points:

```python
import cbls
import numpy as np

xy = np.random.default_rng(1).random((12, 2))
dist = np.linalg.norm(xy[:, None] - xy[None], axis=2)
m = cbls.Model()
tour = m.List(12)
m.minimize(m.pair_table_sum(tour.handle, dist, cyclic=True))
m.close()

result = cbls.solve(m, time_limit=1)
print(result.objective, result.elements[0])
```

Full examples: [unit commitment with valve-point costs](docs/uc-chped.md) (the
worked application), [a MINLPLib `.nl` file](docs/examples/minlplib.md),
[a MIPLIB `.mps` file](docs/examples/mip.md), and [CVRP routes as
Lists](docs/examples/cvrp.md), an example only, with no benchmark result.

## Install

Python 3.12+, CMake 3.15+, a C++17 compiler and zlib:

```bash
pip install git+https://github.com/spoorendonk/cbls   # or `pip install .` in a checkout
```

Build from source, options, the tests and macOS notes:
[docs/development.md](https://github.com/spoorendonk/cbls/blob/main/docs/development.md#building-from-source).

### Use from Python

`cbls.solve` takes `time_limit=10.0`, `seed=42`, `threads=0` (one portfolio worker
per core), `lns=None`, `intensify=False`, a `SolveCallback`, a `StopToken` and a
`SearchConfig`, and leaves the model at the best point found. `result.objective`
is in the model's own sense. Models also load from files: `load_model` (`.cbls`),
`mps_to_model(read_mps(path))` and `nl_to_model(read_nl(path))`.

### Command line

```bash
cbls examples/simple.cbls --time-limit 5 --format jsonl
```

It exits 0 when a feasible point was found, else 1; `cbls --help` lists the
options. The pip-installed script (also `python -m cbls`) reads `.cbls`, MPS
(`.mps`, `.mps.gz`) and AMPL `.nl` files; the binary of a CMake build reads
`.cbls` files only. With both installed, the first on `PATH` runs.

### Use from C++

Link `cbls::cbls`, from an install (`find_package(cbls 0.1 CONFIG REQUIRED)`) or
from source:

```cmake
include(FetchContent)
FetchContent_Declare(cbls
    GIT_REPOSITORY https://github.com/spoorendonk/cbls.git
    GIT_TAG main)   # pin a commit
FetchContent_MakeAvailable(cbls)
target_link_libraries(my_app PRIVATE cbls::cbls)
```

The supported API is what `<cbls/cbls.h>` brings in, plus `<cbls/io_nl.h>`: the
[C++ reference](docs/cpp.md). The library is static and 0.x, and nothing promises
source or ABI compatibility between releases. As a subproject, set a build type:
an unset one compiles cbls unoptimised.

## Results

Three benchmarks carry a comparison. Each comparison solver ran at its own
defaults. The tables, with their engine commits and caveats, are in
[docs/results.md](docs/results.md); what each benchmark may claim is in
[docs/benchmarks/README.md](https://github.com/spoorendonk/cbls/blob/main/docs/benchmarks/README.md).

- **MIPfeas** (211 held-out MIPLIB instances, 60 s): CP-SAT is ahead, with a
  feasible point on 175 against cbls's 140.
- **MINLPLib** (Mittelmann's nontrivial instances, 60 s): SCIP is ahead, with
  187 of 195 solved against cbls's 169 at `02c78ad`'s defaults. With #453's
  opt-in flags, on the 78 instances held out from tuning them, cbls's GM(gap+1)
  is 0.88 times SCIP's (one seed), with wins and losses still 14 and 20.
- **UC-CHPED** (Pedroso et al. 2014), at equal time and threads: cbls has the
  lowest primal integral on 23 of 24 rows, but Pedroso et al.'s method ported to
  SCIP ends with the best or tied final gap on 21, and cbls alone on the 3
  largest, where the reference is cbls's own result. #452's UC hook, with flags
  tuned on these rows, is [a separate table](docs/uc-chped.md#results).
- **CVRP** is an example only: **no benchmark run**, and no `List` result.

## Known limitations

- Local search: no LP relaxation, no cutting planes, so no bound and no proof of
  optimality or infeasibility.
- Tightly coupled equality rows are slow to satisfy with single-variable jumps.
- The UC-CHPED model differs from its source where
  [FIDELITY.md](https://github.com/spoorendonk/cbls/blob/main/benchmarks/uc-chped/FIDELITY.md) says.
- **`Set` variables are expressible, not competitive:** on weighted OR-Library
  set covering the `Set` encoding lands at several times the optimum, while the
  same model in Bools is within 4-9 % of it. **`List` variables have no published
  result.** The evidence is in
  [docs/benchmarks/README.md](https://github.com/spoorendonk/cbls/blob/main/docs/benchmarks/README.md#structured-variables-the-claim-is-currently-unsupported).

## Citing

Cite the version used by its tag or commit:
<https://github.com/spoorendonk/cbls>. The method is ViolationLS: T. O. Davies,
F. Didier and L. Perron, *ViolationLS: Constraint-Based Local Search in CP-SAT*,
CPAIOR 2024.

## License

[MIT](https://github.com/spoorendonk/cbls/blob/main/LICENSE), except [`benchmarks/uc-chped/pedroso/`](https://github.com/spoorendonk/cbls/blob/main/benchmarks/uc-chped/pedroso/README.md),
which is GPL-3.0-or-later as a port of Pedroso et al.'s GPL code. Nothing outside
that directory imports it.
