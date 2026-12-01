# CBLS

[![Documentation](https://img.shields.io/badge/docs-spoorendonk.dk%2Fcbls-b45309)](https://spoorendonk.dk/cbls/)

<!-- badges:end (docs/index.md starts here) -->

A constraint-based local search engine for small-to-medium mixed
discrete-continuous models whose terms an exact MIP or CP solver cannot take as
written: non-convex, transcendental or discontinuous ones. It implements
ViolationLS (Davies et al., CPAIOR 2024) over an expression DAG, as a C++17
library, a command-line solver and a Python module.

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
   variables. Each row has a guided-local-search weight, raised on the rows
   still violated when the search is stuck in a local minimum.
4. **An inner solver polishes the continuous variables** at each feasible point,
   with Newton steps and line search, if asked for (`intensify=True`).
5. **On stagnation** the search kicks: it perturbs, runs large neighbourhood
   search if asked for (`lns=`), or, with several threads, adopts a state from
   the pool the workers share.

There is no temperature and no Metropolis acceptance, and no bound or proof of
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

A permutation as one `List` variable, the shortest closed tour of 12 points (it
needs NumPy, which cbls does not install: `pip install numpy`):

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
`mps_to_model(read_mps(path))` and `nl_to_model(read_nl(path))`, whose results
carry the model as `.model`.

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

<!-- results:begin -->
| Benchmark | Compared against | cbls | Comparator | Reading |
|---|---|---|---|---|
| MIPfeas: 211 MIPLIB instances, 60 s | CP-SAT (OR-Tools 9.15.6755) at its defaults | 140 feasible, primal integral 0.390 | 175 feasible, primal integral 0.168 | CP-SAT ahead |
| MINLPLib: 195 nontrivial instances, 60 s | SCIP 10.0.2 at its defaults | 169 feasible, GM(gap+1) 3.60 | 187 feasible, GM(gap+1) 2.15 | SCIP ahead: ratio 1.68, cbls wins/losses/ties 27/62/76 over the 165 in the pool |
| UC-CHPED: 24 unit-commitment rows, 10-600 s | Pedroso et al. 2014's method on SCIP 11.0.0 preview; SCIP's MINLP | lowest primal integral on 23 of 24, best or tied final gap (to 0.01 %) on 6 of 24 | Pedroso's method: lowest primal integral on 1 of 24, best or tied final gap on 21 of 24; SCIP's MINLP: 0 and 3 of 24 | cbls first to good solutions, Pedroso's method ends better |

- MIPfeas, run 2026-11-02: cbls on 16 threads, one run per instance; CP-SAT started 32 workers.
- MINLPLib: cbls run 2026-11-26, on 16 threads, one run per instance; SCIP's rows run 2026-11-01,
  single-threaded, 16 solves at once.
- UC-CHPED, run 2026-11-28: every arm on 16 threads; cbls the median of 3 seeds on 20 rows, one seed
  on 4 rows.
- Primal integral: the gap to the best solution known, integrated over the time limit and divided by
  it; 0 (the best known from the start) to 2 (never feasible), lower is better. MIPfeas gives its
  geometric mean, shifted by 0.001.
- GM(gap+1): the geometric mean of 1 + the percent gap to MINLPLib's best known, a negative gap
  counting as 0, over the pool: the instances both solve that have a finite best known. The ratio
  cbls/SCIP is below 1 when cbls is ahead. A side wins an instance when the other's gap+1 is more
  than 1 % larger; otherwise a tie.
- Claim: cbls is behind the exact solvers on MIPLIB and MINLPLib at 60 s; on the non-convex
  unit-commitment rows it has the lowest primal integral on 23 of 24.
<!-- results:end -->

Three benchmarks carry a comparison. Each comparison solver ran at its own
defaults, unless a table says otherwise (UC-CHPED's SCIP ran on 16 threads). The
summary tables, with their engine commits and caveats, are in
[docs/results.md](docs/results.md); what each benchmark may claim is in
[docs/benchmarks/README.md](https://github.com/spoorendonk/cbls/blob/main/docs/benchmarks/README.md).

- **MIPfeas:** CP-SAT is ahead. On 211 held-out MIPLIB instances at 60 s, it
  finds a feasible point on 175 against cbls's 140, at a primal integral of 0.168
  against 0.390 (engine `8246efd`, since moved on).
- **MINLPLib:** SCIP, single-threaded, is ahead overall of cbls on 16 threads, at
  60 s and one seed. Over all 195 of Mittelmann's nontrivial instances counted,
  cbls's GM(gap+1) is 1.68 times SCIP's and it solves 169 against 187 (engine
  `02c78ad`, defaults); with #453's opt-in flags (`a4aa557`), tuning
  instances included, the ratio is 1.68 and it solves 176. On the 78 held out from tuning those flags the ratio is
  0.88 (below 1, cbls ahead), against 1.14 at the defaults, but the two are not a
  same-instance comparison: each ratio is over the instances both solve, and the
  flags' pool is larger. Instance by instance cbls still trails there: it wins 14
  and loses 20, and finds a feasible point on 70 against 73. On MINLPLib's open
  instances (engine `02c78ad`) no improvement on the best known stands: the
  candidates were tolerance or formulation artefacts (#458).
- **UC-CHPED** (Pedroso et al. 2014): at equal time and threads, cbls has the
  lowest primal integral on 23 of 24 rows. Pedroso et al.'s method ported to SCIP
  has the best or tied final gap on 21, and cbls alone on the 3 largest, where
  the reference is cbls's own result. cbls ends 0-6.5 % above the best known
  bounds on the 20 short rows and 6.4-7.8 % on the 4 long ones (engine
  `2eb27278`). With #452's UC hook, whose flags were tuned on these rows (not
  held out), it has the lowest primal integral on all 24 and ends best alone on
  6; on the 3 largest it ends 1.1-1.4 % above the best known bounds (engine
  `037743a9`; [docs/uc-chped.md](docs/uc-chped.md#results)). In both, the long
  rows are one cbls seed, the rest three.
- **CVRP** is an example only: **no benchmark run**, and no `List` result.

## Known limitations

- Local search: no LP relaxation, no cutting planes, so no bound and no proof of
  optimality or infeasibility.
- Tightly coupled equality rows are slow to satisfy with single-variable jumps.
- Benchmark models may be simplified relative to their source papers, so a gap to
  a best-known value is not always like for like. UC-CHPED's deviations are in
  [FIDELITY.md](https://github.com/spoorendonk/cbls/blob/main/benchmarks/uc-chped/FIDELITY.md).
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
