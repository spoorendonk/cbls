<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/logo-dark.svg">
  <img src="docs/figures/logo-light.svg" alt="" height="72">
</picture></p>

# cbls

<!-- docs:start -->
[![Docs](https://img.shields.io/badge/docs-spoorendonk.dk%2Fcbls-b45309)](https://spoorendonk.dk/cbls/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/spoorendonk/cbls/blob/main/LICENSE)

A constraint-based local search engine for small-to-medium mixed
discrete-continuous models whose terms an exact MIP or CP solver cannot take as
written: non-convex, transcendental or discontinuous ones. It implements
ViolationLS (Davies et al., CPAIOR 2024) over an expression DAG, as a C++17
library, a command-line solver and a Python module.

<!-- figure:start -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/method-dark.svg">
  <img alt="Left, a small model as an expression DAG, with the cone one variable move re-evaluates highlighted. Right, the search loop of batches, feasibility checks and kicks." src="docs/figures/method-light.svg" width="760">
</picture>

*Left: a model's expression DAG; moving `y` re-evaluates the amber nodes only. Right: the search loop, with the steps a solve runs only when asked.*
<!-- figure:end -->

## Problem

$$
\begin{aligned}
\min_x\ & f(x) \\
\text{s.t.}\ & g_i(x) \le 0, && i \in I, \\
& h_j(x) = 0, && j \in J, \\
& x_k \in D_k, && k \in K.
\end{aligned}
$$

Each $D_k$ is Bool, Int or Float (a range), List (an ordered sequence of distinct
elements of $\lbrace 0, \dots, n-1 \rbrace$) or Set (a subset of it). $f$, $g_i$
and $h_j$ are expressions over $x$ that need not be convex, smooth or
continuous; a row holds within an absolute $10^{-6}$. Moves keep each $x_k$ in
$D_k$, and the search minimises the weighted violation

$$
V_w(x) = \sum_{i \in I} w_i \max(0, g_i(x)) + \sum_{j \in J} w_j \lvert h_j(x) \rvert + w_0 \max(0, f(x) - F),
$$

with the weights $w$ and the objective bound $F$ of Method's steps 3 and 2, each
term capped at $10^{30}$, as is a NaN. $\log$, $\sqrt{\cdot}$ and fractional
powers add rows $g_i$ that keep their arguments in their domains. A maximised
$f$ is minimised as $-f$.

## Method

The search follows ViolationLS (Davies et al., CPAIOR 2024); new here are Float,
List and Set variables in a nonlinear expression DAG, and an inner solver.

1. **An expression DAG:** a one-variable move re-evaluates only that variable's
   cone, and undoes from a log.
2. **The objective is a row**, $f(x) \le F$: $F = +\infty$ until a feasible point,
   then below the best objective $f^*$, at $f^* - 1$ for an integral $f$, else at
   $f^* - \delta (\lvert f^* \rvert + 1)$ with an adaptive $\delta \in [10^{-6}, 10^{-3}]$.
3. **Batches search:** Feasibility Jump moves one variable, Novelty Jump makes
   compound moves, Structural batches move List and Set variables, each scored by
   $V_w$. The guided-local-search weights start at 1; at a local minimum all decay
   by $\rho \in \lbrace 0.95, 1 \rbrace$ and each violated row's grows by 1; a new best resets them.
4. **An inner solver**, if asked for (`intensify=True`), polishes the Floats at
   each feasible point with Newton steps and line search.
5. **On stagnation the search kicks:** it perturbs, runs large neighbourhood
   search if asked for (`lns=`), or adopts a state from the workers' shared pool.

Details: [method](https://spoorendonk.dk/cbls/method.html). Limits: no bound and
no proof of optimality or infeasibility; tightly coupled equality rows are slow.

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

On UC-CHPED's 3 largest rows the reference is cbls's own final result, so its
gap and primal integral there are measured against itself.

Per-benchmark tables and known issues: [docs/results.md](docs/results.md).

## Usage

### Install

```bash
pip install git+https://github.com/spoorendonk/cbls  # Python 3.12+, CMake, a C++17 compiler, zlib
```

### Command line

```bash
cbls examples/simple.cbls --time-limit 1 --quiet
```

```text
Status:     feasible
Objective:  12.500000
Time:       1.00s (3813630 iterations, stopped on time_limit)
Solution:
  x = 2.50
  y = 2.50
```

The pip-installed `cbls` (also `python -m cbls`) reads `.cbls`, MPS and AMPL
`.nl` files; `cbls --help` lists the options.

### Python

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

That is the figure's model. `cbls.solve` also takes a seed, threads, LNS,
intensification, a callback and a stop token: see [options](https://spoorendonk.dk/cbls/options.html). More models:
[lot sizing and a tour](docs/examples/modelling.md), [MINLPLib](docs/examples/minlplib.md),
[MIPLIB](docs/examples/mip.md), [CVRP](docs/examples/cvrp.md), [unit commitment](docs/uc-chped.md).

### C++

```cmake
# Configure with a build type (-DCMAKE_BUILD_TYPE=Release): unset, cbls compiles unoptimised.
include(FetchContent)
FetchContent_Declare(cbls
    GIT_REPOSITORY https://github.com/spoorendonk/cbls.git
    GIT_TAG main)
FetchContent_MakeAvailable(cbls)
target_link_libraries(my_app PRIVATE cbls::cbls)
```

The API is `<cbls/cbls.h>` and `<cbls/io_nl.h>`: the [C++ reference](docs/cpp.md).

[Quick reference](https://spoorendonk.dk/cbls/quickref.html) · [options](https://spoorendonk.dk/cbls/options.html) ·
[results](https://spoorendonk.dk/cbls/results.html) · [method](https://spoorendonk.dk/cbls/method.html)

## Citing

cbls follows ViolationLS:

```bibtex
@inproceedings{davies2024violationls,
  author    = {Davies, Toby O. and Didier, Fr{\'e}d{\'e}ric and Perron, Laurent},
  title     = {{ViolationLS}: Constraint-Based Local Search in {CP-SAT}},
  booktitle = {Integration of Constraint Programming, Artificial Intelligence, and Operations Research (CPAIOR 2024)},
  series    = {Lecture Notes in Computer Science},
  volume    = {14742},
  pages     = {243--258},
  publisher = {Springer},
  year      = {2024},
  doi       = {10.1007/978-3-031-60597-0_16}
}
```

GitHub's *Cite this repository* reads `CITATION.cff`.

## License

MIT. See [LICENSE](https://github.com/spoorendonk/cbls/blob/main/LICENSE).

`benchmarks/uc-chped/pedroso/` is GPL-3.0-or-later; see [README.md](https://github.com/spoorendonk/cbls/blob/main/benchmarks/uc-chped/pedroso/README.md).
