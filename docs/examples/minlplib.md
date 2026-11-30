# MINLPLib: a nonlinear model from an `.nl` file

[`st_e38`](https://github.com/spoorendonk/cbls/blob/main/benchmarks/instances/minlplib/st_e38.nl)
is MINLPLib's pressure-vessel design problem: four variables, two of them
integer, and a cost that is non-convex in the vessel's radius and length. Its
best known objective, 7197.727149, is proved optimal. An `.nl` file becomes a
model, one variable per column, and is solved as any other (`path` names the
file):

```python
import cbls

converted = cbls.nl_to_model(cbls.read_nl(path))
if not converted.supported:  # an operator cbls does not model
    raise SystemExit("; ".join(converted.skipped_reasons))

result = cbls.solve(converted.model, time_limit=2.0, seed=42, threads=1)
print(result.feasible, result.objective)  # in the model's own sense
print(converted.original_values())  # one value per .nl column
```

The whole programs also verify the point:
[`examples/minlplib.py`](https://github.com/spoorendonk/cbls/blob/main/examples/minlplib.py)
and
[`examples/minlplib.cpp`](https://github.com/spoorendonk/cbls/blob/main/examples/minlplib.cpp).
The test suite runs both.

- A model with `supported` false must not be solved.
- The engine minimises, so for a maximisation model C++'s
  `SearchResult::objective` (in Python `result.search.objective`) is the
  negation of the model's objective on a feasible run
  (`Model::is_maximizing()` tells the sense).
- `feasible` means every constraint holds within 1e-6. `st_e38`'s best known
  objective is proved optimal, so a point clearly below it would mean a
  verification bug, not a record; one feasible within the tolerance can land a
  hair below.

## Run it

From a checkout, with the module installed (`pip install .`) or, in C++, with
the example built:

```sh
python examples/minlplib.py benchmarks/instances/minlplib/st_e38.nl
cmake -B build
cmake --build build --target cbls_example_minlplib
build/cbls_example_minlplib benchmarks/instances/minlplib/st_e38.nl
```

Both solve for 2 s on one thread with seed 42. The solve stops on wall-clock
time, so the digits can differ on a slower machine.

Or with no script, from the [command line](https://github.com/spoorendonk/cbls#command-line),
for people or as one JSON line:

```sh
cbls benchmarks/instances/minlplib/st_e38.nl --time-limit 2 --threads 1 --seed 42 --quiet
cbls benchmarks/instances/minlplib/st_e38.nl --time-limit 2 --threads 1 --seed 42 --format jsonl --quiet
```

This is the `cbls` a pip install provides. The binary of a CMake build reads
`.cbls` files only. The command does not run the programs' verification.

## Where cbls stands

cbls cannot prove optimality. SCIP 10.0.2 reaches the same objective on
`st_e38` and proves it optimal in 0.07 s
([`scip_baseline.csv`](https://github.com/spoorendonk/cbls/blob/main/benchmarks/instances/minlplib/scip_baseline.csv)).
Over Mittelmann's nontrivial MINLPLib roster cbls is behind SCIP: its GM(gap+1)
is **1.676 times SCIP's**, and it finds a feasible point on 169 instances,
against SCIP's 187 of 195. That run gave cbls 16 threads and SCIP one, both for
60 s (#256). The [MINLPLib table](../results.md#minlplib) has the full numbers
and run record, and lists the open instances where cbls improves on MINLPLib's
best known.
