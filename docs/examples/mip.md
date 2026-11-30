# MIP: a feasible point of a MIPLIB `.mps.gz` file

[`neos5`](https://github.com/spoorendonk/cbls/blob/main/benchmarks/instances/miplib-fj/neos5.mps.gz)
from MIPLIB 2017 has 63 columns, 63 rows and a minimised objective whose
optimum is 15. An MPS file becomes a model with one variable per column and one
linear constraint per row (two for a range row); `path` names the file:

```python
import cbls

problem = cbls.read_mps(path)  # .mps or .mps.gz
converted = cbls.mps_to_model(problem)

result = cbls.solve(converted.model, time_limit=2.0, seed=42, threads=1)
print(result.feasible, result.objective)  # the MPS objective, minimised
print(converted.original_values())  # one value per MPS column
```

The whole programs also verify the point:
[`examples/mip.py`](https://github.com/spoorendonk/cbls/blob/main/examples/mip.py)
and
[`examples/mip.cpp`](https://github.com/spoorendonk/cbls/blob/main/examples/mip.cpp).
The test suite runs both.

- cbls variables need finite bounds: an infinite one is derived from the rows
  where it can be, else clamped to 1e9, which can cut off solutions.
  `n_clamped_columns` counts the columns clamped.
- `mps_to_model` rejects `OBJSENSE MAX` with an error; negate the costs to
  maximise.
- `feasible` means every row and bound holds within 1e-6. It says nothing about
  optimality, which cbls cannot prove.

## Run it

From a checkout, with the module installed (`pip install .`) or, in C++, with
the example built:

```sh
python examples/mip.py benchmarks/instances/miplib-fj/neos5.mps.gz
cmake -B build
cmake --build build --target cbls_example_mip
build/cbls_example_mip benchmarks/instances/miplib-fj/neos5.mps.gz
```

Both solve for 2 s on one thread with seed 42. The solve stops on wall-clock
time, so the point can differ from run to run, or on a slower machine.

Or with no script, from the [command line](https://github.com/spoorendonk/cbls#command-line),
for people or as one JSON line:

```sh
cbls benchmarks/instances/miplib-fj/neos5.mps.gz --time-limit 2 --threads 1 --seed 42 --quiet
cbls benchmarks/instances/miplib-fj/neos5.mps.gz --time-limit 2 --threads 1 --seed 42 --format jsonl --quiet
```

The JSON line's columns are sorted as text (`d1`, `d10`, `d11`, ...). This is
the `cbls` a pip install provides. The binary of a CMake build reads
`.cbls` files only. The command does not run the programs' verification.

## Where cbls stands

For a model whose faithful form is a MILP, a MIP solver is the right tool. On
the MIPfeas roster, 211 held-out MIPLIB instances for 60 s, CP-SAT at its
defaults is ahead of cbls: it finds a feasible point on **175**, against cbls's
**140**, and its primal integral (shifted geometric mean, lower is better) is
**0.168**, against cbls's **0.390**. CP-SAT's `fj` and `ls` workers run the same
algorithm as cbls, but at its defaults CP-SAT also brings presolve and its full
portfolio, so the table compares the tools as shipped. It is no case for cbls on
MILPs (#255). The [MIPfeas table](../results.md#mipfeas) links the full report
and run record. cbls's case is the terms a MILP cannot state: see the
[MINLPLib example](minlplib.md).
