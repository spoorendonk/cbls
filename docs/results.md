# Results

## Known issues

- Benchmark models can be simplified from their source papers, so a gap to a best-known value is not always like for like; UC-CHPED's deviations are in [FIDELITY.md](https://github.com/spoorendonk/cbls/blob/main/benchmarks/uc-chped/FIDELITY.md).
- `Set` variables are expressible, not competitive: on weighted OR-Library set covering the `Set` encoding lands at 3.4-5.1 times the optimum, the same model in Bools within 4-9 % of it ([evidence](https://github.com/spoorendonk/cbls/blob/main/docs/benchmarks/README.md#structured-variables)).
- `List` variables have no published result: CVRP is an example only.

Every comparison solver runs at its own defaults. The metrics (primal integral,
GM(gap+1), wins, losses and ties) are defined under the
[README's results table](index.md#results). Per-instance rows are committed
under `benchmarks/instances/<benchmark>/`.

## MIPfeas

Run 2026-11-02: 211 held-out MIPLIB instances (`roster.csv` less 22 tuning
ones), 60 s each; cbls seed 1 on 16 threads; CP-SAT (OR-Tools 9.15.6755) at its
defaults, 32 workers, on its presolved model. Rows:
[`benchmarks/instances/mipfeas/comparison.csv`](https://github.com/spoorendonk/cbls/blob/main/benchmarks/instances/mipfeas/comparison.csv).

| Solver | Feasible | Matched the MIPLIB reference | Primal integral, SGM | Primal integral, mean / median | Did not search |
|---|---|---|---|---|---|
| cbls | 140 | 22 | 0.390 | 0.948 / 0.750 | **0** |
| CP-SAT | **175** | **87** | **0.168** | **0.605 / 0.172** | 10 |

## MINLPLib

Mittelmann's nontrivial roster, 195 instances counted, 60 s each. cbls seed 1
on 16 threads, at its defaults (run 2026-11-26) and with the opt-in flags
`--diversify-workers --nlp-polish --nlp-restore --float-jitter 0.5` (run
2026-11-29), which were chosen on 118 of these instances. SCIP 10.0.2 at its
defaults, single-threaded, run 2026-11-01. The pool is the instances both solve,
so it differs between the two cbls rows. Rows of the defaults run:
[`benchmarks/instances/minlplib/nontrivial/`](https://github.com/spoorendonk/cbls/tree/main/benchmarks/instances/minlplib/nontrivial).

| Solver | Feasible | Pool | GM(gap+1) cbls / SCIP | Ratio cbls/SCIP | Wins (only cbls) | Losses (only SCIP) | Ties |
|---|---|---|---|---|---|---|---|
| cbls, defaults | 169 | 165 | 3.60 / 2.15 | **1.676** | 27 (4) | 62 (22) | 76 |
| cbls, opt-in flags | 176 | 172 | 4.44 / 2.64 | 1.683 | **29 (4)** | **59 (15)** | 84 |
| SCIP | **187** | - | - | - | - | - | - |

## UC-CHPED

Run 2026-11-28: the 24 rows of [the application page](uc-chped.md), demand as
the source's equality, an equal wall budget per horizon (10-600 s), 16 threads
for every method. cbls is the median of seeds 1, 2 and 42, one seed on the 4
rows of 48 and 168 periods; Pedroso et al.'s method (`pwl`) and SCIP's MINLP
(`exact`) run once each on SCIP 11.0.0 preview. Final gaps within 0.01 % tie.
Rows:
[`benchmarks/instances/uc-chped/equal-time/primal_integral.csv`](https://github.com/spoorendonk/cbls/blob/main/benchmarks/instances/uc-chped/equal-time/primal_integral.csv).

| Method | Lowest primal integral (of 24) | Best or tied final gap (of 24) |
|---|---|---|
| cbls | **23** | 6, 3 of them alone |
| Pedroso's method (`pwl`) | 1 | **21**, 3 of them tied |
| SCIP's MINLP (`exact`) | 0 | 3, all tied |

- On the 3 largest rows the reference is cbls's own final result; there it ends
  7.3-7.8 % above the best upper bound known.
- With the problem-specific UC hook, on flags chosen on these rows (run
  2026-11-29), cbls has the lowest primal integral on all 24 rows and the best
  final gap alone on 6; Pedroso's method is best or tied on 18.

## Reproduce

```bash
# README results table
.venv/bin/python benchmarks/readme_results.py --write README.md
```
