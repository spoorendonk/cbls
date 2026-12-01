# Benchmark results

What the four sets in [docs/benchmarks/README.md](https://github.com/spoorendonk/cbls/blob/main/docs/benchmarks/README.md)
showed: MIPfeas, MINLPLib, UC-CHPED and CVRP. The run records,
and the per-row tables that were posted, are on the linked issue comments. The
per-row files are not in the repository: they stay with each run's results
directory, and the rows of MIPfeas and of the two SCIP comparisons on MINLPLib
(#256, #306) are only there.

**Read each table at its engine commit.** A search-trajectory change
invalidates every table ([measuring.md](https://github.com/spoorendonk/cbls/blob/main/docs/measuring.md)),
and the engine has moved on since every commit below. Every comparison solver
ran at its own defaults, unless a table says otherwise (Simon, 2026-11-01,
[#87](https://github.com/spoorendonk/cbls/issues/87#issuecomment-6558356494)).

| Set | Compared against | What the table shows |
|---|---|---|
| [MIPfeas](#mipfeas) | CP-SAT at its defaults | CP-SAT is ahead: 175 feasible against cbls's 140 of 211; primal integral 0.168 against 0.390 |
| [MINLPLib](#minlplib) | SCIP 10 at its defaults; MINLPLib's best known | one seed. SCIP is ahead: GM(gap+1) ratio cbls/SCIP 1.68; 169 feasible against 187 of 195 (`02c78ad`, defaults). With #453's opt-in flags (`a4aa557`), tuned on 118 of the 196: on the 78 held-out, ratio 0.88 against the defaults' 1.14, over a larger pool and so not a same-instance comparison, with wins and losses 14 and 20 in both; on all 195, 1.68 and 176 feasible. On open instances, no improvement on MINLPLib's best known stands (#458) |
| [UC-CHPED](#uc-chped) | Pedroso et al. 2014's method ported to SCIP 11; SCIP's exact MINLP | at equal time and threads, cbls has the lowest primal integral on 23 of 24 rows; Pedroso's method ends with the best or tied final gap on 21, cbls alone on the 3 largest, where the reference is its own result. With #452's UC hook, whose flags were tuned on these rows (#473, not held out), cbls is lowest on all 24 and ends best alone on 6 (Pedroso's method: best or tied on 18). The 4 long rows are one cbls seed |
| [CVRP](#cvrp) | - | not run: an example only |

## Known issues

- Benchmark models may be simplified from their source papers, so a gap to a best-known value is not always like for like; UC-CHPED's deviations are in [FIDELITY.md](https://github.com/spoorendonk/cbls/blob/main/benchmarks/uc-chped/FIDELITY.md).
- `Set` variables are expressible, not competitive: on weighted OR-Library set covering the `Set` encoding lands at several times the optimum, the same model in Bools within 4-9 % of it ([evidence](https://github.com/spoorendonk/cbls/blob/main/docs/benchmarks/README.md#structured-variables-the-claim-is-currently-unsupported)).
- `List` variables have no published result: CVRP is an example only ([evidence](https://github.com/spoorendonk/cbls/blob/main/docs/benchmarks/README.md#structured-variables-the-claim-is-currently-unsupported)).

## MIPfeas

CP-SAT is ahead; parity is not reached. Engine `8246efd`, 60 s per instance
and engine, seed 1, cbls on 16 threads pinned to cores 0-15, CP-SAT at its
defaults (presolve on, full portfolio, unpinned, 32 workers started), the 211
instances of `roster.csv` outside the 22 tuning ones. One CP-SAT row counted as
feasible, eilA101-2, ran 191.6 s, 131.6 s past the budget.

| 211 held-out instances, 60 s | cbls | CP-SAT (defaults) |
|---|---|---|
| feasible | 140 | 175 |
| matched the MIPLIB reference | 22 | 87 |
| Primal Integral, shifted geometric mean (lower is better) | **0.390** | **0.168** |
| PI mean / median | 0.948 / 0.750 | 0.605 / 0.172 |
| did not search (MODEL_INVALID / killed) | 0 | 9 / 1 |

- **Feasibility parity** is on the 201 instances where both engines searched:
  the two agree on 151, cbls only finds one on 5, CP-SAT only on 45.
- **The models differ.** CP-SAT solves its presolved model; cbls solves the
  file's rows with activity-based bound tightening
  ([#255, comment 6558313900](https://github.com/spoorendonk/cbls/issues/255#issuecomment-6558313900)) and infinite
  bounds clamped at 1e7 (the README linked below).
- **Record and defects:** [#255, comment 6566503731](https://github.com/spoorendonk/cbls/issues/255#issuecomment-6566503731)
  (2026-11-02), with the full report. 13 defects, none a solution defect: 9
  CP-SAT MODEL_INVALID, 1 CP-SAT kill, 3 CP-SAT traces that collapsed to their
  final objective. 9 cbls rows are `verification_marginal`,
  which the scorer does not count as a defect.
  `comparison.csv` (211 x 2 rows, not committed) has sha256
  `f2e75b74e8878175bc87f242d6a25c7739d4f142e25890319236f6e10a760193`.

The runner and the scoring rules are in
[benchmarks/instances/mipfeas/README.md](https://github.com/spoorendonk/cbls/blob/main/benchmarks/instances/mipfeas/README.md).

## MINLPLib

All runs are 60 s. cbls: seed 1, 16 threads, at `02c78ad` with its defaults or at
`a4aa557` with #453's opt-in flags, as each table says. SCIP, in the first two
sections: 10.0.2 at its defaults, single-threaded, seed 0, 16 solves at once,
reused from the 2026-11-01 run on the same host.
The runner and its rules are in
[benchmarks/instances/minlplib/README.md](https://github.com/spoorendonk/cbls/blob/main/benchmarks/instances/minlplib/README.md).

### cbls against SCIP, Mittelmann's nontrivial roster

Mittelmann's `nontrivial.txt`, 196 instances modelled, 195 counted (`elec50`
out). At the defaults nothing was tuned on this roster; #453's flags were tuned
on part of it (below).

| | cbls `02c78ad`, defaults | cbls `a4aa557`, #453's flags | SCIP |
|---|---|---|---|
| feasible | 169 | 176 | 187 |
| both feasible (GM pool) | 165 | 172 | - |
| GM(gap+1), that pool: cbls / SCIP | 3.6021 / 2.1490 | 4.4372 / 2.6367 | - |
| ratio cbls/SCIP | **1.6762** | **1.6829** | - |
| wins (only cbls) | 27 (4) | 29 (4) | - |
| losses (only SCIP) | 62 (22) | 59 (15) | - |
| ties (within 1 %) | 76 | 84 | - |

- GM = geometric mean of (max(gap to best known, 0) + 1) in percent, over
  instances both solved; a ratio below 1 has cbls ahead. The pool moves with
  what cbls solves, so ratios over different pools are not a same-instance
  comparison.
- cbls is behind on this set, and there is no primal integral: the SCIP shards
  record no trace.
- Records: the defaults [#256, comment 7181284914](https://github.com/spoorendonk/cbls/issues/256#issuecomment-7181284914)
  (its SCIP clock is wall time, [corrected](https://github.com/spoorendonk/cbls/issues/256#issuecomment-7272796753)),
  the flags [#306, comment 7257189574](https://github.com/spoorendonk/cbls/issues/306#issuecomment-7257189574).

### cbls with #453's flags against SCIP, same roster

The flags `--diversify-workers --nlp-polish --nlp-restore --float-jitter 0.5`
are opt-in and off by default, and **were tuned on part of this roster** (#453's
118-instance subset). Only its 78 held-out instances
([split](https://github.com/spoorendonk/cbls/issues/453#issuecomment-7236582115))
were not. Against the defaults at `02c78ad`, over the same SCIP rows. The defaults
were not re-run at `a4aa557`, 15 engine commits later, so engine and flags change
together:

| subset | engine | cbls feasible | SCIP feasible | GM pool | GM cbls | GM SCIP | ratio cbls/SCIP | wins (only) | losses (only) | ties |
|---|---|---|---|---|---|---|---|---|---|---|
| held-out 78 | `a4aa557` + flags | 70 | 73 | 67 | 4.8436 | 5.4988 | **0.8808** | 14 (3) | 20 (6) | 33 |
| held-out 78 | `02c78ad` defaults | 67 | 73 | 64 | 3.7698 | 3.3147 | 1.1373 | 14 (3) | 20 (9) | 30 |
| tuning 118 (117 counted) | `a4aa557` + flags | 106 | 114 | 105 | 4.1960 | 1.6496 | 2.5437 | 15 (1) | 39 (9) | 51 |
| tuning 118 (117 counted) | `02c78ad` defaults | 102 | 114 | 101 | 3.4997 | 1.6329 | 2.1432 | 13 (1) | 42 (13) | 46 |

The GM pool is the both-feasible set, so it moves with what cbls solves, and GM
SCIP moves with it: ratios over different pools are not a same-instance engine
comparison. The extra instances cbls solves tend to have large gaps, which raises
its GM. One seed per side. Record: the
[#306 comment](https://github.com/spoorendonk/cbls/issues/306#issuecomment-7257189574).

### cbls against MINLPLib's best known, open and no-known instances

Engine `02c78ad` defaults, 491 instances modelled, no SCIP solve (the
reference is MINLPLib's primal and dual bound). elec25 and elec50 are counted
here, not claim-excluded. SCIP rechecked every claimed improvement at 1e-6.

| set | no solution | worse than best known | matches | within tolerance | better than best known | not modelled |
|---|---|---|---|---|---|---|
| open (461) | 153 | 240 | 35 | 5 | 9 | 19 |
| no known solution (49) | 49 | - | - | - | - | - |

- **Worse than best known (240):** median 10.0 % above MINLPLib's primal bound.
- **Better than best known (9): none stands.** Five were never claimed as records:
  ex7_3_5 and ex8_5_2 pass MINLPLib's dual bound, so the objective is bought by
  violation inside the 1e-6 tolerance, and kall_ellipsoids_tc02b, sfacloc1_2_90
  and sfacloc1_2_95 improve by at most 0.005 %, which a tolerance can buy. The
  other four, heatexch_gen1, heatexch_gen2, routingdelay_proj and ex8_4_7, were
  withdrawn after a rerun at `--feas-tol 1e-8` (`db51e38a`, 4 threads, seeds 1-3):
  ex8_4_7 and routingdelay_proj are tolerance artefacts, and the rerun's
  heatexch points that beat the best known ride a pole of the formulation and are
  infeasible in exact arithmetic (#440's own two are very likely the same points,
  not checked). On heatexch_gen2, seeds 1 and 3 match the best known
  ([#458, comment 7237439852](https://github.com/spoorendonk/cbls/issues/458#issuecomment-7237439852)).
- **Record:** [#440, comment 7222891355](https://github.com/spoorendonk/cbls/issues/440#issuecomment-7222891355)
  (2026-11-27; its reading of the improvements is [withdrawn](https://github.com/spoorendonk/cbls/issues/440#issuecomment-7237440626)),
  the 510 per-instance rows in [comment 7222893856](https://github.com/spoorendonk/cbls/issues/440#issuecomment-7222893856),
  the roster and launch in [comment 7181378504](https://github.com/spoorendonk/cbls/issues/440#issuecomment-7181378504),
  a planned suspend it does not count in [comment 7185746943](https://github.com/spoorendonk/cbls/issues/440#issuecomment-7185746943).

## UC-CHPED

Pedroso et al. 2014's unit-commitment instances with the valve-point cost
`|d·sin(e·(Pmin−P))|`. The model, its fidelity audit and the SCIP references
are in [docs/benchmarks/uc-chped/README.md](https://github.com/spoorendonk/cbls/blob/main/docs/benchmarks/uc-chped/README.md),
[benchmarks/uc-chped/FIDELITY.md](https://github.com/spoorendonk/cbls/blob/main/benchmarks/uc-chped/FIDELITY.md) and
[benchmarks/uc-chped/pedroso/README.md](https://github.com/spoorendonk/cbls/blob/main/benchmarks/uc-chped/pedroso/README.md).

The source's demand row is an equality, and every section below but the last
two solves it as one (cbls with `--demand-equality`). #441's and #257's have cbls on
`demand >=`, a relaxation that could lower the optimum (FIDELITY.md, section
1.4), while their SCIP references keep the `=`.

| 24 rows, 16 threads, equal wall budget per horizon (10-600 s) | cbls | cbls with the UC hook | pwl (Pedroso's method) | exact (SCIP MINLP) |
|---|---|---|---|---|
| lowest primal integral, #442 | 23 | - | 1 | 0 |
| best or tied final gap, #442 | 3 alone, 3 tied | - | 21, 3 of them tied | 3 tied |
| lowest primal integral, #473 | - | 24 | 0 | 0 |
| best or tied final gap, #473 | - | 6 alone, 3 tied | 18, 3 of them tied | 3 tied |

### cbls against SCIP at equal time and threads

#442: cbls engine `2eb27278`, seeds 1, 2 and 42; **the 4 long rows (T=48 and
T=168, 600 s) are one seed, 42**. `pwl` and `exact` run on SCIP 11 preview
(`124040dbc`, through `cbls_scip_traj`), one run each, at 16 threads for all
three arms; SCIP's own concurrent default is 10 (Simon,
[comment 7220251785](https://github.com/spoorendonk/cbls/issues/442#issuecomment-7220251785)).
cbls has the lowest primal integral on all but ucp40 T=3, where pwl's 0.0210 is
below cbls's median 0.0214 and inside its seed range. By final gap pwl is best or
tied on 21 rows, and cbls alone on the 3 largest (ucp100 T=168, ucp200 T=48 and
T=168). There the reference is cbls's own final result, so both its primal integral and its gap are measured
against itself; against the best known UBs it ends 7.3-7.8 % above.
On the two ucp200 long rows cbls alone has an in-budget incumbent. pwl's LB is 0
on the 3 long rows with a record, and it is not a bound. Both counts pool
one-seed long rows with three-seed short rows.

Records: the 20 short rows in [#442, comment 7227877261](https://github.com/spoorendonk/cbls/issues/442#issuecomment-7227877261)
(the corrected table, replacing [comment 7225825260](https://github.com/spoorendonk/cbls/issues/442#issuecomment-7225825260)),
the long rows in [comment 7237031246](https://github.com/spoorendonk/cbls/issues/442#issuecomment-7237031246), their
[corrections](https://github.com/spoorendonk/cbls/issues/442#issuecomment-7272796343).

### cbls with the UC hook against SCIP at equal time and threads

#473: cbls rerun with #452's UC hook on, at engine `037743a9`, with #457's flags
less the since-deleted `--uc-share`; `pwl` and `exact` are #442's runs.
The hook is a problem-specific inner solver written for unit commitment (#445),
so this measures cbls plus UC code; #442's cbls is the generic search.
**Not held out:** #445 chose the flags on these rows and budgets.

The hook build has the lowest primal integral on all 24 rows. By final gap it
is best alone on 6 (`ucp13` T=6/12/24 and the 3 largest; on the 3 largest the
reference is the hook build's own result), and pwl is best or tied on 18.
On the 15 rows where pwl alone ends best, the hook's median final gap is
0.09-0.87 %, against 0.96-6.04 % for #442's cbls. The reference moved on the
6 rows where the hook is best alone, so #442's cbls, pwl and exact cells there are re-scored and differ from
#442's table. Against the best known UBs the hook ends 1.07-1.39 % above on
the 3 largest. The 4 long rows are again one seed, 42.

Record: [#473, comment 7257162734](https://github.com/spoorendonk/cbls/issues/473#issuecomment-7257162734)
(2026-11-29).

### Best known bounds

#443's bounds come from dedicated methods run on 2026-11-26 around stock SCIP 10,
not from a timed comparison. Five rows are closed to SCIP's tolerance (ucp13
T=1, 3, 6 and ucp40 T=1, 3); the other 19 end with gaps of 0.007-0.12 %,
widest on ucp13 T=24. Record and per-row table:
[#443, comment 7192831491](https://github.com/spoorendonk/cbls/issues/443#issuecomment-7192831491),
corrected on where its code is [archived](https://github.com/spoorendonk/cbls/issues/443#issuecomment-7192840644), and
with two rows it [missed](https://github.com/spoorendonk/cbls/issues/443#issuecomment-7272797092) in
its list of weaker-than-`pwl` LBs.

### cbls against the best known bounds

Gap = 100 · (cbls − bound) / bound. #442's short-row medians are the posted
one-decimal ones, so a gap below 0.005 % is not resolved; the hook's are from the run CSVs at
full precision. cbls's median is over seeds 1,
2 and 42 for the short rows; the 4 long rows are seed 42 alone. #442's cbls is 0.00 % above the best known UB on ucp13 T=1 and T=3 and
ucp40 T=1, 0.36-0.69 % on ucp13 T=6 to T=24, 1.05-2.60 % on ucp40 T=3 to T=24,
1.28-6.45 % on ucp100 and ucp200 up to T=24, and 6.38-7.76 % on the 4 long rows.
The UC hook's, in the same groups, are 0.00 %, 0.00-0.01 % (0.01 % below on
T=24), 0.19-0.53 %, 0.24-0.90 % and 0.80-1.39 %, on flags tuned on these rows.
On `ucp13` T=24 all three hook seeds end below #443's best known UB;
`check_solutions.py` passes all three.

Records: the computed table on [#442, comment 7272796343](https://github.com/spoorendonk/cbls/issues/442#issuecomment-7272796343),
the hook's on [#473, comment 7257162734](https://github.com/spoorendonk/cbls/issues/473#issuecomment-7257162734).

### SCIP references at one hour (cbls on `>=`)

#441: SCIP at Pedroso's one-hour budget, run for 3600 s on one thread. The
cbls column is #257's seeds 1, 2 and 3 (`02c78ad`, 16 threads, 10-600 s) on
`demand >=`, and SCIP 10.0 ran at `87eb3390`, so this is not an
equal-time comparison. cbls matches the three proven optima. Its medians are
0.57-7.19 % above the best SCIP UB on every other row except ucp200 T=168, where
it is 2.53 % below pwl's one-iteration UB. `exact` proves optimality on the 3 smallest rows only
and crashes, reproduced, on 6 of the 14 constructed rows; `pwl`'s LB is not a
bound on ucp40, ucp100 and ucp200. Record: [#441, comment 7177744991](https://github.com/spoorendonk/cbls/issues/441#issuecomment-7177744991)
(2026-11-25).

### cbls against Pedroso's published bounds (cbls on `>=`)

#257: engine `02c78ad`, seeds 1, 2 and 3, 16 threads, 10-600 s, on
`demand >=` (72 of 72 runs feasible and verified). ucp13 and ucp40 have
published bounds, pinned in `data.py` as integers, so five runs land below a
rounded LB; ucp100 and ucp200 have none. Superseded for the `=` model by
the tables above. Record: [#257, comment 7172717156](https://github.com/spoorendonk/cbls/issues/257#issuecomment-7172717156)
(2026-11-25).

## CVRP

CVRP is an example only. The full CVRPLIB campaign
([#204](https://github.com/spoorendonk/cbls/issues/204)) has not been run, so
there is no CVRP table, no benchmark run and no `List` result. A 5-instance
pipeline smoke at `3e54d34` ([#204, comment 6506019842](https://github.com/spoorendonk/cbls/issues/204#issuecomment-6506019842))
is a check, not a result.

## Reproduce

```bash
# README results table
.venv/bin/python benchmarks/readme_results.py --write README.md
```
