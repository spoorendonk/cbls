# Benchmarks: running, scoring, extending

How the benchmarks under `benchmarks/` are laid out, run, scored, extended and
retired. What the published ones compare, and their tables, are on the site:
`docs/results.md` (its **Reproduce** block has the rerun commands) and
`docs/uc-chped.md`. The comparison rules are CLAUDE.md's **Benchmarks**, the
measurement rules `dev/measuring.md`. Runners and drivers list their flags
under `--help`, and each Python module's docstring states its refusals; this
note covers what neither says.

## Layout

| Benchmark | Runner | Driver | Scorer | Reference solver |
|---|---|---|---|---|
| MIPfeas | `cbls_mipfeas` | `mipfeas/run_benchmark.py` | `mipfeas/primal_integral.py` | `mipfeas/cpsat_solve.py` (CP-SAT) |
| MINLPLib | `cbls_minlplib` | `minlplib/run_benchmark.py`, `minlplib/scip_shards.py` | `minlplib/gm_ratio.py` | `minlplib/reference_solve.py` (SCIP) |
| UC-CHPED | `cbls_uc_chped` | none | `uc-chped/score.py` | `uc-chped/pedroso/ucp_valve_scip.py` (SCIP) |
| setcover | `cbls_setcover` | none | the runner | none: optima proven |
| CVRP | `cbls_cvrp` | `cvrp/run_benchmark.py` | `cvrp/score.py` | `cvrp/reference_solve.py` (PyVRP), `cvrp/ortools_solve.py` |

- `benchmarks/<name>/`: the runner (`<name>.cpp`), the model builder
  (`*_model.h`), a verifier (`verify_*.h`) and, where instances are not read
  from files, `data.h`. Every runner is a target in the root `CMakeLists.txt`.
- `benchmarks/instances/<name>/`: the instances or their downloader, the
  pinned reference values, and the committed result rows.
- `benchmarks/common/`: shared runner headers, the drivers' Python package,
  and the SCIP trajectory driver.
- `benchmarks/readme_results.py` renders the README's results table, the
  four blocks of `docs/results.md` (the metrics, then one per benchmark,
  UC-CHPED's with and without its hook) and the UC page's two per-row tables
  (without and with the hook) and its with-and-without comparison from the
  committed rows. Each row set has a `readme_run.json` (run date, engine
  commit, hardware, sha256 of every file read). `--check` runs in the gate
  (`tests/python/test_readme_results.py`); `--write` regenerates.

## Benchmark priority

A benchmark carries a comparative claim on one of two grounds: its model has
terms CP-SAT cannot express (transcendental or non-convex over continuous
variables), or the baseline runs the same algorithm on the same formulation.
MIPfeas is the second (CP-SAT's `fj` and `ls` workers are ViolationLS);
MINLPLib and UC-CHPED are the first. Nothing else is comparative: setcover and
CVRP are worked examples of the structured types. Every comparison solver runs
at its own defaults ([#87]; Simon, 2026-11-01).

## Shared runner code

`benchmarks/common/` is not a benchmark. Its C++ headers:

- `runner_args.h`: the flag-value policy over the parse rule in
  `include/cbls/arg_parse.h` (a bad value exits 2); `ArgCursor`, under which a
  value flag matches only when a value follows it; `parse_thread_count`;
  `same_file`, the published-table guard's path comparison. setcover keeps its
  own parser (one call spans a Set and a Bool model).
- `published_guard.h`: `check_published_write`, the refusals minlplib and
  uc-chped share before writing a published `comparison.csv` or
  `anytime_trace.csv`.
- `runner_io.h`: `peak_rss_kib`, `seconds_since`, and the temp-then-rename
  writes every published table goes through.
- `search_config_flags.h`: the per-arm search flags ([#136]), their parse,
  validation and application, and the `search_config` cell every row carries.

`search_config_flags.h` enforces two rules: a flag whose field the engine
ignores must not ship, and a non-default arm never writes a published table
(`first_non_default_search_flag`; mipfeas's scorer refuses such a table
itself). Each flag belongs to a family (common, scalar, structural,
neighbour; [#198]); a runner declares the families its models can use and
refuses the rest, so a scalar runner's cell stays byte-identical to its
committed tables. Every flag has a behavioural probe in
`tests/test_bench_flags.cpp`: add one with a new flag, and check it fails when
the apply step is neutered. The headers have no CMake target; a runner reaches
them through `target_include_directories(<target> PRIVATE
${CMAKE_CURRENT_SOURCE_DIR})`, as `cbls_tests` does.

The Python package is the drivers' mechanics: processes, plans and the
`wallclock_lock` that keeps two timed drivers apart (`jobs.py`), kill-safe
records (`records.py`), provenance, pins, fetch, statistics, and the primal
integral MIPfeas, MINLPLib and UC-CHPED score with (`primal_integral.py`). No
resume rule or record shape lives there; those differ per benchmark.
`tests/python/test_benchmark_common.py` pins the mechanics, each driver's
test its use of them.

### SCIP trajectory driver

`cbls_scip_traj` (`benchmarks/common/scip_driver/`) solves one CIP file on a
pinned, unreleased SCIP 11 (the commit in `SCIP_COMMIT`) at its defaults and
logs every incumbent against `CLOCK_MONOTONIC`, so SCIP can be scored by
primal integral ([#442], [#444]). PySCIPOpt cannot drive SCIP 11, so the wheel
writes the model and this binary solves it; `ucp_valve_scip.py --backend
driver` is the caller. Above one thread it runs SCIP's concurrent mode, and a
`--partial-sol` start is first completed by an auxiliary SCIP's
`completesol`. It refuses a libscip whose git hash is not a prefix of
`SCIP_COMMIT`.

```sh
xk lock -- nice -n 19 taskset -c 0-3 benchmarks/common/scip_driver/build_scip.sh PREFIX
cmake -B build -DCBLS_SCIP_DIR=PREFIX
xk lock -- taskset -c 0-3 cmake --build build --target cbls_scip_traj -j4
```

`build_scip.sh` pins SoPlex, Ipopt, MUMPS and METIS by sha256.
`CBLS_SCIP_DIR` is empty by default, so the gate builds no driver; a build
directory keeps the first prefix it was given. A concurrent run can overrun
its limit by the copies' setup, so a caller clips the trajectory at its
deadline.

## Adding a benchmark

1. Plan on the benchmark's issue against `dev/architecture.md`.
2. Instances: a download or generation script in `benchmarks/instances/<name>/`
   that pins what it fetches (`common/pins.py`) and verifies offline.
3. A reference solver in `benchmarks/<name>/`, SCIP unless it cannot state the
   formulation.
4. Reference values from papers or the library, derived once and pinned.
5. Model, runner and Catch2 tests (`tests/test_<name>.cpp`), every target in
   the root `CMakeLists.txt`. New ops, moves or hooks go in `include/cbls/` and
   `src/`, never in the benchmark.
6. Verify every solution independently of the engine, and record engine
   commit, seed, budget, tolerance and `search_config` on every row.
7. Fit parameters on a tuning roster and report on the rest (MIPfeas's
   `tuned.txt`, MINLPLib's `heldout/`, CVRP's `dev.csv`).

## Retiring a benchmark

- Find every issue that points at it: grep open issue bodies for the epic
  number and the benchmark's name (sub-issue lists miss body links), and the
  tree for hard-coded test counts.
- Close its sub-issues as not planned, the epic as completed. `gh issue close
  --reason` does nothing on a closed issue; use `gh api --method PATCH
  /repos/:owner/:repo/issues/<num> -f state=closed -f state_reason=not_planned`.
- Edit, do not close, a live issue that only cites the retired code.

## MIPfeas

cbls against CP-SAT at its defaults on [MIPfeas][mipfeas], the MIPLIB 2017
benchmark set less its infeasible instances. `download.py` derives the roster
as `benchmark-v2.test` (240) less the names `miplib2017-v36.solu` tags
`=inf=`, asserts 233, and fails if a MIPLIB revision moves either input.

`benchmarks/instances/mipfeas/` holds `roster.csv` (233, each with its
reference value and `reference_kind`, `opt` or `best`), `smoke.csv` (11, for
wiring checks), the `.solu` file, `references.csv` (pins of those three),
`manifest.csv` (a pin per instance), `tuned.txt` (the 22 roster instances
settings were tuned on), the published rows (`comparison.csv`,
`readme_run.json`), and the instance lists of past studies. The `*.mps.gz`
files are gitignored.

**Preconditions** ([#137]), each run by the driver before its first job:
`download.py --verify` checks every pin offline (moving one takes
`--update-references` or `--update-manifest`), and `cpsat_solve.py
--preflight` asserts on a tiny in-memory model the CP-SAT behaviour and log
format the harness parses. `pyproject.toml` bounds `ortools` to the checked
range: raise it by running the preflight. `run_record.json` records machine,
concurrency, versions and pins per invocation. `--skip-preconditions` makes a
run unpublishable. `engine_commit` is HEAD only for `build/cbls_mipfeas`;
another `--cbls-bin` is recorded by content hash unless `--engine-commit`
names it ([#158]).

**Verification.** Both runners write the solution of every run they call
feasible; `verify_solution.py` re-reads the original `.mps.gz` with SCIP,
which neither engine uses as its reader, and checks it. Each tolerance is
`absolute + relative * scale` (constants of `verify_solution.py`, recorded in
every verdict):

| Check | Violation | Tolerance |
|---|---|---|
| row activity | `max(0, lower - a.x, a.x - upper)` | `1e-6 + 1e-9 * row_scale` |
| variable bound | `max(0, lower - x, x - upper)` | `1e-6 + 1e-9 * \|bound\|` |
| integrality | `\|x - round(x)\|` | `1e-6` |
| objective | `\|reported - (c.x + offset)\|` | `1e-6 + 1e-6 * \|objective\|` |

`row_scale` is `max(|lower|, |upper|, sum |a_ij x_j|)` over finite sides. The
absolute terms are the engine's tolerance; the objective's relative term is
the runner's own drift gate. Rows and integrality are judged on the unrounded
point. At or below the tolerance passes; reaching 10 % of it is still `pass`,
flagged `verification_marginal=1`. Only `pass` publishes: a `fail` or `error`
row has no objective and no primal integral, stays out of the aggregates, and
makes driver and scorer exit non-zero. `--no-verify` and the scorer's
`--allow-unverified` make a table unpublishable.

**Model-shape cross-check.** Variable counts of cbls, CP-SAT and SCIP must
agree exactly. Constraint counts may differ only by the free `N` rows after
the first, which OR-Tools' `ModelBuilder` keeps and cbls and SCIP drop
(`n_free_cons`). Anything else is flagged.

**Scoring.** The primal integral of the penalty the benchmark's own
`create_primalintegral.py` computes ([#506]):
`p(t) = round((x(t) - x*) / max(|x(t)|, |x*|, 1), 6)`, 2 while infeasible, 1
across a sign flip, and 2 for the whole run when an incumbent is better than the
reference; averaged over the budget, ranked by shifted geometric mean (shift
0.001). The script's 2 for a run that stops early above the reference is not
applied. MINLPLib and UC-CHPED keep the relative gap without the floor
(`common/primal_integral.py` says why). The committed `comparison.csv` and
`smoke_comparison.csv` predate this: they are scored with that relative gap,
and the first is rescored once its run's traces are at hand ([#506]).
`primal_integral.py` writes the table and a report beside it (defects,
feasibility parity, shape check, trace health, time, machine record). A
roster short of 233 is labelled a wiring check. The published table scores
the full roster with `--held-out tuned.txt`, which drops the 22 itself and
refuses unless `--roster` holds all 233 ([#255]). `--cpsat-ls-results-dir`
adds a CP-SAT `fj` + `ls` arm ([#321]).

**Conventions.** cbls runs with Novelty Jump on, and a column no constraint
bounds after activity-based propagation falls back to `1e7` (`--inf-clamp`,
[#120]). CP-SAT does not clamp, so the clamp is a cbls-side restriction: it
can lose solutions, never invent them, and `n_clamped_bounds` shows where it
binds. A finite bound, declared or derived, is never narrowed;
`--no-propagate-bounds` is an A/B arm, not a configuration to publish.
cbls's clock starts inside `solve()`, CP-SAT's includes its presolve:
`setup_seconds` records the difference per row ([#139]), and
`threads_used`, `driver_wall_seconds`, `driver_cpu_seconds` and
`cpu_wall_ratio` what each solve used ([#285]). On stagnation CP-SAT restarts
its LS states and cbls kicks from its incumbent, so "the same algorithm" holds
for the jump and the weighting only ([#234]).

**Threads and memory.** At CP-SAT's defaults the driver runs one job at a
time. `--mem-limit-gb` is a per-job `ulimit -v` blind to `--cbls-threads`:
size a run as one worker plus N per-worker constants, and confirm the cap on
the target machine. A row with `workers_completed < threads` is refused by the
scorer and retried on resume up to `MAX_WORKER_LOSS_ATTEMPTS` times ([#170]).
A results directory holds one thread count. The driver allows
`TIMEOUT_SLACK_SECONDS` past the budget: model build and search
initialisation are not deadlined.

## MINLPLib

cbls against SCIP on non-convex MINLP, which CP-SAT cannot express. Instances
are [MINLPLib][minlplib]'s text NL files, bounds its catalogue
`instancedata.csv`. Three rosters live in `benchmarks/instances/minlplib/`:

- `nontrivial/`, the published one ([#256]): the 200 names of Mittelmann's
  [`nontrivial.txt`][nontrivial] (the SCIP 8 paper's MINLP set) against
  MINLPLib's 2026-11-01 NL archive. It commits `bounds.csv` (196 modelled),
  the cbls and SCIP rows, both run stamps and `readme_run.json`; the `.nl`
  files are downloaded. Nothing was tuned on it.
- `bounds.csv` with its `.nl` files: the original 50-instance roster
  (`download.py`'s filter: non-convex, an accepted problem type, text NL, only
  supported operators, `nvars` and `ncons` at most 150, a finite primal bound,
  stratified by structure class). Several defaults were fitted on it, so a
  table on it is in-sample; its committed tables predate the current engine.
- `heldout/`: 50 instances for parameter-transfer checks ([#144]), below.

`status.py` gives every catalogue instance one status (`unsupported-op`,
`missing-nl`, `no-primal-bound`, `reader-error`, `reader-unsupported`,
`adapter-unsupported`, `checker-failed`, `modelled`) by running
`cbls_minlplib_nl_check` (read and model, no solve) over an unpacked
`minlplib_nl.zip`; `--bounds` writes the modelled set as a runner roster
([#283]). `erf`, `gamma`, `centropy` and `mod` are unsupported operators; the
reader rejects `S` (SOS suffix) and `F` segments, the adapter piecewise terms,
function calls and inverse trigonometry.

**Published campaign.** `scip_shards.py` runs `reference_solve.py` once per
instance into a shard directory, `--jobs` single-thread solves at once.
`run_benchmark.py --inst-dir` runs cbls, each instance in its own process,
into a staging directory, and has SCIP check each row's solution on its own
evaluation of the `.nl` (`independent_check.py`, [#205]), marking it
`<instance>.checked`; `check_staged.py` does the check without solving.
`gm_ratio.py` scores GM(gap+1) cbls/SCIP with feasible and head-to-head
counts; it refuses an incomplete roster, mismatched stamps, and a
no-solution row without two recorded failed attempts ([#312], [#323]).
A failed attempt is a `.failed` marker (SCIP) or a `.failures` record with a
`.csv.rejected` row (cbls): one retry, then no-solution; `--retry-final NAME`
reopens one.

**`run_benchmark.py`** rebuilds `cbls_minlplib`, so the binary matches the
commit it records, and refuses a dirty tree, a non-Release or instrumented
build, and a scratch run (a subset, another roster, a non-default arm)
without scratch `--out`, `--trace-out` and `--staging-dir` outside
`benchmarks/instances/`. Onto the 50-roster's files it takes only seed 1, 60 s
and 1 or 16 threads; other seeds go to `comparison_seeds.csv`. Staging lives
outside the checkout (`$XDG_STATE_HOME/cbls/minlplib-rerun/`, [#141]) and
resumes at the stamp's commit, budget, seed, threads, flags, host and roster.
Each published set carries a run record with the table's sha256, and a reader
refuses one that no longer matches. `run_ablation.py` runs flag arms
interleaved per instance, serially, into a scratch `--out-dir` ([#143]).

**Scoring conventions.** A row is feasible when every constraint's absolute
residual is at most 1e-6, SCIP's default `numerics/feastol`; SCIP's is left
unset and read back, and a change writes `FEASTOL-MISMATCH`. Gaps use two
bands: a tie is within `1e-6·(|BKS|+1)`, an improvement is claimed only beyond
`max(1e-6·(|BKS|+1), 10·feas_tol)`, and a row between is
`within-tolerance-of-bks`. Where `|BKS| < 1e-12` the `gap_to_bks%` cell is an
absolute residual. An infeasible row records its closest approach in
`max_violation` and its worst row in `note`. `elec25` and `elec50` count in
every roster count and in no quality aggregate (`AGGREGATION_RULE` in
`campaign_report.py`, [#87]); a feasible `elec` row is a finding to read
against [#110] before publishing. SCIP reads the same `.nl` files with its own
reader at its defaults, a solution is feasible only if `checkSol` accepts it,
and its rows are scored by Python ports of the runner's gap and band rules
(`tests/python/test_minlplib_scip_baseline.py`).

**Integrality.** NL integer columns become `Int` variables at the positions
Gay's variable ordering gives (*Hooking Your Solver to AMPL*). The reader
checks they account for the header's count, the runner compares the count
with the catalogue's `nbinvars + nintvars`, and `tests/test_minlplib.cpp` pins
the positions per block.

**The 50-roster's numbers.** `campaign_report.py --json` summarises its
committed tables into `campaign_summary.json`, which
`tests/python/test_minlplib_campaign_report.py` checks. A regeneration moves
only the cbls rows, never `published-bks` or `scip`, and carries one
`commit_sha`.

**After a 50-roster run.** A campaign is one seed per invocation, three at
least, all at one commit with nothing committed between them:

```bash
for SEED in 1 2 3; do
    .venv/bin/python3 benchmarks/minlplib/run_benchmark.py --seed "$SEED" || break
done
```

The dirty-tree refusal ignores only the driver's own tables and run records,
so steps 3-5 come after the last seed.

1. `git diff benchmarks/instances/minlplib/` changes only `comparison.csv`,
   `anytime_trace.csv`, the `cbls` rows of `comparison_all.csv`,
   `comparison.run.json`, and each seed's block of `comparison_seeds.csv` with
   its `comparison_seeds.run.json` entry. If a `published-bks` or `scip` row
   moved, something re-solved SCIP: redo the run. `comparison.csv` names
   exactly one `commit_sha`, the one built; two mean a resumed run spanned a
   commit (discard the staging directory, re-run).
2. Check the machine in `comparison.run.json` and every entry of
   `comparison_seeds.run.json`: a start-of-run load near zero (or the previous
   seed's 1.0 decaying); a busy box makes that seed unpublishable, and a
   nonzero `resumed` means some rows' load is not in the record.
3. `.venv/bin/python benchmarks/minlplib/campaign_report.py --json
   benchmarks/instances/minlplib/campaign_summary.json`, with no `--budget`,
   `--seed` or `--machine` (the run record supplies them). It refuses the
   committed summary on a provenance warning or a feasible documented failure;
   update `test_the_committed_tables_reproduce_their_numbers`'s pinned numbers
   by hand. `campaign_report.py --seeds` prints the across-seed spread: quote
   medians and ranges beside the table, never in place of it.
4. Attribute movement to the engine: `git log --oneline <old>..<new> -- src
   include`, naming the trajectory-changing commits ([#123] is the worked
   example). A row that moved by less than its across-seed range is not
   evidence. A noted instance (`analysis_notes.csv`) that came back feasible
   gets `stale-analysis-note` and a per-run warning only: diff each against
   every seed's rows, and edit a retired root cause in `analysis_notes.csv`.
5. `.venv/bin/pytest tests/python/test_minlplib_scip_baseline.py
   tests/python/test_minlplib_campaign_report.py`, then the full gate.
   `test_safe_gap_reproduces_the_cpp_runners_published_gap_column` needs 15
   distinct instances with gap resolution, a zero-BKS one among them, so a new
   table can turn it red legitimately.

**Held-out roster.** `heldout/` commits its 50 `.nl` files (a check must run
on exactly those bytes), `bounds.csv`, `pool.csv` (the 397 catalogue rows the
filter admits) and `unfetchable.csv`. The draw removes the 50-roster and its
binary-NL skips from the pool, orders each structure class by
`sha256("cbls-minlplib-heldout:144:<name>")`, and fills quotas proportional
to the 50-roster's mix by largest remainder: 21 mixed-integer, 20 other, 9
transcendental (bilinear and polynomial are exhausted). `HELDOUT_SEED` is a
constant fixed before any membership was computed. The set is larger than the
50-roster (median `nvars + ncons` 60.5 against 6.5): compare arms within it,
never absolute numbers across the two; count a family (12 `graphpart_*`, 7
`ex8_*`) as one vote; an instance the runner skips stays in. It is no longer
unseen ([#145], [#228], [#244], [#265], [#331]). Run on it with `--inst-dir
benchmarks/instances/minlplib/heldout` and a scratch `--out`; it publishes
nothing. `tests/python/test_minlplib_heldout.py` re-derives both 50-rosters
offline from `pool.csv`.

## UC-CHPED

Unit commitment with valve-point fuel costs on the instances of Pedroso, Kubo
and Viana ([arXiv:1404.4944][pedroso]). The model and the hook are on
`docs/uc-chped.md`; the hook's evidence chain is `dev/inner-solver-hooks.md`.

| Instance | Units | Costs | Kazarlis mapping | Demand peak (MW) | Periods |
|---|---:|---|---|---:|---|
| `ucp13` | 13 | Sinha et al. 2003 | `[0,1,2, 0,1,...,9]` | 2670 | 1-24 |
| `ucp40` | 40 | Taipower 40-unit | `i % 10` | 11480 | 1-24 |
| `ucp100` | 100 | `ucp40`'s, `i % 40` | `i % 10` | 28700 | 1-168 |
| `ucp200` | 200 | `ucp40`'s, `i % 40` | `i % 10` | 57400 | 1-168 |

- Minimum up and down times, start-up costs, cold-start times and initial
  states are the Kazarlis, Bakirtzis and Petridis (1996) 10-unit system's,
  mapped per unit as the authors map them. Reserve is 10 % of demand.
- `ucp100` and `ucp200` scale `ucp40` by 2.5 and 5: this repository's
  construction, with no published bounds. The 48- and 168-period horizons
  repeat the 24-hour profile, day `d` scaled by `1 + 0.03·(sin(2πd/7) − 1)`
  and rounded to the MW, so no extended day exceeds the base demand or
  reserve. `tests/python/test_uc_chped_instances.py` checks `demand + reserve
  <= sum(P_max)` in every period of every instance.
- `benchmarks/instances/uc-chped/data.py` defines the instances (costs from
  `benchmarks/uc-chped/chped_data.py`); `gen_jsonl.py` writes the `*.jsonl`
  files the runner reads. Regenerate after changing either.

**Instance identity** ([#148], [#193]). `ucp13` and `ucp40` are the authors'
instances field for field. The check loaded the authors' GPL `ucp_data.py`
from <http://www.dcc.fc.up.pt/~jpp/code/valve/> (2013-12-09, 36510 bytes,
sha256 `3d5b8f078550fea50c98a42389257db9f7cda891190a9676b43b29fcb18934c2`;
not vendored) and compared exactly: cost and valve coefficients, `P_min`,
`P_max`, initial state, cold time, minimum up and down times, start-up costs,
and the 24-period demand and reserve. The unit mapping is the authors' own
("corresp. in kazarlis"). #148 found `P_max` of `ucp40`'s units 19 and 20 at
500 against the source's 550, and #193 corrected it: a `ucp40` result from
before #193 solved another instance. On the corrected data the authors'
logged schedules (`RESULTS/ucp13-1.txt`, `ucp13-3.txt`, `ucp40-1.txt`)
re-price feasible, and an exact SCIP MINLP with the true `|sin|` term
reproduces the three proven optima of their Table 2 to within 0.01. The
script is in git history (`git show
047f2d4c:benchmarks/uc-chped/instance_identity.py`); the instance test pins
550 at units 19-20 in every 40-unit copy. Table 2's bounds are therefore
bounds for `ucp13` and `ucp40`, restated in `comparison.csv` as cited rows.

**Formulation.** The model matches the source except demand: `>=` by default,
a relaxation, and the source's `=` under `--demand-equality` ([#442]), which
the published equal-time rows use and `search_config` records as `demand=eq`.
Every start-up on these instances is cold in both (every Kazarlis unit has
`t_cold < min_off`); neither has ramp rates ([#77]).

**Runner.** `cbls_uc_chped [INST_DIR]` solves every (instance, horizon) at its
budget (`kBudgets` in `uc_chped.cpp`: 10 s at 1 period to 600 s at 48 and 168).
It runs the UC hook by default ([#504]): `--uc-hook full` with the flags
`equal-time-hook/readme_run.json` names. `--uc-hook off` is the generic
search; `--no-time-limit` and `--nlp-polish` need it, and refuse without it.

- `benchmarks/instances/uc-chped/comparison.csv`, the gap to Table 2, is
  written only by the full protocol: the generic search (`--uc-hook off`),
  single-threaded, engine defaults with compound moves off, a clean Release
  build (`preflight.py` checks it and prints the commit), `--commit` and
  `--verify`. It refuses the hook (the default included), `--instance`,
  `--periods`, `--threads`, `--demand-equality` and `--time-limit`;
  `anytime_trace.csv` beside it is reserved the same way.
- The equal-time rows (`equal-time/primal_integral.csv`) come from runs of
  the generic search (today `--uc-hook off`) with `--demand-equality
  --threads 16 --trace`, written by `score.py --rows`: one call for the rows
  up to 24 periods, then one per longer row with `--rows-append` (the
  results page's **Reproduce** block has the commands).
  `equal-time-hook/` holds the same rows with `--uc-hook full` and the flags
  its `readme_run.json` names, written the same way against `equal-time/`'s
  SCIP records. Its reference is the hook campaign's own, which
  `readme_results.py` refuses unless it is at most `equal-time/`'s on every
  row, so `pwl`'s and `exact`'s cells there can differ from `equal-time/`'s.
  Its `without_hook.csv` is `equal-time/`'s cbls runs scored against that
  same reference (`score.py --reference-from equal-time-hook/primal_integral.csv
  --rows without_hook.csv`, the same five calls), for the results page's UC
  table and the application page's with-and-without table.

**Publishing `comparison.csv`.** From a clean checkout with a configured
Release `build/`, on an idle machine:

```bash
set -o pipefail
cmake --build build --target cbls_uc_chped &&
sha=$(.venv/bin/python benchmarks/uc-chped/preflight.py) &&
./build/cbls_uc_chped --uc-hook off --out benchmarks/instances/uc-chped/comparison.csv \
                      --commit "$sha" --verify 2>&1 |
    tee benchmarks/instances/uc-chped/comparison.log.tmp &&
mv benchmarks/instances/uc-chped/comparison.log.tmp benchmarks/instances/uc-chped/comparison.log
```

`preflight.py` refuses a tree with modified tracked files and a `build/` that
is not Release, is instrumented or belongs to another checkout, and prints the
commit the runner records. `pipefail` makes a failed run fail the pipeline, so
the `.tmp` log is renamed only after a complete one. Point `--out` at a scratch
path and none of the protocol's refusals apply.

`feasible` is the engine's verdict at the row's `feas_tol`; `verified` is
`verify_uc_chped()`'s independent check (1e-4 absolute on the UC rules, after
a `verify_model()` pass at 1e-6), and a row that fails it publishes no
objective and no gap. `--solution-out` needs `--demand-equality` and
`--feas-tol` at most 1e-6; `check_solutions.py INST_DIR FILE` rechecks those
solutions against the source's `=` model at 1e-6 from the instance file alone.

The `--trace` file has a row per improvement (`new_best` 1), one about every
second while an incumbent exists, and a closing row per solve (empty
`objective` if it never had one); `time_seconds` starts at `solve()`, after
the greedy commitment and its warm start.

**SCIP references** (`benchmarks/uc-chped/pedroso/`, GPL-3.0-or-later, the one
non-MIT directory; nothing outside it imports it). `--method pwl` is Pedroso
et al.'s Algorithm 1 ported from Gurobi, from the authors' `ucp_valve.py`
(<http://www.dcc.fc.up.pt/~jpp/code/valve/ucp_valve.py>, 2013-12-09, 17563
bytes, sha256
`c1f6e8d9ba316c6291e0eab447a3df65a773adacb1c996a610f68c62d46d9104`; not
vendored; `pedroso/README.md` lists the deviations); its LB is valid only while every
unit has `c <= e*f^2/2`, and `score.py` stars and drops an LB that breaks it.
`--method exact` is SCIP's spatial branch and bound on the true `|sin|` term.
`--backend driver` runs either on `cbls_scip_traj`.

**Scoring.** `score.py` takes one `comparison.csv` per seed and gives the gap
to Table 2 per (instance, horizon) as median [min, max] over seeds; `--scip`
adds each SCIP method; `--trace SEED:CSV` adds the equal-time table: primal
integral over [0, budget] and final gap against the row's lowest objective
any method or the source reached, final gaps within 0.01 % tied; `--rows`
writes that table's per-run rows (`--rows-append`, `--reference-from`: #505).
`--roster NAME:T,T` scores a subset. It refuses an incomplete roster, unverified rows,
and mixed commits, search configurations, tolerances or demand models.

## Structured variables

- **`Set`: measured, negative.** On weighted set covering the `Set` encoding
  lands several times above the proven optimum where the same data in Bools
  comes close; on unicost instances the two nearly converge.
- **`List`: no evidence either way.** CVRP is the worked example; no `List`
  result is published.
- **Why:** no structured variable gets a Feasibility Jump entry
  (`FeasibilityJump::jumpable` takes Bool, Int and Float only), and the
  structural ops (`At`, `Count`, the `Lambda` family) have no derivative. A
  `Set` or `List` moves by sampled structural moves; with a neighbour list a
  `ListPartition` gets granular best-improvement moves, and LNS, when on,
  ruins and recreates it.

### Set covering

`cbls_setcover` solves ten [OR-Library][orlib] instances, `scp41`-`scp45`
(200 rows, 1000 columns, integer costs) and `scpe1`-`scpe5` (50 rows, 500
columns, unicost). Their optima are proven (Beasley, EJOR 31, 1987; the
[fontanf/setcoveringsolver][fontanf] table's bound equals its best value for
all ten), so there is no reference solver. The files are vendored (OR-Library
data is free for research use); `download.py --check` verifies them offline,
`--force` re-fetches.

`setcover_model.h` builds each instance twice: `set`, one `Set` over the
columns, a `lambda_sum` coverage row per row and cardinality at most
`min(cols, rows)`; and `bool`, one Bool per column. The runner verifies every
cover against the instance file and exits non-zero on an infeasible or
unverified run; `--csv` writes per-seed rows. No table is committed. At
`35ec07c` (10 s runs, after [#201]) the `set` encoding cost 3.4-5.1x the
optimum on `scp41`-`scp45`, where `bool` came within 4-9 %, and tied `bool` on
three unicost instances; the perf work since (#270-#273) changed how many
moves a second buys, so today's engine may land elsewhere. The `set` encoding
loses because its one working mechanism is a first-improvement climb over a
random add, remove and swap per pass, with no violation-guided choice of
element; the 3x4 fixture in `tests/test_setcover.cpp` shows the stall.
Cost-aware selection ([#165]) was measured and not established. Since [#201] a
model with no jumpable scalar runs every batch structural.

### CVRP

`cbls_cvrp` solves the X set of Uchoa et al. (EJOR 257(3), 2017,
[doi:10.1016/j.ejor.2016.08.012][uchoa]; 100 instances, 100 to 1000
customers) from [CVRPLIB][cvrplib], snapshot 2026-10-14 ([#196]). CVRPLIB
states no licence for the files, published for research use: cite Uchoa et
al. for the instances and CVRPLIB for the BKS. Epic [#182]; no result is
published ([#204] measures). `List` engine work is filed against measured
CVRP data; don't reopen #183-#185, #187 or #189.

- `benchmarks/instances/cvrp/` commits `X/*.vrp` and the BKS `X/*.sol`,
  `manifest.csv`, `roster.csv` (`bks`, `bks_kind` `opt` or `ub`,
  `bks_routes`), `smoke.csv` (5, runner checks only), `dev.csv` (20),
  `report.csv` (80) and `references.csv`. `download.py --verify` checks every
  pin and re-derives the rosters; a re-fetch that moves bytes or BKS is
  refused without `--update-manifest` or `--update-references`.
- Distance is TSPLIB `EUC_2D`, rounded per edge; `download.py` refuses any
  other type. The `k` in a name is a minimum fleet, not a limit (a BKS may use
  more routes), and CVRPLIB's `k_min` is not always the name's `k`. The model
  gets `R = k + max(3, ceil(0.1 k))` Lists (`default_fleet` in
  `cvrp_model.h`) unless `--fleet R`; every row records `fleet`.
- Arms, the fleet rule and the neighbour count are chosen on `dev.csv` (four
  per Hexaly size band, ordered by `sha256("cbls-cvrp-dev:196:<name>")`), and
  results are reported on `report.csv`; `score.py` writes the published table
  on no other roster. The driver's `default` arm is `--neighbours 20` ([#203]).
- `run_benchmark.py` runs roster x arms x budgets x seeds x threads, one
  process per job, resumably; `verify_solution.py` re-checks every `.sol`
  against its `.vrp` with no code shared with the runner. PyVRP and OR-Tools
  routing are single-threaded arms, paired only with `--threads 1`; Hexaly's
  published X-set figures are quoted, labelled as other hardware, not re-run.
  The published table is two invocations over one results directory (the
  single-threaded group, the 8-thread `default` group) scored with `--ab
  cbls/default@1 pyvrp`.

## MIPLIB-FJ (retired)

`benchmarks/instances/miplib-fj/` is the retired MIPLIB-FJ benchmark ([#90]):
11 vendored MIPLIB 2017 instances and `miplib2017-v22.solu`. Tests read them
(`tests/test_mipfeas.cpp`'s end-to-end solve on `pk1`,
`tests/test_throughput.cpp`, `tests/python/test_verify_solution.py`), and the
MIPfeas roster is not vendored, so do not prune them. Its `comparison.csv` is
the pre-port SA against post-port ViolationLS record and cannot be
regenerated.

[mipfeas]: https://www.gams.com/blog/2026/03/expanding-the-focus-introducing-the-mipfeas-benchmark/
[minlplib]: https://www.minlplib.org/
[nontrivial]: https://plato.asu.edu/ftp/nontrivial.txt
[pedroso]: https://arxiv.org/abs/1404.4944
[orlib]: https://people.brunel.ac.uk/~mastjjb/jeb/orlib/scpinfo.html
[fontanf]: https://github.com/fontanf/setcoveringsolver/blob/master/data/data.csv
[uchoa]: https://doi.org/10.1016/j.ejor.2016.08.012
[cvrplib]: https://galgos.inf.puc-rio.br/cvrplib/
[#77]: https://github.com/spoorendonk/cbls/issues/77
[#87]: https://github.com/spoorendonk/cbls/issues/87
[#90]: https://github.com/spoorendonk/cbls/issues/90
[#110]: https://github.com/spoorendonk/cbls/issues/110
[#120]: https://github.com/spoorendonk/cbls/issues/120
[#123]: https://github.com/spoorendonk/cbls/issues/123
[#136]: https://github.com/spoorendonk/cbls/issues/136
[#137]: https://github.com/spoorendonk/cbls/issues/137
[#139]: https://github.com/spoorendonk/cbls/issues/139
[#141]: https://github.com/spoorendonk/cbls/issues/141
[#143]: https://github.com/spoorendonk/cbls/issues/143
[#144]: https://github.com/spoorendonk/cbls/issues/144
[#145]: https://github.com/spoorendonk/cbls/issues/145
[#148]: https://github.com/spoorendonk/cbls/issues/148
[#158]: https://github.com/spoorendonk/cbls/issues/158
[#165]: https://github.com/spoorendonk/cbls/issues/165
[#170]: https://github.com/spoorendonk/cbls/issues/170
[#182]: https://github.com/spoorendonk/cbls/issues/182
[#193]: https://github.com/spoorendonk/cbls/issues/193
[#196]: https://github.com/spoorendonk/cbls/issues/196
[#198]: https://github.com/spoorendonk/cbls/issues/198
[#201]: https://github.com/spoorendonk/cbls/issues/201
[#203]: https://github.com/spoorendonk/cbls/issues/203
[#204]: https://github.com/spoorendonk/cbls/issues/204
[#205]: https://github.com/spoorendonk/cbls/issues/205
[#228]: https://github.com/spoorendonk/cbls/issues/228
[#234]: https://github.com/spoorendonk/cbls/issues/234
[#244]: https://github.com/spoorendonk/cbls/issues/244
[#255]: https://github.com/spoorendonk/cbls/issues/255
[#256]: https://github.com/spoorendonk/cbls/issues/256
[#265]: https://github.com/spoorendonk/cbls/issues/265
[#283]: https://github.com/spoorendonk/cbls/issues/283
[#285]: https://github.com/spoorendonk/cbls/issues/285
[#312]: https://github.com/spoorendonk/cbls/issues/312
[#321]: https://github.com/spoorendonk/cbls/issues/321
[#323]: https://github.com/spoorendonk/cbls/issues/323
[#331]: https://github.com/spoorendonk/cbls/issues/331
[#442]: https://github.com/spoorendonk/cbls/issues/442
[#444]: https://github.com/spoorendonk/cbls/issues/444
[#504]: https://github.com/spoorendonk/cbls/issues/504
[#506]: https://github.com/spoorendonk/cbls/issues/506
