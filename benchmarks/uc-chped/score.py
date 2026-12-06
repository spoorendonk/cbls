"""Score a UC-CHPED campaign: gaps to Pedroso's bounds over seeds (#363, campaign #257).

`cbls_uc_chped` writes one `comparison.csv` per seed: its `CBLS ViolationLS` rows
beside the `Pedroso MIP (1hr)` rows restated from each instance's bounds. This
module reads one table per seed and writes the campaign's Markdown table. It
solves nothing.

Usage, from any directory:

    .venv/bin/python benchmarks/uc-chped/score.py RESULTS/seed*/comparison.csv \\
        [--out table.md] [--roster NAME:T,T ...] [--scip pwl.jsonl --scip exact.jsonl] \\
        [--trace SEED:anytime_trace.csv ...] [--rows rows.csv [--rows-append]] \\
        [--reference-from ROWS.csv]

THE MEASURE, one line per (instance, horizon):

* Gap to LB is `100 * (objective - lb) / lb`, the runner's own `gap_pct` formula,
  recomputed from `objective` because that column is rounded to two decimals.
  Gap to UB is the same against Pedroso's one-hour incumbent; below 0 is better
  than it. Each is the median over the seeds that solved it, with [min, max].
* The baseline is Pedroso's own gap on the row, a cited result and not a
  measurement.
* `--scip FILE.jsonl` (once per file) adds a second table from the SCIP references'
  JSON lines (`benchmarks/uc-chped/pedroso/ucp_valve_scip.py`, read as data): each
  method's LB, UB and gap, and cbls's gap to the best SCIP LB and UB, median
  [min, max] over the seeds that solved it. A `pwl` LB from a run where some unit
  breaks `c <= e*f^2/2` is no bound: it is starred and left out of the best LB. A
  pair with no record for a method shows `-` and is named under the table.
* `--trace SEED:CSV` (once per seed: `uc_chped --trace`) adds the equal-time table
  (#442): per row, the primal integral over [0, budget] and the final primal gap of
  cbls (median [min, max] over seeds) and of each SCIP method's driver trajectory,
  against the row's reference, the lowest of Pedroso's UB, every final objective
  and every trajectory point. The gap and integral are
  `benchmarks/common/primal_integral.py`'s. A row with no incumbent anywhere has no
  reference and is named under the table.
* `--rows CSV` (with `--scip` and `--trace`) also writes that table's per-run rows
  (#505), the files `benchmarks/instances/uc-chped/equal-time*/` commit: per row in
  roster order, cbls per seed, then `pwl` and `exact`, floats as `repr`.
  `--rows-append` adds them to an existing `--rows` file instead, so a campaign's calls
  (the rows up to 24 periods, then each longer row alone) build one file.
* `--reference-from ROWS.csv` scores cbls against each row's `reference` in that
  `--rows` file (another campaign's, at most this one's own), writes the cbls rows
  alone to `--rows` and no Markdown, which would mix two references:
  `equal-time-hook/without_hook.csv` is `equal-time/`'s runs at the hook rows'
  references.
* The instances Pedroso did not publish (ucp100, ucp200 and their extensions) have
  objectives and no gaps: `-`, never an invented bound.
* A seed whose row is infeasible, or feasible with no finite objective, has no gap.
  The `solved` column counts it and the seed is named with the row's note. It is a
  result, so it does not refuse.
* A verified objective below Pedroso's LB is a negative gap, and its row is named
  under the table. It is not refused: that LB comes from a piecewise-linear MIP and
  is printed rounded, so a slip below it need not be an error, but it is never a gap
  to read past.

REFUSALS (exit 2, naming what is wrong; nothing is written):

* a roster pair missing from any table, a pair outside the roster, a row twice;
* a measured row that failed verification, or a feasible row never verified;
* a row the runner skipped (`skipped: T > n_periods`), which measured nothing;
* a row that lost portfolio workers, which measured fewer threads than it claims;
* a cell that should be a number and is not, or a measured row with no budget;
* more than one engine commit, search configuration or feasibility tolerance, or a
  commit the runner was not told (empty or `unknown`);
* one horizon at two budgets. The default map gives horizons different budgets, so
  the check is per horizon, across instances and seeds;
* two tables at one seed, or one table at two;
* Pedroso's cited numbers differing between tables, or from a measured row's bounds;
* a table whose columns are not `COLUMNS`: an older published table, or a torn file;
* an `--out` that is one of the tables, or the runner's published `comparison.csv`;
* with `--scip`: a line that is no JSON object of the port's fields, an unknown
  method, a pair outside the roster, a (pair, method) twice, a record whose
  solution failed the port's re-check (`check`), two SCIP versions, backends or
  thread counts, two budgets for one method (driver: for one method and horizon), a
  driver record with no threads or whose trajectory is not time-ordered finite pairs
  with a falling objective. A pair whose
  best SCIP LB is above its best SCIP UB is named under the table, not refused. An
  LB that is not positive gives no gap;
* with `--trace`: a cbls run without `demand=eq` (the references solve `=`), a file
  not in the trace's columns, a seed no table has or a seed twice, a row no table of
  that seed has, a commit or budget other than the tables', a table row with no
  trace, a solve whose rows are apart, whose progress rows fall in time or lack an
  objective, and one whose last row is no closing row (`new_best` 0) with the
  table's objective; with `--scip` too, records that are not the driver's, miss a
  roster row or method, or whose threads or per-horizon budget (at the table's four
  digits) differ from cbls's;
* with `--rows`: no `--scip` or `--trace`, a `--rows` that is an input or the
  published table, a row with no reference; `--rows-append` without `--rows`, or onto
  a file not in the
  rows' columns or holding one of this call's (instance, periods, method, seed);
  `--reference-from` without `--rows` or with `--out`, a file missing a roster row,
  giving one row two references, or one above this campaign's own (its gaps would
  go negative).

`--roster` replaces the published `ROSTER`: for a smoke, and the Markdown says so on
its first line; and for each part of a published campaign's `--rows` file (the rows
up to 24 periods, each longer row alone), whose rows carry no such line (#505).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.common.primal_integral import primal_gap, primal_integral  # noqa: E402
from benchmarks.common.provenance import REPO_ROOT  # noqa: E402
from benchmarks.common.records import atomic_write, csv_number  # noqa: E402

#: The runner's published table; `--out` never replaces it.
PUBLISHED_COMPARISON = REPO_ROOT / "benchmarks" / "instances" / "uc-chped" / "comparison.csv"

#: `kCsvHeader` in `uc_chped.cpp`; a test pins the two together.
COLUMNS = [
    "instance",
    "periods",
    "method",
    "objective",
    "lb",
    "gap_pct",
    "time_s",
    "source",
    "note",
    "ub",
    "time_limit_s",
    "seed",
    "feasible",
    "verified",
    "max_violation",
    "feas_tol",
    "commit_sha",
    "search_config",
]

#: The runner's default roster (`uc_chped.cpp`, `run_benchmark`); a test pins the two.
ROSTER: dict[str, tuple[int, ...]] = {
    "ucp13": (1, 3, 6, 12, 24),
    "ucp40": (1, 3, 6, 12, 24),
    "ucp100": (1, 3, 6, 12, 24),
    "ucp100-48p": (48,),
    "ucp100-168p": (168,),
    "ucp200": (1, 3, 6, 12, 24),
    "ucp200-48p": (48,),
    "ucp200-168p": (168,),
}

MEASURED_METHOD = "CBLS ViolationLS"
CITED_METHOD = "Pedroso MIP (1hr)"
SKIPPED_NOTE = "skipped:"
LOST_WORKERS_NOTE = "lost-workers"
#: The runner's `--commit` default: no provenance, as an empty cell is none.
NO_COMMIT = ("", "unknown")
EXIT_REFUSED = 2

Pair = tuple[str, int]


class RefusedError(ValueError):
    """The tables cannot honestly give the table; the message says why."""


@dataclass(frozen=True)
class Measured:
    instance: str
    periods: int
    seed: str
    objective: float
    lb: float
    ub: float
    budget: float
    feasible: bool
    note: str

    @property
    def solved(self) -> bool:
        return self.feasible and math.isfinite(self.objective)


@dataclass(frozen=True)
class Cited:
    lb: float
    ub: float
    gap_pct: float


@dataclass(frozen=True)
class Campaign:
    measured: dict[Pair, dict[str, Measured]]
    cited: dict[Pair, Cited]
    seeds: list[str]
    commit: str
    search_config: str
    feas_tol: str
    budgets: dict[int, float]


#: `ucp_valve_scip.py --method`, in column order.
SCIP_METHODS = ("pwl", "exact")


#: `ucp_valve_scip.py --backend`: the wheel in process (#441) or `cbls_scip_traj` (#442).
SCIP_BACKENDS = ("pyscipopt", "driver")

Trajectory = tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class ScipResult:
    """One `ucp_valve_scip.py` JSON line. `lb`/`ub` are None where it has none."""

    lb: float | None
    ub: float | None
    status: str
    backend: str
    threads: int
    #: pyscipopt: process CPU s (`cpu_limit_s`); driver: wall s (`time_limit_s`).
    budget_s: float
    #: `pwl` only: a unit breaks `c <= e*f^2/2`, so the LB is not a bound.
    lb_not_a_bound: bool
    #: driver only: the running best as (wall s from the method's start, objective).
    trajectory: Trajectory | None = None
    #: exact, driver: the best came after the budget, so `ub` is the last in-budget
    #: incumbent's SCIP objective, not a re-checked true cost (#442).
    ub_is_scip_objective: bool = False

    @property
    def bound_lb(self) -> float | None:
        """The LB as a bound to take a gap to: none when it is not one or is not positive."""
        if self.lb is None or self.lb <= 0 or self.lb_not_a_bound:
            return None
        return self.lb


#: `kTraceHeader` in `trace_recorder.h`; a test pins the two together.
TRACE_COLUMNS = [
    "instance",
    "periods",
    "time_limit_s",
    "time_seconds",
    "batches",
    "objective",
    "new_best",
    "commit_sha",
]

#: cbls's incumbents per (pair, seed): (seconds from the solve's start, objective).
Traces = dict[Pair, dict[str, list[tuple[float, float]]]]

#: `--rows`: one line per cbls seed and SCIP method of each row, the equal-time table's
#: inputs, that `equal-time*/` commits and `readme_results.py` reads (#505).
ROWS_COLUMNS = [
    "instance",
    "periods",
    "budget_s",
    "reference",
    "method",
    "seed",
    "primal_integral",
    "final_gap_pct",
    "solver",
    "status",
    "threads",
]
ROWS_KEY = ("instance", "periods", "method", "seed")
#: A record written by hand for a run the driver left none of (#442): no measured threads.
STAND_IN = "STAND-IN"


@dataclass(frozen=True)
class Scip:
    results: dict[Pair, dict[str, ScipResult]]
    version: str
    backend: str
    threads: int
    #: pyscipopt: one CPU budget per method; driver: one wall budget per (method, horizon).
    budgets: dict[tuple[str, int | None], float]


def read_rows(path: Path) -> list[dict[str, str]]:
    """The table's rows, its `#` provenance block aside, or a refusal if it is not this layout."""
    with path.open(newline="") as fh:
        reader = csv.DictReader(line for line in fh if not line.startswith("#"))
        rows = list(reader)
        if reader.fieldnames != COLUMNS:
            raise RefusedError(f"{path}: columns are not the runner's: {reader.fieldnames}")
    for row in rows:
        if None in row or None in row.values():
            raise RefusedError(f"{path}: torn row for {row.get('instance')}")
    return rows


def number_cell(name: str, row: dict[str, str], column: str) -> float:
    """A cell's number, NaN when the runner left it empty or wrote NaN; garbage is refused,
    since `csv_number` alone would read it as "no value" and print it as an unsolved seed."""
    cell = row[column]
    value = csv_number(cell)
    if math.isnan(value) and cell.strip().lower() not in ("", "nan"):
        raise RefusedError(f"{name}: {column} is {cell!r}, not a number")
    return value


def periods_cell(name: str, row: dict[str, str]) -> int:
    try:
        return int(row["periods"])
    except ValueError as err:
        raise RefusedError(f"{name}: periods is {row['periods']!r}") from err


def parse_measured(path: Path, row: dict[str, str]) -> Measured:
    """One `CBLS ViolationLS` row, refused if it is not a verified measurement."""
    name = f"{path}: {row['instance']} T={row['periods']}"
    if row["note"].startswith(SKIPPED_NOTE):
        raise RefusedError(f"{name} measured nothing: {row['note']}")
    if row["verified"] == "false" or row["note"].startswith("verify-fail"):
        raise RefusedError(f"{name} failed verification: {row['note']}")
    if row["note"].startswith(LOST_WORKERS_NOTE):
        raise RefusedError(f"{name} lost portfolio workers: re-run it (#170)")
    if row["feasible"] not in ("true", "false"):
        raise RefusedError(f"{name}: feasible is {row['feasible']!r}")
    feasible = row["feasible"] == "true"
    if feasible and row["verified"] != "true":
        raise RefusedError(f"{name} is feasible and was never verified: run with --verify")
    budget = number_cell(name, row, "time_limit_s")
    # 0 is how the runner writes --no-time-limit.
    if not (math.isfinite(budget) and budget > 0):
        raise RefusedError(f"{name}: no budget in time_limit_s; a campaign row has one")
    return Measured(
        instance=row["instance"],
        periods=periods_cell(name, row),
        seed=row["seed"],
        objective=number_cell(name, row, "objective"),
        lb=number_cell(name, row, "lb"),
        ub=number_cell(name, row, "ub"),
        budget=budget,
        feasible=feasible,
        note=row["note"],
    )


def same_number(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def add_cited(path: Path, row: dict[str, str], cited: dict[Pair, Cited]) -> None:
    name = f"{path}: {row['instance']} T={row['periods']}"
    pair = (row["instance"], periods_cell(name, row))
    new = Cited(
        number_cell(name, row, "lb"),
        number_cell(name, row, "ub"),
        number_cell(name, row, "gap_pct"),
    )
    if cited.setdefault(pair, new) != new:
        raise RefusedError(f"{path}: Pedroso's numbers for {pair} differ from another table's")


def one_value(values: set[str], what: str) -> str:
    if len(values) != 1:
        raise RefusedError(f"mixed {what}: {sorted(values)}")
    return next(iter(values))


def record_table_seed(path: Path, rows: Sequence[Measured], seen: dict[str, Path]) -> None:
    """The one seed a table holds; two tables at one seed would count it twice."""
    seed = one_value({row.seed for row in rows}, f"seeds in {path}")
    if not seed.isdecimal():
        raise RefusedError(f"{path}: the seed cell is {seed!r}")
    if seed in seen:
        raise RefusedError(f"seed {seed} is in both {seen[seed]} and {path}")
    seen[seed] = path


def horizon_budgets(rows: Sequence[Measured]) -> dict[int, float]:
    budgets: dict[int, float] = {}
    for row in rows:
        if budgets.setdefault(row.periods, row.budget) != row.budget:
            raise RefusedError(
                f"horizon T={row.periods} at two budgets: {budgets[row.periods]:g} s "
                f"and {row.budget:g} s ({row.instance}, seed {row.seed})"
            )
    return budgets


def check_roster(
    measured: dict[Pair, dict[str, Measured]], roster: dict[str, tuple[int, ...]], seeds: list[str]
) -> None:
    wanted = {(name, t) for name, horizons in roster.items() for t in horizons}
    outside = sorted(set(measured) - wanted)
    if outside:
        raise RefusedError(f"rows outside the roster: {outside}")
    missing = [
        f"{name} T={t} seed {seed}"
        for name, t in sorted(wanted)
        for seed in seeds
        if seed not in measured.get((name, t), {})
    ]
    if missing:
        raise RefusedError(f"incomplete roster, {len(missing)} missing: " + "; ".join(missing))


def check_bounds(rows: Sequence[Measured], cited: dict[Pair, Cited]) -> None:
    for row in rows:
        reference = cited.get((row.instance, row.periods))
        lb, ub = (reference.lb, reference.ub) if reference else (math.nan, math.nan)
        if not (same_number(row.lb, lb) and same_number(row.ub, ub)):
            raise RefusedError(
                f"{row.instance} T={row.periods} seed {row.seed}: bounds {row.lb:g}/{row.ub:g} "
                f"are not Pedroso's {lb:g}/{ub:g}"
            )


def load_campaign(tables: Sequence[Path], roster: dict[str, tuple[int, ...]]) -> Campaign:
    measured: dict[Pair, dict[str, Measured]] = {}
    cited: dict[Pair, Cited] = {}
    seen: dict[str, Path] = {}
    every: list[Measured] = []
    commits: set[str] = set()
    configs: set[str] = set()
    tolerances: set[str] = set()
    for path in tables:
        rows = read_rows(path)
        own: list[Measured] = []
        for row in rows:
            if row["method"] == CITED_METHOD:
                add_cited(path, row, cited)
                continue
            if row["method"] != MEASURED_METHOD:
                raise RefusedError(f"{path}: unknown method {row['method']!r}")
            parsed = parse_measured(path, row)
            own.append(parsed)
            commits.add(row["commit_sha"])
            configs.add(row["search_config"])
            tolerances.add(row["feas_tol"])
            by_seed = measured.setdefault((parsed.instance, parsed.periods), {})
            if parsed.seed in by_seed:
                raise RefusedError(
                    f"{path}: {parsed.instance} T={parsed.periods} seed {parsed.seed} is twice"
                )
            by_seed[parsed.seed] = parsed
        if not own:
            raise RefusedError(f"{path}: no {MEASURED_METHOD} rows")
        record_table_seed(path, own, seen)
        every += own
    seeds = sorted(seen, key=int)
    check_roster(measured, roster, seeds)
    check_bounds(every, cited)
    commit = one_value(commits, "engine commits")
    if commit in NO_COMMIT:
        raise RefusedError(f"the commit_sha cell is {commit!r}: run with --commit")
    return Campaign(
        measured=measured,
        cited=cited,
        seeds=seeds,
        commit=commit,
        search_config=one_value(configs, "search configurations"),
        feas_tol=one_value(tolerances, "feasibility tolerances"),
        budgets=horizon_budgets(every),
    )


def roster_pair(instance: str, periods: int, roster: dict[str, tuple[int, ...]]) -> Pair:
    """The port names a base instance and a horizon; the roster names `ucp100-48p` for T=48."""
    extended = f"{instance}-{periods}p"
    return (extended if periods in roster.get(extended, ()) else instance, periods)


def scip_bound(where: str, record: dict[str, object], key: str) -> float | None:
    return json_number(where, key, record.get(key))


def json_number(where: str, key: str, value: object) -> float | None:
    """A JSON number as a finite float, None for null; anything else is refused."""
    if value is None:
        return None
    number = math.nan
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:  # an integer literal past float's range
            number = math.inf
    if not math.isfinite(number):
        raise RefusedError(f"{where}: {key} {value!r} is not a finite number or null")
    return number


def scip_trajectory(where: str, record: dict[str, object]) -> Trajectory:
    """The driver's running best: finite (seconds, objective) pairs, time not falling."""
    raw = record.get("trajectory")
    if not isinstance(raw, list):
        raise RefusedError(f"{where}: a driver record has no trajectory list")
    points: list[tuple[float, float]] = []
    for item in raw:
        if not (isinstance(item, list) and len(item) == 2):
            raise RefusedError(f"{where}: trajectory point {item!r} is not [seconds, objective]")
        t = json_number(where, "trajectory time", item[0])
        z = json_number(where, "trajectory objective", item[1])
        if t is None or z is None or (points and t < points[-1][0]):
            raise RefusedError(f"{where}: trajectory point {item!r} is null or out of time order")
        if points and z >= points[-1][1]:
            # A running best only falls; anything else is not the driver's trajectory (#446).
            raise RefusedError(f"{where}: trajectory point {item!r} does not improve on the last")
        points.append((t, z))
    return tuple(points)


def scip_backend(
    where: str, record: dict[str, object]
) -> tuple[str, int, float, Trajectory | None]:
    """(backend, threads, budget, trajectory): records from before #442 are pyscipopt's."""
    backend = record.get("backend", "pyscipopt")
    if backend not in SCIP_BACKENDS:
        raise RefusedError(f"{where}: unknown backend {backend!r}")
    if backend == "driver" and "threads" not in record:
        # The default of 1 is the wheel's, which predates the key; the driver always writes it.
        raise RefusedError(f"{where}: a driver record has no threads")
    threads = record.get("threads", 1)
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise RefusedError(f"{where}: threads {threads!r} is not a positive integer")
    key = "cpu_limit_s" if backend == "pyscipopt" else "time_limit_s"
    budget = scip_bound(where, record, key)
    if budget is None or budget <= 0:
        raise RefusedError(f"{where}: {key} {record.get(key)!r} is not a positive number")
    trajectory = scip_trajectory(where, record) if backend == "driver" else None
    return str(backend), threads, budget, trajectory


def parse_scip_record(where: str, record: object) -> tuple[str, int, str, str, ScipResult]:
    """(instance, periods, method, SCIP version, result) from one JSON line."""
    if not isinstance(record, dict):
        raise RefusedError(f"{where}: not a JSON object")
    instance, periods, method = record.get("instance"), record.get("periods"), record.get("method")
    status, version = record.get("status"), record.get("scip")
    check = record.get("check", [])
    violated = record.get("concavity_violated_units")
    if not (
        isinstance(instance, str)
        and isinstance(periods, int)
        and not isinstance(periods, bool)
        and isinstance(method, str)
        and isinstance(status, str)
        and isinstance(version, str)
        and isinstance(check, list)
        and isinstance(violated, list)
    ):
        raise RefusedError(f"{where}: not a ucp_valve_scip.py record")
    if method not in SCIP_METHODS:
        raise RefusedError(f"{where}: unknown method {method!r}")
    if record.get("scip_clock") != "wall":
        # The table text says wall-limited; older records ran on SCIP's CPU clock (#441).
        raise RefusedError(f"{where}: scip_clock is not 'wall': a record from before #441's fix")
    if check:
        raise RefusedError(f"{where}: its solution failed the port's re-check: {check[:3]}")
    backend, threads, budget, trajectory = scip_backend(where, record)
    result = ScipResult(
        lb=scip_bound(where, record, "lb"),
        ub=scip_bound(where, record, "ub"),
        status=status,
        backend=backend,
        threads=threads,
        budget_s=budget,
        lb_not_a_bound=method == "pwl" and bool(violated),
        trajectory=trajectory,
        ub_is_scip_objective=record.get("ub_is_scip_objective") is True,
    )
    return instance, periods, method, version, result


def load_scip(paths: Sequence[Path], roster: dict[str, tuple[int, ...]]) -> Scip:
    results: dict[Pair, dict[str, ScipResult]] = {}
    versions: set[str] = set()
    backends: set[str] = set()
    threads: set[str] = set()
    limits: dict[tuple[str, int | None], set[float]] = {}
    for path in paths:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            where = f"{path}:{number}"
            try:
                record = json.loads(line)
            except ValueError as err:  # JSONDecodeError, or an integer past Python's digit limit
                raise RefusedError(f"{where}: not JSON ({err})") from err
            instance, periods, method, version, result = parse_scip_record(where, record)
            pair = roster_pair(instance, periods, roster)
            if pair[1] not in roster.get(pair[0], ()):
                raise RefusedError(f"{where}: {instance} T={periods} is not in the roster")
            by_method = results.setdefault(pair, {})
            if method in by_method:
                raise RefusedError(f"{where}: {pair[0]} T={periods} {method} is twice")
            by_method[method] = result
            versions.add(version)
            backends.add(result.backend)
            threads.add(str(result.threads))
            # The driver runs #442's per-horizon wall budgets; the wheel one CPU budget.
            horizon = periods if result.backend == "driver" else None
            limits.setdefault((method, horizon), set()).add(result.budget_s)
    if not results:
        raise RefusedError(f"--scip {' '.join(map(str, paths))}: no records")
    mixed = {
        m if t is None else f"{m} T={t}": sorted(v) for (m, t), v in limits.items() if len(v) != 1
    }
    if mixed:
        raise RefusedError(f"mixed SCIP budgets: {mixed}")
    return Scip(
        results=results,
        version=one_value(versions, "SCIP versions"),
        backend=one_value(backends, "SCIP backends"),
        threads=int(one_value(threads, "SCIP thread counts")),
        budgets={k: next(iter(v)) for k, v in limits.items()},
    )


def parse_trace_arg(item: str) -> tuple[str, Path]:
    seed, _, path = item.partition(":")
    if not seed.isdecimal() or not path:
        raise RefusedError(f"--trace wants SEED:CSV, got {item!r}")
    return seed, Path(path)


def read_trace(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        if reader.fieldnames != TRACE_COLUMNS:
            raise RefusedError(f"{path}: columns are not the trace's: {reader.fieldnames}")
    for row in rows:
        if None in row or None in row.values():
            raise RefusedError(f"{path}: torn row for {row.get('instance')}")
    return rows


def at_table_precision(seconds: float) -> float:
    """A budget as comparison.csv's time_limit_s prints it: four significant digits
    (`num(r.time_limit_s, 4)` in uc_chped.cpp); the trace and the driver print more."""
    return float(f"{seconds:.4g}")


def same_objective(a: float, b: float) -> bool:
    """Equal at the ten significant digits the table and the trace both print."""
    return f"{a:.10g}" == f"{b:.10g}"


@dataclass(frozen=True)
class TraceRow:
    name: str
    t: float
    objective: float
    new_best: str


def trace_row(path: Path, seed: str, campaign: Campaign, row: dict[str, str]) -> TraceRow:
    """One trace row, held to the seed's table: its row, commit and budget."""
    name = f"{path}: {row['instance']} T={row['periods']}"
    pair = (row["instance"], periods_cell(name, row))
    if seed not in campaign.measured.get(pair, {}):
        raise RefusedError(f"{name}: no seed {seed} row in the tables")
    if row["commit_sha"] != campaign.commit:
        raise RefusedError(f"{name}: commit {row['commit_sha']!r}, the tables' is not")
    budget = number_cell(name, row, "time_limit_s")
    if at_table_precision(budget) != campaign.budgets[pair[1]]:
        raise RefusedError(f"{name}: budget {budget:g} s, the tables' is not")
    t = number_cell(name, row, "time_seconds")
    objective = number_cell(name, row, "objective")
    # An empty objective is the closing row of a solve with no incumbent.
    if not math.isfinite(t) or math.isinf(objective):
        raise RefusedError(f"{name}: time {t} or objective {objective} is not finite")
    return TraceRow(name, t, objective, row["new_best"])


def check_closing(last: TraceRow, measured: Measured) -> None:
    """A solve's last row is its closing row (`TraceRecorder::record_final`): new_best 0, and
    the table's objective, or empty where the table has none. Else it is another run's (#446)."""
    if last.new_best != "0":
        raise RefusedError(f"{last.name}: ends on new_best {last.new_best!r}, not a closing row")
    empty = math.isnan(last.objective)
    if empty == measured.solved or (
        measured.solved and not same_objective(last.objective, measured.objective)
    ):
        raise RefusedError(
            f"{last.name}: the trace ends on objective {last.objective:.10g}, seed "
            f"{measured.seed}'s table row has {measured.objective:.10g}: not this run's trace"
        )


def check_solve_rows(rows: Sequence[TraceRow]) -> None:
    """A solve's progress rows never fall in time and have an objective; only its last row,
    the closing one, may be empty or fall in time: with threads it is the slowest worker's
    own clock, which starts after the portfolio's (`solve_portfolio`, src/pool.cpp)."""
    for before, row in zip(rows[:-2], rows[1:-1], strict=True):
        if row.t < before.t:
            raise RefusedError(
                f"{row.name}: a row at {row.t:g} s after one at {before.t:g} s: one solve twice?"
            )
    for row in rows[:-1]:
        if math.isnan(row.objective):
            raise RefusedError(f"{row.name}: an empty objective before the last row")


def add_trace_rows(path: Path, seed: str, campaign: Campaign, traces: Traces) -> None:
    """One seed's trace rows into `traces`. One solve's rows are contiguous, in time order and
    end on its closing row, so a solve twice in one trace is refused (#446)."""
    solves: dict[Pair, list[TraceRow]] = {}
    current: Pair | None = None
    for row in read_trace(path):
        parsed = trace_row(path, seed, campaign, row)
        pair = (row["instance"], int(row["periods"]))
        if pair != current and pair in solves:
            raise RefusedError(
                f"{parsed.name}: apart from its solve's other rows: one solve twice?"
            )
        current = pair
        solves.setdefault(pair, []).append(parsed)
    for pair, rows in solves.items():
        check_solve_rows(rows)
        check_closing(rows[-1], campaign.measured[pair][seed])
        # The closing row is the solve's end and best, at the latest time any row has, so
        # a progress row stamped after it on the portfolio's clock cannot replace it.
        closing = rows[-1]
        points = [(row.t, row.objective) for row in rows[:-1]]
        if not math.isnan(closing.objective):
            points.append((max(row.t for row in rows), closing.objective))
        traces.setdefault(pair, {})[seed] = points


def load_traces(items: Sequence[str], campaign: Campaign) -> Traces:
    """cbls's anytime traces (`uc_chped --trace`), one per seed, covering every table row."""
    if config_value(campaign.search_config, "demand", "ge") != "eq":
        # z* takes Pedroso's UB and SCIP's, both of the source's `=` model (#446).
        raise RefusedError(
            "--trace: cbls solved demand >=, the references the source's ==: "
            "run uc_chped --demand-equality"
        )
    traces: Traces = {}
    seen: set[str] = set()
    for item in items:
        seed, path = parse_trace_arg(item)
        if seed not in campaign.seeds or seed in seen:
            raise RefusedError(f"--trace {item}: seed {seed} is not a table's, or is twice")
        seen.add(seed)
        add_trace_rows(path, seed, campaign, traces)
    missing = [
        f"{pair[0]} T={pair[1]} seed {seed}"
        for pair, by_seed in campaign.measured.items()
        for seed in by_seed
        if seed not in traces.get(pair, {})
    ]
    if missing:
        raise RefusedError(f"no trace for {len(missing)} rows: " + "; ".join(sorted(missing)))
    return traces


def check_equal_time(campaign: Campaign, scip: Scip) -> None:
    """The primal integrals compare only on every roster row, at one wall budget and thread
    count (#442, #446); `load_traces` holds cbls to the same model."""
    if scip.backend != "driver":
        raise RefusedError(
            f"--trace scores at equal time: the SCIP records are {scip.backend}'s, "
            "with no trajectory; use ucp_valve_scip.py --backend driver"
        )
    threads = config_threads(campaign.search_config)
    if str(scip.threads) != threads:
        raise RefusedError(f"SCIP ran {scip.threads} threads, cbls {threads}")
    missing = [
        f"{pair[0]} T={pair[1]} {method}"
        for pair in sorted(campaign.measured)
        for method in SCIP_METHODS
        if method not in scip.results.get(pair, {})
    ]
    if missing:
        raise RefusedError(f"no SCIP record for {len(missing)} rows: " + "; ".join(missing))
    for (method, t), budget in scip.budgets.items():
        # Every driver budget names its horizon, and the roster gives cbls each one.
        cbls = campaign.budgets[t] if t is not None else math.nan
        if at_table_precision(budget) != cbls:
            raise RefusedError(f"SCIP {method} T={t} ran {budget:g} s, cbls {cbls:g} s")


def config_value(search_config: str, wanted: str, default: str) -> str:
    """A `key=value` item of the search_config cell, which the runner writes only off its
    default."""
    for item in search_config.split(";"):
        key, _, value = item.partition("=")
        if key == wanted:
            return value
    return default


def config_threads(search_config: str) -> str:
    """The portfolio's size."""
    return config_value(search_config, "threads", "1")


def gap_pct(objective: float, bound: float) -> float:
    return 100.0 * (objective - bound) / bound if bound else math.nan


def spread(values: Sequence[float], fmt: str = ".2f") -> str:
    """Median [min, max], or `-` when no seed has a value."""
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return "-"
    return f"{statistics.median(finite):{fmt}} [{min(finite):{fmt}}, {max(finite):{fmt}}]"


def table_line(pair: Pair, campaign: Campaign) -> str:
    by_seed = campaign.measured[pair]
    solved = [row for row in by_seed.values() if row.solved]
    reference = campaign.cited.get(pair)
    objective = f"{statistics.median(r.objective for r in solved):.1f}" if solved else "-"
    gap_lb = spread([gap_pct(r.objective, r.lb) for r in solved])
    gap_ub = spread([gap_pct(r.objective, r.ub) for r in solved])
    baseline = f"{reference.gap_pct:.2f}" if reference else "-"
    return (
        f"| {pair[0]} | {pair[1]} | {campaign.budgets[pair[1]]:g} | {len(solved)}/{len(by_seed)} "
        f"| {objective} | {gap_lb} | {gap_ub} | {baseline} |"
    )


def number(value: float | None, star: bool = False) -> str:
    return "-" if value is None else f"{value:.2f}{'*' if star else ''}"


def scip_cells(result: ScipResult | None) -> list[str]:
    """LB, UB and gap % of one method's record, `-` where it has none."""
    if result is None:
        return ["-", "-", "-"]
    lb = result.bound_lb
    gap = None if lb is None or result.ub is None else gap_pct(result.ub, lb)
    return [number(result.lb, result.lb_not_a_bound), number(result.ub), number(gap)]


def best_scip_bounds(by_method: dict[str, ScipResult]) -> tuple[float | None, float | None]:
    """The highest LB that is a bound, and the lowest UB, over the methods."""
    lbs = [r.bound_lb for r in by_method.values() if r.bound_lb is not None]
    ubs = [r.ub for r in by_method.values() if r.ub is not None]
    return (max(lbs) if lbs else None, min(ubs) if ubs else None)


def scip_line(pair: Pair, campaign: Campaign, scip: Scip) -> tuple[str, float | None]:
    """The pair's line, and its best SCIP LB for the below-LB check."""
    solved = [row for row in campaign.measured[pair].values() if row.solved]
    by_method = scip.results.get(pair, {})
    best_lb, best_ub = best_scip_bounds(by_method)
    objective = f"{statistics.median(r.objective for r in solved):.1f}" if solved else "-"
    cells = [cell for method in SCIP_METHODS for cell in scip_cells(by_method.get(method))]
    to_lb = "-" if best_lb is None else spread([gap_pct(r.objective, best_lb) for r in solved])
    to_ub = "-" if best_ub is None else spread([gap_pct(r.objective, best_ub) for r in solved])
    line = f"| {pair[0]} | {pair[1]} | {objective} | {' | '.join(cells)} | {to_lb} | {to_ub} |"
    return line, best_lb


def scip_budget_line(scip: Scip) -> str:
    """How the SCIP records were timed, which differs by backend."""
    limits = "; ".join(
        f"{m}{'' if t is None else f' T={t}'} {budget:g}"
        for (m, t), budget in sorted(
            scip.budgets.items(), key=lambda kv: (SCIP_METHODS.index(kv[0][0]), kv[0][1] or 0)
        )
    )
    if scip.backend == "driver":
        return (
            f"- SCIP {scip.version} through cbls_scip_traj at {scip.threads} threads; budget "
            f"(wall s from the method's start, writing and reading included): {limits} "
            "(ucp_valve_scip.py --backend driver records, #442)."
        )
    return (
        f"- SCIP {scip.version}; budget (process CPU s): {limits} (ucp_valve_scip.py records). "
        "Each SCIP solve is limited in wall time to what is left, as ucp_valve.py limited "
        "Gurobi: SCIP's CPU clock is a times() syscall costly enough to overrun the budget "
        "by a third (#441)."
    )


def render_scip(campaign: Campaign, scip: Scip, pairs: Sequence[Pair]) -> list[str]:
    heads = [f"{m} {what}" for m in SCIP_METHODS for what in ("LB", "UB", "gap %")]
    lines = [
        "",
        "## UC-CHPED: SCIP references",
        "",
        f"| instance | T | cbls objective (median) | {' | '.join(heads)} "
        "| cbls gap to best SCIP LB %: median [min, max] "
        "| cbls gap to best SCIP UB %: median [min, max] |",
        "|---|---|---|" + "---|" * len(heads) + "---|---|",
    ]
    below: list[str] = []
    for pair in pairs:
        line, best_lb = scip_line(pair, campaign, scip)
        lines.append(line)
        below += [
            f"{pair[0]} T={pair[1]} seed {seed}: {row.objective:.2f} against {best_lb:.2f}"
            for seed, row in sorted(campaign.measured[pair].items(), key=lambda kv: int(kv[0]))
            if best_lb is not None and row.solved and row.objective < best_lb
        ]
    missing = [
        f"{pair[0]} T={pair[1]} {method}"
        for pair in pairs
        for method in SCIP_METHODS
        if method not in scip.results.get(pair, {})
    ]
    unproven = [
        f"{pair[0]} T={pair[1]} {method}: {result.status}"
        for pair in pairs
        for method in SCIP_METHODS
        if (result := scip.results.get(pair, {}).get(method)) is not None and result.ub is None
    ]
    # A best LB above the best UB is named, not refused: the port's re-check lets a
    # dispatch fall 1e-6 * demand short, which can price a UB just under the optimum.
    crossed = [
        f"{pair[0]} T={pair[1]}: LB {lb:.2f} above UB {ub:.2f}"
        for pair in pairs
        for lb, ub in [best_scip_bounds(scip.results.get(pair, {}))]
        if lb is not None and ub is not None and lb > ub
    ]
    no_bound = [
        f"{pair[0]} T={pair[1]}"
        for pair in pairs
        if (r := scip.results.get(pair, {}).get("pwl")) is not None and r.lb_not_a_bound
    ]
    lines += [
        "",
        scip_budget_line(scip),
        "- rule: SCIP gap = 100 * (UB - LB) / LB per method; cbls's gaps as above, against "
        "the highest LB that is a bound and the lowest UB over the methods. `pwl` is Pedroso "
        "et al.'s Algorithm 1 ported to SCIP, `exact` SCIP's MINLP with the true valve-point "
        "term. Both solve the source's model (demand =); "
        + (
            "so does cbls (--demand-equality, search config demand=eq)."
            if "demand=eq" in campaign.search_config.split(";")
            else "cbls's has demand >= (the source's is =)."
        ),
        f"- pwl LB not a bound (some unit breaks c <= e*f^2/2), starred: {len(no_bound)}",
        *[f"  - {line}" for line in no_bound],
        f"- no SCIP record: {len(missing)}",
        *[f"  - {line}" for line in missing],
        f"- no SCIP solution: {len(unproven)}",
        *[f"  - {line}" for line in unproven],
        f"- best SCIP LB above the best SCIP UB, to check: {len(crossed)}",
        *[f"  - {line}" for line in crossed],
        f"- cbls below the best SCIP LB, to check before reading the gap: {len(below)}",
        *[f"  - {line}" for line in below],
    ]
    return lines


def reference_value(
    pair: Pair, campaign: Campaign, scip: Scip | None, traces: Traces
) -> float | None:
    """The row's z*: the lowest of Pedroso's UB, every final objective and trajectory point."""
    cited = campaign.cited.get(pair)
    values = [cited.ub] if cited is not None and math.isfinite(cited.ub) else []
    values += [row.objective for row in campaign.measured[pair].values() if row.solved]
    values += [z for points in traces.get(pair, {}).values() for _, z in points]
    for result in (scip.results.get(pair, {}) if scip else {}).values():
        values += [] if result.ub is None else [result.ub]
        values += [z for _, z in result.trajectory or ()]
    return min(values) if values else None


def integral_cells(
    trajectories: Sequence[Sequence[tuple[float, float]]],
    finals: Sequence[float | None],
    reference: float,
    budget: float,
) -> list[str]:
    """Primal integral over every run, and final primal gap % over the runs with a solution."""
    integrals = [primal_integral(list(points), reference, budget) for points in trajectories]
    gaps = [100.0 * primal_gap(z, reference) for z in finals if z is not None]
    return [spread(integrals, ".4f"), spread(gaps)]


def integral_line(
    pair: Pair, campaign: Campaign, scip: Scip | None, traces: Traces
) -> tuple[str, bool]:
    """The pair's line, and whether it has a reference at all."""
    budget = campaign.budgets[pair[1]]
    head = f"| {pair[0]} | {pair[1]} | {budget:g} |"
    reference = reference_value(pair, campaign, scip, traces)
    if reference is None:
        return head + " - |" + " - |" * 2 * (1 + len(SCIP_METHODS)), False
    by_seed = campaign.measured[pair]
    cells = integral_cells(
        [traces[pair][seed] for seed in by_seed],
        [row.objective if row.solved else None for row in by_seed.values()],
        reference,
        budget,
    )
    for method in SCIP_METHODS:
        result = scip.results.get(pair, {}).get(method) if scip else None
        if result is None or result.trajectory is None:
            cells += ["-", "-"]
            continue
        cells += integral_cells([result.trajectory], [result.ub], reference, budget)
    return f"{head} {reference:.2f} | {' | '.join(cells)} |", True


def render_integrals(
    campaign: Campaign, scip: Scip | None, traces: Traces, pairs: Sequence[Pair]
) -> list[str]:
    heads = [f"{who} {what}" for who in ("cbls", *SCIP_METHODS) for what in ("PI", "final gap %")]
    lines = [
        "",
        "## UC-CHPED: primal integral at one budget and thread count",
        "",
        f"| instance | T | budget (s) | reference | {' | '.join(heads)} |",
        "|---|---|---|---|" + "---|" * len(heads),
    ]
    unreferenced: list[str] = []
    for pair in pairs:
        line, referenced = integral_line(pair, campaign, scip, traces)
        lines.append(line)
        if not referenced:
            unreferenced.append(f"{pair[0]} T={pair[1]}")
    lines += [
        "",
        "- rule: benchmarks/common/primal_integral.py's MIPfeas primal gap "
        "|z - ref| / max(|z|, |ref|), 2 before the first incumbent, and PI its time average "
        "over [0, budget]; median [min, max]. cbls's PI is over every seed, its final gap over "
        "the seeds that solved it. The reference is the lowest of Pedroso's UB, every final "
        "objective and every trajectory point, over all seeds and methods.",
        "- cbls: its --trace, seconds from the solve's start, "
        f"{config_threads(campaign.search_config)} threads. SCIP: the driver's running best, "
        "wall seconds from the method's start "
        "(model build and file I/O included). exact's points are SCIP's objective, an upper "
        "bound on that incumbent's true cost; its final gap uses the true cost.",
        f"- no incumbent from any method, so no reference: {len(unreferenced)}",
        *[f"  - {line}" for line in unreferenced],
    ]
    if scip is not None:
        # The driver missed the incumbent's time; its PI counts no incumbent at all (#446).
        untimed = [
            f"{pair[0]} T={pair[1]} {method}"
            for pair in pairs
            for method in SCIP_METHODS
            if (result := scip.results.get(pair, {}).get(method)) is not None
            and result.ub is not None
            and not result.trajectory
        ]
        lines += [
            f"- SCIP UB with no trajectory point, so PI as if no incumbent: {len(untimed)}",
            *[f"  - {line}" for line in untimed],
        ]
        late = [
            f"{pair[0]} T={pair[1]} exact"
            for pair in pairs
            if (result := scip.results.get(pair, {}).get("exact")) is not None
            and result.ub_is_scip_objective
        ]
        if late:
            # Listed only when present, so earlier tables' notes stay as they were.
            lines += [
                "- exact's best came after the budget, so its final gap uses the last "
                f"in-budget SCIP objective, not a re-checked true cost: {len(late)}",
                *[f"  - {line}" for line in late],
            ]
    return lines


def render_markdown(
    campaign: Campaign,
    roster: dict[str, tuple[int, ...]],
    published_roster: bool,
    scip: Scip | None = None,
    traces: Traces | None = None,
) -> str:
    lines = [] if published_roster else ["NOT THE PUBLISHED ROSTER (--roster): no result.", ""]
    lines += [
        "## UC-CHPED: gap to Pedroso's bounds",
        "",
        "| instance | T | budget (s) | solved | objective (median) | gap to LB %: median [min, max]"
        " | gap to UB %: median [min, max] | Pedroso gap % |",
        "|---|---|---|---|---|---|---|---|",
    ]
    pairs = [(name, t) for name, horizons in roster.items() for t in horizons]
    lines += [table_line(pair, campaign) for pair in pairs]
    # Roster and seed order, so one campaign gives one table whatever order the tables came in.
    rows = [campaign.measured[pair][seed] for pair in pairs for seed in campaign.seeds]
    unsolved = [
        f"{row.instance} T={row.periods} seed {row.seed}: {row.note or 'no note recorded'}"
        for row in rows
        if not row.solved
    ]
    below_lb = [
        f"{row.instance} T={row.periods} seed {row.seed}: {row.objective:.2f} against {row.lb:.2f}"
        for row in rows
        if row.solved and row.objective < row.lb
    ]
    lines += [
        "",
        f"- engine commit: {campaign.commit} (commit_sha column)",
        f"- seeds: {', '.join(campaign.seeds)} (seed column)",
        f"- cbls threads: {config_threads(campaign.search_config)} (search_config column)",
        f"- search config: {campaign.search_config} (search_config column)",
        f"- feasibility tolerance: {campaign.feas_tol} (feas_tol column)",
        "- rule: gap = 100 * (objective - bound) / bound over the seeds that solved it, and a "
        "seed that did not is counted in `solved` and named below. UB below 0 beats Pedroso's "
        "one-hour incumbent. Pedroso's gap is a cited result (Pedroso et al. 2014, Table 2), "
        "not a measurement. `-`: no published bound, or no seed solved it.",
        f"- no solution: {len(unsolved)}",
        *[f"  - {line}" for line in unsolved],
        f"- below Pedroso's LB, to check before reading the gap: {len(below_lb)}",
        *[f"  - {line}" for line in below_lb],
    ]
    if scip is not None:
        lines += render_scip(campaign, scip, pairs)
    if traces is not None:
        lines += render_integrals(campaign, scip, traces, pairs)
    return "\n".join(lines) + "\n"


def read_rows_file(path: Path) -> tuple[str, list[dict[str, str]]]:
    """A `--rows` file's text and rows, refused unless it is in `ROWS_COLUMNS`, untorn."""
    text = path.read_text(encoding="utf-8")
    reader = csv.DictReader(text.splitlines())
    rows = list(reader)
    if reader.fieldnames != ROWS_COLUMNS:
        raise RefusedError(f"{path}: columns are not --rows': {reader.fieldnames}")
    if not text.endswith("\n") or any(None in row or None in row.values() for row in rows):
        raise RefusedError(f"{path}: a torn row")
    return text, rows


def read_references(path: Path) -> dict[Pair, float]:
    """Each (instance, periods)'s reference in a `--rows` file, refused where its rows differ."""
    references: dict[Pair, set[float]] = {}
    for row in read_rows_file(path)[1]:
        name = f"{path}: {row['instance']} T={row['periods']}"
        value = number_cell(name, row, "reference")
        if not math.isfinite(value):
            raise RefusedError(f"{name}: reference {row['reference']!r} is no number")
        references.setdefault((row["instance"], periods_cell(name, row)), set()).add(value)
    split = {pair: sorted(v) for pair, v in references.items() if len(v) != 1}
    if split:
        raise RefusedError(f"{path}: rows of one pair give two references: {split}")
    return {pair: next(iter(v)) for pair, v in references.items()}


def rows_reference(
    pair: Pair, campaign: Campaign, scip: Scip, traces: Traces, given: dict[Pair, float] | None
) -> float:
    """The campaign's own z*, or `--reference-from`'s, which must be at most it, or this
    campaign's gaps go negative (#505); with no incumbent of its own, any given one."""
    own = reference_value(pair, campaign, scip, traces)
    where = f"{pair[0]} T={pair[1]}"
    if given is None:
        if own is None:
            raise RefusedError(f"--rows: {where} has no incumbent from any method, no reference")
        return own
    if pair not in given:
        raise RefusedError(f"--reference-from: no row for {where}")
    if own is not None and given[pair] > own:
        raise RefusedError(
            f"--reference-from: {where}'s reference {given[pair]!r} is above this campaign's "
            f"own {own!r}: its gaps would go negative"
        )
    return given[pair]


def optional_repr(value: float | None) -> str:
    return "" if value is None else repr(value)


def per_run_rows(
    campaign: Campaign,
    scip: Scip,
    traces: Traces,
    pairs: Sequence[Pair],
    given: dict[Pair, float] | None,
) -> list[list[str]]:
    """`ROWS_COLUMNS` lines in roster order: cbls per seed, then each SCIP method unless
    `given` (a re-score of cbls alone). Floats as repr, so a reader gets them back exactly."""
    threads = config_threads(campaign.search_config)
    rows: list[list[str]] = []
    for pair in pairs:
        budget = campaign.budgets[pair[1]]
        reference = rows_reference(pair, campaign, scip, traces, given)
        head = [pair[0], str(pair[1]), f"{budget:g}", repr(reference)]
        for seed in campaign.seeds:
            row = campaign.measured[pair][seed]
            pi = primal_integral(list(traces[pair][seed]), reference, budget)
            gap = 100.0 * primal_gap(row.objective, reference) if row.solved else None
            solver = f"cbls {campaign.commit}"
            rows.append(
                [*head, "cbls", seed, repr(pi), optional_repr(gap), solver, row.note, threads]
            )
        for method in SCIP_METHODS if given is None else ():
            result = scip.results[pair][method]  # check_equal_time: every row has each
            pi = primal_integral(list(result.trajectory or ()), reference, budget)
            gap = None if result.ub is None else 100.0 * primal_gap(result.ub, reference)
            cells = [repr(pi), optional_repr(gap), f"SCIP {scip.version}", result.status]
            stand_in = result.status.startswith(STAND_IN)
            rows.append([*head, method, "", *cells, "" if stand_in else str(result.threads)])
    return rows


def rows_csv(rows: Sequence[Sequence[str]], header: bool) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    if header:
        writer.writerow(ROWS_COLUMNS)
    writer.writerows(rows)
    return out.getvalue()


def appended_rows(path: Path, rows: Sequence[Sequence[str]]) -> str:
    """`--rows-append`: the file's text then `rows`, so one campaign's calls build one file;
    refused where a (instance, periods, method, seed) is in it already."""
    text, existing = read_rows_file(path)
    have = {tuple(row[k] for k in ROWS_KEY) for row in existing}
    keys = [ROWS_COLUMNS.index(k) for k in ROWS_KEY]
    twice = sorted({key for row in rows if (key := tuple(row[k] for k in keys)) in have})
    if twice:
        raise RefusedError(f"--rows-append: {path} has these rows already: {twice}")
    return text + rows_csv(rows, header=False)


def parse_roster(items: Sequence[str]) -> dict[str, tuple[int, ...]]:
    roster: dict[str, tuple[int, ...]] = {}
    for item in items:
        name, _, horizons = item.partition(":")
        if not name or not horizons or name in roster:
            raise RefusedError(f"--roster wants NAME:T,T once per name, got {item!r}")
        try:
            roster[name] = tuple(int(t) for t in horizons.split(","))
        except ValueError as err:
            raise RefusedError(f"--roster wants NAME:T,T, got {item!r}") from err
        if len(set(roster[name])) != len(roster[name]):
            raise RefusedError(f"--roster repeats a horizon in {item!r}")
    return roster


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tables", type=Path, nargs="+", help="one comparison.csv per seed")
    parser.add_argument("--out", type=Path, help="write the table here as well as printing it")
    parser.add_argument(
        "--roster", nargs="+", default=[], metavar="NAME:T,T", help="a smoke's roster"
    )
    parser.add_argument(
        "--scip",
        type=Path,
        action="append",
        default=[],
        metavar="JSONL",
        help="a ucp_valve_scip.py --out file, once per flag: adds the SCIP references' table",
    )
    parser.add_argument(
        "--trace",
        action="append",
        default=[],
        metavar="SEED:CSV",
        help="the seed's uc_chped --trace file, once per seed: adds the equal-time primal "
        "integral table (#442)",
    )
    parser.add_argument(
        "--rows",
        type=Path,
        metavar="CSV",
        help="also write the equal-time table's per-run rows here (needs --scip and --trace)",
    )
    parser.add_argument(
        "--rows-append",
        action="store_true",
        help="append them to the existing --rows file instead, one campaign's calls in one file",
    )
    parser.add_argument(
        "--reference-from",
        type=Path,
        metavar="ROWS",
        help="a --rows file: score cbls alone against its reference per row, into --rows only",
    )
    return parser.parse_args(argv)


def check_flags(args: argparse.Namespace) -> None:
    if (args.rows_append or args.reference_from is not None) and args.rows is None:
        raise RefusedError("--rows-append and --reference-from write --rows: give it")
    if args.rows is not None and not (args.scip and args.trace):
        raise RefusedError("--rows are the equal-time table's: give --scip and --trace")
    if args.reference_from is not None and args.out is not None:
        # Its references are another campaign's, so the tables would mix two (#505).
        raise RefusedError("--reference-from writes no Markdown: no --out")


def check_out(flag: str, out: Path | None, inputs: Sequence[Path]) -> None:
    """An output over an input or the published table would lose the measurements."""
    if out is None:
        return
    target = out.resolve()
    if target == PUBLISHED_COMPARISON.resolve() or target in {t.resolve() for t in inputs}:
        raise RefusedError(f"{flag} {out} would overwrite an input or the published table")


@dataclass(frozen=True)
class Scored:
    campaign: Campaign
    roster: dict[str, tuple[int, ...]]
    scip: Scip | None
    traces: Traces | None
    #: `--rows`' whole new text, or None without it.
    rows_text: str | None


def score_inputs(args: argparse.Namespace) -> Scored:
    """Every input read and checked and every row scored, so a refusal writes nothing."""
    check_flags(args)
    inputs = [*args.tables, *args.scip, *(parse_trace_arg(item)[1] for item in args.trace)]
    inputs += [] if args.reference_from is None else [args.reference_from]
    check_out("--out", args.out, inputs)
    check_out("--rows", args.rows, [*inputs, *([] if args.out is None else [args.out])])
    roster = parse_roster(args.roster) if args.roster else ROSTER
    campaign = load_campaign(args.tables, roster)
    scip = load_scip(args.scip, roster) if args.scip else None
    traces = load_traces(args.trace, campaign) if args.trace else None
    if traces is not None and scip is not None:
        check_equal_time(campaign, scip)
    rows_text = None
    if args.rows is not None and scip is not None and traces is not None:
        given = None if args.reference_from is None else read_references(args.reference_from)
        pairs = [(name, t) for name, horizons in roster.items() for t in horizons]
        rows = per_run_rows(campaign, scip, traces, pairs, given)
        rows_text = (
            appended_rows(args.rows, rows) if args.rows_append else rows_csv(rows, header=True)
        )
    return Scored(campaign, roster, scip, traces, rows_text)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        scored = score_inputs(args)
    except (RefusedError, OSError, UnicodeDecodeError, csv.Error) as err:
        print(f"refused: {err}", file=sys.stderr)
        return EXIT_REFUSED
    writes: list[tuple[Path, str]] = []
    if args.reference_from is None:
        text = render_markdown(
            scored.campaign,
            scored.roster,
            published_roster=not args.roster,
            scip=scored.scip,
            traces=scored.traces,
        )
        # Printed first: an --out that cannot be written must not lose the table.
        print(text, end="")
        writes += [] if args.out is None else [(args.out, text)]
    else:
        print(
            "--reference-from: no Markdown tables, as they would mix two references; "
            f"rows in {args.rows}",
            file=sys.stderr,
        )
    writes += [] if scored.rows_text is None else [(args.rows, scored.rows_text)]
    for path, data in writes:
        try:
            atomic_write(path, data)
        except OSError as err:
            print(f"cannot write {path}: {err}", file=sys.stderr)
            return EXIT_REFUSED
    return 0


if __name__ == "__main__":
    sys.exit(main())
